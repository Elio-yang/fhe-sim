"""CKKS scheme parameters, architecture parameters and named presets."""

import copy
import dataclasses
from dataclasses import dataclass, field
from enum import Enum
from functools import total_ordering
from math import ceil, log2
from typing import Optional


@total_ordering
class CacheStyle(Enum):
    """How much on-chip memory the architecture has, from none to key-sized.

    Several optimizations turn on automatically once the cache is large enough, so
    the styles are ordered and compared with ``<``.
    """

    NONE = 0
    CONST = 1  # a small constant number of limbs
    BETA = 2  # dnum limbs
    ALPHA = 3  # alpha = ceil(limbs / dnum) limbs
    HUGE = 5  # about 250 MB, enough to keep key-switching keys on chip

    def __lt__(self, other):
        if self.__class__ is other.__class__:
            return self.value < other.value
        return NotImplemented


class FFTStyle(Enum):
    """How the homomorphic FFT (CoeffToSlot / SlotToCoeff) is implemented."""

    BSGS = 1
    BSGS_HOISTED = 2
    UNROLLED_HOISTED = 3


@dataclass
class PolyContext:
    """Shape of one RNS polynomial: ring degree, limb count and limb size."""

    logq: int  # bits per limb
    logN: int
    dnum: int  # number of digits in key switching
    limbs: int
    # Bytes used to store one coefficient of one limb. None (the default) keeps the
    # original model of logq / 8 bytes, i.e. densely packed bits, so every existing
    # result is unchanged. Real GPU libraries store each residue in a machine word:
    # Cerium keeps 28-bit primes in 4-byte words (word_bytes=4).
    word_bytes: Optional[int] = None

    @property
    def N(self):
        return 1 << self.logN

    @property
    def alpha(self):
        """Limbs per key-switching digit."""
        return int(ceil(self.limbs / self.dnum))

    @property
    def size_in_bytes(self):
        if self.word_bytes is None:
            return self.N * self.limbs * self.logq / 8
        return self.N * self.limbs * self.word_bytes

    def _copy(self, new_limbs: int):
        return PolyContext(self.logq, self.logN, self.dnum, new_limbs, self.word_bytes)

    def basis_convert(self, new_limbs):
        return self._copy(new_limbs)

    def key_switch_context(self, new_limbs=-1):
        """Context extended by the special limbs (alpha + 1 by default)."""
        if new_limbs == -1:
            new_limbs = self.alpha + 1
        return self._copy(self.limbs + new_limbs)

    def drop(self, drop_limbs: int = 1):
        return self._copy(self.limbs - drop_limbs)

    def __lt__(self, other):
        assert isinstance(other, PolyContext)
        return self.limbs < other.limbs


@dataclass
class ArchParam:
    """Hardware model and the memory-aware optimizations to apply."""

    # `sets` groups of `funits` modular multiply/add units each.
    sets: int = 8
    funits: int = 32
    # Cycles per operation.
    add_lat: int = 4
    mult_lat: int = 16
    ntt_lat: int = 16
    auto_lat: int = 2

    # Karatsuba-style ciphertext multiplication.
    karatsuba: bool = False
    # Store only the seed of the pseudo-random half of each key-switching key.
    key_compression: bool = False
    # Fuse dropping a limb after a (plaintext) multiplication with the preceding
    # mod-down.
    rescale_fusion: bool = False
    # Reorder and fuse the operations before a mod-down.
    mod_down_reorder: bool = False

    cache_style: CacheStyle = CacheStyle.CONST

    def key_sz(self, sz):
        """Size of a key-switching key whose single polynomial takes `sz` bytes."""
        return sz if self.key_compression else 2 * sz


@dataclass
class SchemeParams:
    """Top-level CKKS and bootstrapping parameters."""

    logq: int = 50  # bits per limb
    logN: int = 17
    override_Q0_limbs: int = 0  # 0 means derive the limb count from the security limit
    dnum: int = 2
    fft_iters: int = 6  # iterations of the FFT inner loop

    # Approximate modular reduction (EvalMod).
    poly_degree: int = 63
    r: int = 2  # squarings after the polynomial evaluation

    fft_style: FFTStyle = FFTStyle.UNROLLED_HOISTED
    arch_param: ArchParam = field(default_factory=ArchParam)

    @property
    def bsgs_iters(self):
        """Split logN - 1 FFT levels as evenly as possible over `fft_iters` stages."""
        n_iter = self.fft_iters
        baseline = (self.logN - 1) // n_iter
        diff = (self.logN - 1) - baseline * n_iter
        res = [baseline] * n_iter
        for i in range(diff):
            res[-1 - i] += 1
        assert sum(res) == self.logN - 1
        return res

    @property
    def N(self):
        return 1 << self.logN

    @property
    def eval_sine_limbs(self):
        """Limbs consumed by the approximate modular reduction."""
        return int(ceil(log2(self.poly_degree))) + self.r + 1

    @property
    def he_fft_limbs(self):
        """Limbs consumed by one homomorphic FFT or inverse FFT."""
        if self.fft_style == FFTStyle.UNROLLED_HOISTED:
            return self.fft_iters
        if self.fft_style in (FFTStyle.BSGS, FFTStyle.BSGS_HOISTED):
            return len(self.bsgs_iters)
        raise ValueError("unknown FFT style")

    @property
    def bootstrapping_Q0_limbs(self):
        """Limbs of the ciphertext right after modulus raising."""
        if self.override_Q0_limbs:
            return self.override_Q0_limbs
        return 2 * self.he_fft_limbs + self.eval_sine_limbs + self.fresh_limbs

    @property
    def mod_raise_ctxt(self):
        return PolyContext(self.logq, self.logN, self.dnum, self.bootstrapping_Q0_limbs)

    @property
    def cts_ctxt(self):
        """Context after CoeffToSlot."""
        num_limbs = self.bootstrapping_Q0_limbs - self.he_fft_limbs
        return PolyContext(self.logq, self.logN, self.dnum, num_limbs)

    @property
    def eval_sine_ctxt(self):
        """Context after EvalMod."""
        num_limbs = (
            self.bootstrapping_Q0_limbs - self.he_fft_limbs - self.eval_sine_limbs
        )
        return PolyContext(self.logq, self.logN, self.dnum, num_limbs)

    @property
    def fresh_ctxt(self):
        """Context after SlotToCoeff: what bootstrapping hands back to the user."""
        return PolyContext(self.logq, self.logN, self.dnum, self.fresh_limbs)

    @property
    def limbs_PQ(self):
        poly_ctxt = PolyContext(
            self.logq, self.logN, self.dnum, self.bootstrapping_Q0_limbs
        )
        return poly_ctxt.key_switch_context().limbs

    @property
    def max_limbs(self):
        """Largest PQ limb count allowed at 128-bit security (secret key density 192)."""
        logN_to_max_logQ = {16: 1533, 17: 3069}
        return logN_to_max_logQ[self.logN] // self.logq

    @property
    def fresh_limbs(self):
        """Limbs left for computation after bootstrapping."""
        if self.override_Q0_limbs:
            L = self.override_Q0_limbs
        else:
            # The key-switching modulus is L + ceil(L / dnum) + 1 limbs.
            L = ((self.max_limbs - 1) * self.dnum) // (self.dnum + 1)
            key_switch_ctxt = PolyContext(self.logq, self.logN, self.dnum, L)
            assert key_switch_ctxt.key_switch_context().limbs <= self.max_limbs
        fresh = L - 2 * self.he_fft_limbs - self.eval_sine_limbs
        if fresh <= 0:
            source = (
                f"override_Q0_limbs={self.override_Q0_limbs}"
                if self.override_Q0_limbs
                else f"max limbs={self.max_limbs}"
            )
            raise ValueError(f"not enough fresh limbs: L={L} ({source})")
        return fresh

    def __str__(self):
        return (
            f"({self.logN}, {self.dnum}, {self.fft_iters}, {self.fft_style}, "
            f"{self.arch_param.cache_style}, "
            f"{self.bootstrapping_Q0_limbs}, {self.limbs_PQ})"
            f" -> {self.fresh_limbs}"
        )

    def get_max_cache_size(self, constant=1):
        """On-chip memory in bytes implied by the cache style."""
        cache_type = self.arch_param.cache_style
        if cache_type == CacheStyle.NONE:
            num_limbs = 0
        elif cache_type == CacheStyle.CONST:
            raise NotImplementedError("the size of a CONST cache is not modeled")
        elif cache_type == CacheStyle.BETA:
            num_limbs = self.dnum
        elif cache_type == CacheStyle.ALPHA:
            num_limbs = ceil((self.bootstrapping_Q0_limbs + 1) / self.dnum)
        elif cache_type == CacheStyle.HUGE:
            return 250000000
        else:
            raise ValueError("unknown cache style")
        return int(ceil(num_limbs * constant * self.N * self.logq / 8))


def _with_arch(scheme: SchemeParams, **arch_changes) -> SchemeParams:
    """Copy `scheme` with its own ArchParam, changing the given arch fields."""
    return dataclasses.replace(
        scheme, arch_param=dataclasses.replace(scheme.arch_param, **arch_changes)
    )


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

GPU_ARCH_PARAMS = ArchParam(
    karatsuba=True,
    key_compression=False,
    rescale_fusion=False,
    cache_style=CacheStyle.NONE,
    mod_down_reorder=False,
)

# Modeled on the GPU implementation of Jung et al. ("Over 100x Faster Bootstrapping").
GPU_PARAMS = SchemeParams(
    # The GPU moves 64-bit words even though its limbs are about 50 bits.
    logq=64,
    logN=17,
    override_Q0_limbs=38,
    dnum=3,
    poly_degree=31,
    r=3,
    fft_iters=3,
    fft_style=FFTStyle.BSGS,
    arch_param=GPU_ARCH_PARAMS,
)

LATTIGO_PARAMS = SchemeParams(
    logq=30,
    logN=16,
    override_Q0_limbs=31,
    dnum=5,
    poly_degree=63,
    r=2,
    fft_iters=4,
    fft_style=FFTStyle.BSGS_HOISTED,
    arch_param=ArchParam(
        karatsuba=True,
        key_compression=False,
        rescale_fusion=False,
        cache_style=CacheStyle.NONE,
        mod_down_reorder=False,
    ),
)

BEST_ARCH_PARAMS = ArchParam(
    karatsuba=True,
    key_compression=True,
    rescale_fusion=True,
    cache_style=CacheStyle.ALPHA,
    mod_down_reorder=True,
)

HUGE_ARCH_PARAMS = dataclasses.replace(BEST_ARCH_PARAMS, cache_style=CacheStyle.HUGE)

ALG_OPT_PARAMS = SchemeParams(
    logq=50,
    logN=17,
    override_Q0_limbs=35,
    dnum=3,
    fft_iters=3,
    fft_style=FFTStyle.UNROLLED_HOISTED,
    arch_param=BEST_ARCH_PARAMS,
)

BEST_PARAMS = SchemeParams(
    logq=50,
    logN=17,
    dnum=2,
    fft_iters=6,
    fft_style=FFTStyle.UNROLLED_HOISTED,
    arch_param=BEST_ARCH_PARAMS,
)

HUGE_PARAMS = dataclasses.replace(BEST_PARAMS, arch_param=HUGE_ARCH_PARAMS)

PRESETS = {
    "gpu": GPU_PARAMS,
    "lattigo": LATTIGO_PARAMS,
    "best": BEST_PARAMS,
    "huge": HUGE_PARAMS,
    "alg-opt": ALG_OPT_PARAMS,
}


def memory_ladder():
    """GPU_PARAMS with progressively larger caches, then mod-down reordering."""
    return [
        copy.deepcopy(GPU_PARAMS),
        _with_arch(GPU_PARAMS, cache_style=CacheStyle.CONST),
        _with_arch(GPU_PARAMS, cache_style=CacheStyle.BETA),
        _with_arch(GPU_PARAMS, cache_style=CacheStyle.ALPHA),
        _with_arch(GPU_PARAMS, cache_style=CacheStyle.ALPHA, mod_down_reorder=True),
    ]


def algorithm_ladder():
    """BEST_PARAMS with its algorithmic optimizations added one at a time.

    1. Baseline: BSGS FFT, no key compression, no rescale fusion.
    2. + rescale fusion (mod-down merge).
    3. + hoisted, unrolled FFT (mod-down hoisting).
    4. + key compression, which gives BEST_PARAMS.
    """
    baseline = dataclasses.replace(
        _with_arch(BEST_PARAMS, key_compression=False, rescale_fusion=False),
        fft_style=FFTStyle.BSGS,
    )
    mod_down_merge = _with_arch(baseline, rescale_fusion=True)
    mod_down_hoist = dataclasses.replace(
        mod_down_merge, fft_style=FFTStyle.UNROLLED_HOISTED
    )
    return [baseline, mod_down_merge, mod_down_hoist, copy.deepcopy(BEST_PARAMS)]
