"""Cerium's CKKS parameters and key-switching digit tables (PLAN Sections 2.1, 2.6).

Values marked "Cerium" are taken from Cerium's source (commit 6b48704); the rest are
knobs of this simulator. Every field of ``CeriumParams`` is a named knob (PLAN Section 0).
"""

from dataclasses import dataclass
from math import ceil

from simfhe.multigpu._cerium_digit_tables import DIGIT_TABLES
from simfhe.params import PolyContext

BROADCAST = "broadcast"
AGGREGATION = "aggregation"
KS_KINDS = (BROADCAST, AGGREGATION)

ROUND_ROBIN = "round_robin"
BLOCKED = "blocked"
PLACEMENTS = (ROUND_ROBIN, BLOCKED)

CAP_SPLIT = "split"
CAP_ERROR = "error"
CAP_POLICIES = (CAP_SPLIT, CAP_ERROR)


@dataclass(frozen=True)
class CeriumParams:
    """Parameters of Cerium's multi-GPU CKKS setup, plus the multi-GPU knobs.

    Ring and modulus (Cerium):
      logN: ring dimension N = 2^16 (paper Section 6.1; runtime/context.h:30).
      prime_bits: every RNS prime is under 28 bits (benchmarks/*/primes.py).
      word_bytes: each residue is stored and sent as one uint32 word; all NCCL calls
        use ncclUint32 (runtime/cuda/nccl_ops.cu:245-341).
      num_primes: size of the prime chain, Q and special primes together (64 in
        benchmarks/bootstrap_32K/primes.py; 51 Q + 13 special at level 51).
      L: limbs right after bootstrap ModRaise, refreshLevel + 33 = 18 + 33
        (benchmarks/bootstrap_32K/bootstrap.py:373,380).
      P: GPUs in the function. Cerium supports 1, 2, 4 or 8 (nccl_ops.cu:202-205);
        its digit tables also cover 12 and 16, which we use as what-ifs.

    Multi-GPU knobs:
      limb_placement: "round_robin" puts limb i on GPU i % P, as Cerium does
        (compiler/backend/compiler_partition.cc:449-452). "blocked" (contiguous
        ceil(L/P) limbs per GPU) is our what-if for traffic locality.
      max_limbs_per_collective: largest chunk m (limbs per rank) one collective call
        may carry. Default 63, from Cerium's asserts "size < NCCL_BUFFER_MAX_LIMBS"
        with NCCL_BUFFER_MAX_LIMBS = 64 (runtime/execution/evaluator.cpp:49,1186,
        1213,1293,1408). Cerium only asserts; it never splits.
      cap_policy: what the simulator does with a larger collective. "split" (default)
        issues ceil(m / cap) back-to-back calls; this is OUR ASSUMPTION, since Cerium
        would assert instead. "error" raises, to mimic Cerium.
      collective_fusion: Cerium merges independent collectives of the same opcode
        into one call, adding up their chunk limbs (horizontal fusion,
        compiler/backend/cuda_kernel.cc:1484). On by default, as in Cerium; off
        issues one call per polynomial.

    Bootstrap shape (Cerium, bootstrap.py:366-420; used by the bootstrap builder):
      cts_stages, stc_stages: BSGS stages of CoeffToSlot and SlotToCoeff (4 and 3).
      evalmod_degree, double_angle: Chebyshev degree 30, then 3 double-angle steps.
      evalmod_streams: EvalMod runs as 2 streams of P/2 GPUs (bootstrap.py:185-189).
    """

    logN: int = 16
    prime_bits: int = 28
    word_bytes: int = 4
    num_primes: int = 64
    L: int = 51
    P: int = 8

    limb_placement: str = ROUND_ROBIN
    max_limbs_per_collective: int = 63
    cap_policy: str = CAP_SPLIT
    collective_fusion: bool = True

    cts_stages: int = 4
    stc_stages: int = 3
    evalmod_degree: int = 30
    double_angle: int = 3
    evalmod_streams: int = 2

    def __post_init__(self):
        if self.P < 1:
            raise ValueError(f"P must be at least 1, got {self.P}")
        if self.limb_placement not in PLACEMENTS:
            raise ValueError(f"limb_placement must be one of {PLACEMENTS}")
        if self.cap_policy not in CAP_POLICIES:
            raise ValueError(f"cap_policy must be one of {CAP_POLICIES}")
        if self.max_limbs_per_collective < 1:
            raise ValueError("max_limbs_per_collective must be at least 1")

    @property
    def N(self) -> int:
        return 1 << self.logN

    @property
    def limb_bytes(self) -> int:
        """Bytes of one limb: N words of word_bytes (256 KiB for Cerium)."""
        return self.N * self.word_bytes

    def poly_ctxt(self, limbs: int, dnum: int = 1) -> PolyContext:
        """A SimFHE PolyContext with Cerium's word size, for costing compute."""
        return PolyContext(
            logq=self.prime_bits,
            logN=self.logN,
            dnum=dnum,
            limbs=limbs,
            word_bytes=self.word_bytes,
        )

    def int_add_fits(self, contributors: int) -> bool:
        """Whether summing `contributors` residues never overflows one word.

        Cerium's reductions are plain uint32 adds with a mod fix-up afterwards
        (runtime/execution/device_utils.cu), which needs contributors * q < 2^32.
        With 28-bit primes this holds up to 16 contributors (PLAN Section 2.3).
        """
        q_max = (1 << self.prime_bits) - 1
        return contributors * q_max < (1 << (8 * self.word_bytes))


def ks_digits(kind: str, level: int, P: int, group_size: int = None):
    """Cerium's (dnum_glo, dnum_loc) for one key switch.

    kind is "broadcast" or "aggregation"; level is the ciphertext's limb count; P is
    mod_partitions (GPUs in the function); group_size is current_partition_size
    (GPUs in the current stream partition; defaults to P). Source:
    get_keyswitch_dnum_*_28bit in compiler/backend/keyswitch_digits.cc, transcribed
    in _cerium_digit_tables.py. Raises KeyError or ValueError where Cerium throws.
    """
    if kind not in KS_KINDS:
        raise ValueError(f"kind must be one of {KS_KINDS}, got {kind!r}")
    group_size = P if group_size is None else group_size
    runs = DIGIT_TABLES[kind].get((P, group_size))
    if runs is None:
        raise KeyError(
            f"Cerium has no {kind} digit table for P={P}, group={group_size}"
        )
    for max_level, dnum_glo, dnum_loc in runs:
        if level <= max_level:
            return dnum_glo, dnum_loc
    raise ValueError(f"Cerium has no {kind} digits for level {level}")


def special_limbs(kind: str, level: int, P: int, group_size: int = None) -> int:
    """K, the number of special (extension) limbs for one key switch.

    K = ceil(ceil(level / dnum_loc) / dnum_glo), as computed in
    compute_keyswitch_split_by_stride and compute_keyswitch_split_aggregation
    (compiler/backend/compiler_keyswitch.cc:69-99,199-227).
    """
    dnum_glo, dnum_loc = ks_digits(kind, level, P, group_size)
    return ceil(ceil(level / dnum_loc) / dnum_glo)


def digit_split(kind: str, level: int, P: int, group_size: int = None):
    """The Q limbs of each key-switching digit, as Cerium splits them.

    Broadcast digits are strided: limb l goes to digit l % dnum_loc, cut into pieces
    of at most K limbs (compute_keyswitch_split_by_stride, compiler_keyswitch.cc:69-99).
    Aggregation digits are contiguous: dnum_loc blocks, the first level % dnum_loc of
    them one limb longer (compute_keyswitch_split_aggregation, :199-227).
    """
    dnum_glo, dnum_loc = ks_digits(kind, level, P, group_size)
    ext = special_limbs(kind, level, P, group_size)
    split = []
    if kind == BROADCAST:
        for ii in range(dnum_loc):
            limbs = list(range(ii, level, dnum_loc))
            split += [tuple(limbs[i : i + ext]) for i in range(0, len(limbs), ext)]
    else:
        base, extra, start = level // dnum_loc, level % dnum_loc, 0
        for ii in range(dnum_loc):
            size = base + 1 if ii < extra else base
            split.append(tuple(range(start, start + size)))
            start += size
    return split
