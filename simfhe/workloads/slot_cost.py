"""Per-GPU work before the partial-output exchange in a slot-packed GEMM.

Input is a plan from slot_gemm(). For a 2-D grid, supply the local M, K and
T extents to slot_gemm with p=1, or let p divide the K extent once. Every
rank holds whole ciphertexts including every active prime. Here the single
rank in the primitive lowering denotes local key switching, independently
of the number of ranks participating in the eventual reduction.

SimFHE supplies the arithmetic counts. HBM bytes follow the lowering's kernel
I/O model for key switches and explicit fusion assumptions for the two sums.
No launch intercept, link cost, rescale, preprocessing, or latency is charged.
The Cerium digit split is a modeling choice, not a security parameter check.
"""

from dataclasses import dataclass
from functools import lru_cache

from simfhe.multigpu.cerium_params import (
    BROADCAST,
    CeriumParams,
    digit_split,
    special_limbs,
)
from simfhe.multigpu.lowering import (
    Trace,
    bcast_ks,
    elementwise,
    relinearize,
    tensor,
)


@dataclass(frozen=True)
class _Cost:
    mults: int = 0
    adds: int = 0
    hbm_bytes: int = 0


@lru_cache(maxsize=128)
def _primitive(cp, kind, count=1):
    """Lower one reusable template. A baby fanout is a single hoisted group."""
    if count == 0:
        return _Cost()
    tr = Trace(cp)
    x = tr.ciphertext(cp.L)
    if kind == "rotate":
        bcast_ks(tr, x, rotations=count)
    elif kind == "relin":
        x.polys = 3
        relinearize(tr, x)
    elif kind == "tensor":
        tensor(tr, x, tr.ciphertext(cp.L))
    elif kind == "pt":
        elementwise(tr, x, "pt_mult", mults=1)
    elif kind == "add":
        elementwise(tr, x, "add", adds=1, polys=count)
    else:
        raise ValueError(f"unknown primitive {kind}")
    assert not tr.comm_events
    return _Cost(
        int(sum(e.mults * e.count for e in tr.compute_events)),
        int(sum(e.adds * e.count for e in tr.compute_events)),
        sum(e.dram_bytes * e.count for e in tr.compute_events),
    )


def slot_cost(plan, n=8192, limbs=2, word_bytes=4, key_cache=False):
    """Count modular operations and HBM traffic for one rank's batched producer.

    Each right tile supplies one set of baby rotations reused by all row tiles.
    Every product reads both operands. Fuse multiply-adds over local K tiles
    and baby offsets into one written subtotal per output and giant offset.
    For encrypted diagonals, relinearize each three-component subtotal once.
    Giant rotations have distinct inputs, so they cannot share decompositions.
    Sum their results with the identity term in a single final reduction.

    By default each key switch reads its evaluation key. key_cache=True models
    perfect reuse after one read per distinct rotation and relinearization key.
    Returned key_bytes are already included in hbm_bytes. distinct_key_bytes
    is the per-rank key footprint for the active basis. HBM counts are estimates
    at kernel boundaries, with no assumed cross-kernel reuse of operands.
    """
    if n < 2 or n & (n - 1) or limbs < 1 or word_bytes < 4:
        raise ValueError("need a power-of-two ring, positive level and >=32-bit words")
    d, b, g = plan["tile"], plan["baby"], plan["giant"]
    outputs, right = plan["partial_ct"], plan["right_ct"]
    encrypted = bool(plan["left_ct"])
    subtotal = outputs * g
    products = plan["products"]
    poly_bytes = n * limbs * word_bytes
    if (
        d * plan["row_blocks"] * plan["columns"] != n // 2
        or plan["buffer_bytes"] != plan["padded_ct"] * 2 * poly_bytes
        or b * g != d
        or products != subtotal * b * plan["inner_tiles"]
        or plan["baby_rotations"] != right * (b - 1)
        or plan["giant_rotations"] != outputs * (g - 1)
        or plan["relinearizations"] != (subtotal if encrypted else 0)
    ):
        raise ValueError("inconsistent slot_gemm plan, degree, level or word width")

    cp = CeriumParams(logN=n.bit_length() - 1, L=limbs, P=1, word_bytes=word_bytes)
    special = special_limbs(BROADCAST, limbs, 1)
    digits = len(digit_split(BROADCAST, limbs, 1))
    # _key_mult reads two extended polynomials for each digit, per switch.
    key = 2 * digits * (limbs + special) * cp.limb_bytes

    def switches(template, repetitions, distinct):
        saved = (repetitions - 1) * distinct * key if key_cache else 0
        return _Cost(
            template.mults * repetitions,
            template.adds * repetitions,
            template.hbm_bytes * repetitions - saved,
        )

    baby = switches(_primitive(cp, "rotate", b - 1), right, b - 1)
    width = 3 if encrypted else 2
    mul = _primitive(cp, "tensor" if encrypted else "pt")
    add = _primitive(cp, "add", width)
    # Two encrypted polynomial components on the right, one or two on the left.
    mac = _Cost(
        products * mul.mults,
        products * mul.adds + (products - subtotal) * add.adds,
        ((width + 1) * products + width * subtotal) * poly_bytes,
    )
    relin = switches(_primitive(cp, "relin"), subtotal, 1) if encrypted else _Cost()
    # Avoid charging a reduction or a key read when all giant steps are identity.
    if g == 1:
        giant = _Cost()
    else:
        # There are g-1 distinct giant rotations, each reused across outputs.
        giant = switches(_primitive(cp, "rotate"), outputs, 1)
        giant = _Cost(
            giant.mults * (g - 1),
            (giant.adds + outputs * _primitive(cp, "add", 2).adds) * (g - 1),
            giant.hbm_bytes * (g - 1) + outputs * 2 * (g + 1) * poly_bytes,
        )

    distinct_keys = b - 1 + g - 1 + int(encrypted)
    uses = plan["rotations"] + plan["relinearizations"]
    stages = dict(baby=baby, mac=mac, relin=relin, giant=giant)
    result = dict(
        digits=digits,
        special_limbs=special,
        key_switches=uses,
        key_bytes=(distinct_keys if key_cache else uses) * key,
        distinct_key_bytes=distinct_keys * key,
        mults=sum(c.mults for c in stages.values()),
        adds=sum(c.adds for c in stages.values()),
        hbm_bytes=sum(c.hbm_bytes for c in stages.values()),
    )
    result["ops"] = result["mults"] + result["adds"]
    for name, cost in stages.items():
        result[f"{name}_mults"] = cost.mults
        result[f"{name}_adds"] = cost.adds
        result[f"{name}_ops"] = cost.mults + cost.adds
        result[f"{name}_hbm_bytes"] = cost.hbm_bytes
    return result
