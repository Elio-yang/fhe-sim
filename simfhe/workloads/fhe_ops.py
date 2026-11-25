"""Tier-1 workloads: single CKKS operations on all GPUs (the T1 operations table).

Each builder takes a Trace and keyword parameters and appends one operation's events.
"""

from simfhe.multigpu.lowering import (
    ROTATION,
    agg_ks,
    bcast_ks,
    bsgs,
    elementwise,
    modraise,
    relinearize,
    rescale,
    tensor,
)

L_TOP = 51


def pt_mult(tr, level=L_TOP):
    """Plaintext multiply: local, no communication (the zero-traffic reference)."""
    with tr.scope("pt_mult"):
        return elementwise(tr, tr.ciphertext(level), "pt_mult", mults=1)


def ct_add(tr, level=L_TOP):
    """Ciphertext add: local, no communication."""
    with tr.scope("ct_add"):
        return elementwise(tr, tr.ciphertext(level), "add", adds=1)


def hmult(tr, level=L_TOP, drop=2):
    """Ciphertext multiply: tensor, relinearization (broadcast key switch), then a
    (double) rescale, as Cerium's x * y .relinearize().doubleRescale()."""
    with tr.scope("hmult"):
        a, b = tr.ciphertext(level), tr.ciphertext(level)
        return rescale(tr, relinearize(tr, tensor(tr, a, b)), drop=drop)


def hrot(tr, level=L_TOP):
    """One rotation (broadcast key switch)."""
    with tr.scope("hrot"):
        (out,) = bcast_ks(tr, tr.ciphertext(level), kind=ROTATION)
        return out


def hoisted_rot(tr, level=L_TOP, rotations=8):
    """A hoisted group of rotations sharing one decomposition and one AllGather."""
    with tr.scope("hoisted_rot"):
        return bcast_ks(tr, tr.ciphertext(level), rotations=rotations)


def giant_steps(tr, level=L_TOP, giant=8):
    """An aggregation key switch over ``giant`` giant-step rotations."""
    with tr.scope("giant_steps"):
        return agg_ks(tr, tr.ciphertext(level), giant_steps=giant)


def rescale_op(tr, level=L_TOP, drop=1):
    with tr.scope("rescale" if drop == 1 else "double_rescale"):
        return rescale(tr, tr.ciphertext(level), drop=drop)


def modraise_op(tr, from_level=2, to_level=L_TOP):
    with tr.scope("modraise"):
        return modraise(tr, tr.ciphertext(from_level), to_level)


def linear_transform(
    tr,
    level=49,
    baby=(0, 128, 256, 384),
    giant=(-1920, -1408, -896, -384, 128, 640, 1152, 1664),
    rescale_levels=2,
):
    """One BSGS linear transform: Cerium's CTS stage 2 on several GPUs (4 baby steps,
    8 giant steps, a fused double rescale)."""
    with tr.scope("linear_transform"):
        return bsgs(tr, tr.ciphertext(level), baby, giant, rescale_levels)
