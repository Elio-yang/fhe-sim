"""Multi-GPU micro-workloads built with the lowering (PLAN 4.3, experiment E1).

Each builder takes a Trace and keyword parameters (as they appear under ``workload:``
in a run config) and appends events to the trace.
"""

from simfhe.multigpu.lowering import (
    RELIN,
    ROTATION,
    agg_ks,
    bcast_ks,
    modraise,
    rescale,
)


def keyswitch(tr, scheme="bcast", level=51, rotations=1, giant_steps=1, kind=ROTATION):
    """One key switch on all GPUs.

    scheme "bcast": broadcast key switching (``rotations`` > 1 is a hoisted group;
    kind "rotation" or "relin"). scheme "agg": aggregation over ``giant_steps``.
    """
    ct = tr.ciphertext(level)
    with tr.scope(f"{scheme}_ks"):
        if scheme == "bcast":
            return bcast_ks(tr, ct, kind=kind, rotations=rotations)
        if scheme == "agg":
            return [agg_ks(tr, ct, giant_steps=giant_steps)]
    raise ValueError(f"scheme must be 'bcast' or 'agg', got {scheme!r}")


def rescale_op(tr, level=51, drop=1):
    """One rescale (drop = 1) or double rescale (drop = 2)."""
    with tr.scope("rescale_op"):
        return rescale(tr, tr.ciphertext(level), drop=drop)


def modraise_op(tr, from_level=2, to_level=51):
    """Bootstrap ModRaise."""
    with tr.scope("modraise_op"):
        return modraise(tr, tr.ciphertext(from_level), to_level)


def mixed(tr, level=51):
    """A small mixed sequence: ModRaise, hoisted baby steps, a giant-step
    aggregation, rescales, and two independent half-group streams (like EvalMod's
    2 x P/2). Used by the scheduler tests and as a demo workload."""
    P = tr.cp.P
    with tr.scope("ModRaise"):
        ct = modraise(tr, tr.ciphertext(2), level)
    with tr.scope("CTS.1"):
        babies = bcast_ks(tr, ct, rotations=4)
        ct = agg_ks(tr, babies[-1], giant_steps=4)
        ct = rescale(tr, ct, drop=2)
    if P >= 2:
        half = P // 2
        with tr.scope("EvalMod"):
            for g in (tuple(range(half)), tuple(range(half, P))):
                sub = tr.ciphertext(ct.level, g)
                (sub,) = bcast_ks(tr, sub, kind=RELIN)
                rescale(tr, sub)
    with tr.scope("STC.1"):
        (ct,) = bcast_ks(tr, ct)
        rescale(tr, ct)
    return ct
