"""Build a workload from an operation inventory (closed-form counts, PLAN 6.3).

An inventory (JSON in simfhe/workloads/inventories/, extracted from Cerium's model
programs with file:line references) lists, per step of one block in program order,
the GPU mapping and the homomorphic operations with counts and levels. This module
turns it into events on the multi-GPU lowering.

Mapping. A step (or each of its phases) runs ``num_streams`` CeriumStreams of
``stream_size`` GPUs (both may be expressions in P, e.g. "min(P,7)"). Streams map to
aligned GPU groups: G = P // stream_size groups, stream k on group k mod G; streams
sharing a group run one after another. stream_size "P" means one limb-split group of
all GPUs. Ops without a phase tag use the step's first phase.

Operations (each emitted once per group as a representative inside Trace.repeat(n),
n = the group's share of the count; a stream's ops form an in-order chain):
- bootstrap (variant b35_2 / b35 / b33_2: refresh level from level_out, b33 uses 3
  CTS stages);
- ct_mult (tensor + relinearize; relin false or "lazy": tensor only), relinearize
  (variant relinearize2: one-limb digits), rescale (levels_dropped 1 or 2);
- rotate: hoisting "none" (one key switch each), "input_hoisted" (groups of
  hoisted_group sharing one ModUp and AllGather), "output_aggregated" (aggregation
  key switch over hoisted_group giant steps, default 15); variant rotate2 uses
  one-limb digits; conjugate is a plain rotation;
- bsgs (baby x giant, rescale_levels);
- pt_mult and add: FUSED. Cerium fuses the plaintext multiplies and adds of a matmul
  or polynomial into a few kernels, so each op entry is one kernel per stream doing
  all of its work (one fixed kernel cost; op counts scaled). Plaintext reads use
  ``PT_LIMB_FRACTION`` of a limb each (compressed periodic plaintexts; our
  assumption, Cerium reports about 119x weight compression);
- receive: a cross-partition move, an AllGather over all P GPUs of ct0 + ct1 (Cerium
  ReceiveInstruction, a Drm). from_partition_size 1: one rank holds every limb (the
  others pad); P: the usual layout. Leading receives of a phase run before its
  streams, the others after;
- modswitch: free.
"""

import json
from pathlib import Path

from simfhe import poly
from simfhe.multigpu.events import Collective, Origin
from simfhe.multigpu.lowering import (
    ROTATION,
    MgCiphertext,
    agg_ks,
    bcast_ks,
    bsgs,
    relinearize,
    rescale,
    tensor,
)
from simfhe.workloads.bootstrap_cerium import bootstrap

INVENTORY_DIR = Path(__file__).resolve().parent / "inventories"
DEFAULT_LEVEL = 14
PT_LIMB_FRACTION = 1 / 119
DEFAULT_GIANT = 15


def load(name: str) -> dict:
    return json.loads((INVENTORY_DIR / f"{name}.json").read_text())


def _eval(expr, P):
    if isinstance(expr, (int, float)):
        return expr
    try:
        return eval(str(expr), {"__builtins__": {}}, {"P": P, "min": min, "max": max})
    except Exception:
        return None


def count_of(op, P):
    by = op.get("count_by_P") or {}
    if str(P) in by:
        return int(by[str(P)])
    c = _eval(op.get("count", 1), P)
    if c is None and by:
        c = by[min(by, key=lambda k: abs(int(k) - P))]
    return int(round(c or 0))


def level_groups(op, P, default):
    """[(level, count)] for op: by_level / level_out_by_count, or one level."""
    total = count_of(op, P)
    by = op.get("by_level") or op.get("level_out_by_count")
    if by:
        pairs = [(int(k), int(v)) for k, v in by.items()]
        s = sum(v for _, v in pairs)
        if s and s != total and total:
            pairs = [(lv, round(v * total / s)) for lv, v in pairs]
        return [(lv, v) for lv, v in pairs if v > 0]
    lv = op.get("level", op.get("level_out", default))
    lv = int(lv) if isinstance(lv, (int, float)) else default
    return [(lv, total)] if total > 0 else []


def groups_for(mapping: dict, P: int):
    """[(gpu group, streams on it)] for a mapping at P GPUs."""
    size = mapping.get("stream_size", "P")
    size = P if size in ("P", None) else _eval(size, P)
    n = _eval(mapping.get("num_streams", 1), P) or 1
    size = max(1, min(int(size), P))
    n = max(1, int(n))
    if size == P:
        return [(tuple(range(P)), n)]
    G = P // size
    groups = [tuple(range(g * size, (g + 1) * size)) for g in range(G)]
    per = [0] * G
    for k in range(n):
        per[k % G] += 1
    return [(g, m) for g, m in zip(groups, per) if m]


def split(count, streams_here, total_streams, first_stream):
    """This group's share of `count` spread round-robin over all streams."""
    share = 0
    for k in range(first_stream, first_stream + streams_here):
        share += count // total_streams + (1 if k < count % total_streams else 0)
    return share


def _int(x, default):
    if isinstance(x, (int, float)):
        return int(x)
    if isinstance(x, str):
        digits = "".join(ch if ch.isdigit() else " " for ch in x).split()
        return int(digits[0]) if digits else default
    return default


class _Stats(dict):
    def add(self, key, n):
        self[key] = self.get(key, 0) + n


def _fused(tr, g, lv, kind, n, deps, pt):
    """One fused elementwise kernel per GPU of group g doing n ops on 2 polys."""
    layout = tr.layout(lv, len(g))
    ready = {}
    a = tr.arch
    for r, gpu in enumerate(g):
        own = max(1, len(layout.limbs_of(r)))

        def fn(own=own):
            for _ in range(2):
                (poly.mult if kind == "pt_mult" else poly.add)(tr.ctx(own), a)

        rd = 4 * own + (n * own * PT_LIMB_FRACTION if pt else 0)
        ready[r] = (
            tr.compute(
                gpu,
                f"fused_{kind}",
                own,
                (f"fused_{kind}", own),
                fn,
                rd=int(rd),
                wr=2 * own,
                deps=deps,
                op_scale=n,
            ),
        )
    return MgCiphertext(lv, g, ready)


def _receive(tr, op, lv, deps, P):
    """Cross-partition move: AllGather of ct0 + ct1 over all P GPUs."""
    group = tuple(range(P))
    f = op.get("from_partition_size", "P")
    f = P if f in ("P", None) else (_eval(f, P) or 1)
    f = max(1, min(int(f), P))
    if f >= P:
        rank_limbs = tr.layout(lv, P).rank_limbs()
    else:
        lay = tr.layout(lv, f)
        rank_limbs = tuple(lay.rank_limbs()[r] if r < f else () for r in range(P))
    return tr.comm(
        Collective.ALLGATHER, group, [rank_limbs] * 2, Origin.CROSS_PARTITION, deps=deps
    )


def _emit(tr, op, g, ct_ready, n, lv, stats):
    """Emit n copies of op on group g starting from ct_ready; return new ready."""
    kind = op["op"]
    ct = MgCiphertext(lv, g, dict(ct_ready))
    variant = str(op.get("variant", ""))
    ks2 = "2" in variant and kind in ("rotate", "relinearize")
    deps = tuple(i for v in ct_ready.values() for i in v)
    if kind in ("pt_mult", "add"):
        return _fused(tr, g, lv, kind, n, deps, op.get("kind") == "plaintext").ready
    with tr.repeat(n):
        if kind == "bootstrap":
            stats.add("bootstraps", n)
            out = bootstrap(
                tr,
                ct=MgCiphertext(max(lv, 3), g, dict(ct_ready)),
                refresh_level=lv,
                cts_stages=3 if variant.startswith("b33") else None,
            )
        elif kind == "ct_mult":
            t = tensor(tr, ct, MgCiphertext(lv, g, dict(ct_ready)))
            out = relinearize(tr, t) if op.get("relin", True) is True else t
        elif kind == "relinearize":
            out = relinearize(tr, MgCiphertext(lv, g, dict(ct_ready), polys=3), ks2)
        elif kind == "rescale":
            d = int(op.get("levels_dropped", 1))
            out = rescale(tr, MgCiphertext(max(lv, d + 1), g, dict(ct_ready)), drop=d)
        elif kind in ("rotate", "conjugate"):
            stats.add("rotations", n)
            out = bcast_ks(tr, ct, kind=ROTATION, digit_size_one=ks2)[-1]
        elif kind == "bsgs":
            b = int(op.get("baby", 1))
            gs = int(op.get("giant", 1))
            out = bsgs(
                tr,
                ct,
                tuple(range(b)),
                tuple(range(1, gs + 1)),
                int(op.get("rescale_levels", 0)),
            )
        else:
            raise ValueError(f"unknown op {kind!r}")
    return out.ready


def _emit_rotations(tr, op, g, ready, n, lv, stats):
    """Rotations by hoisting style; n is this group's rotation count."""
    style = op.get("hoisting", "none")
    ks2 = "2" in str(op.get("variant", ""))
    if style == "input_hoisted":
        h = max(1, _int(op.get("hoisted_group"), 15))
        k = max(1, round(n / h))
        stats.add("rotations", k * h)
        with tr.repeat(k):
            out = bcast_ks(
                tr, MgCiphertext(lv, g, dict(ready)), rotations=h, digit_size_one=ks2
            )[-1]
        return out.ready
    if style == "output_aggregated":
        h = max(1, _int(op.get("hoisted_group"), DEFAULT_GIANT))
        k = max(1, round(n / h))
        stats.add("rotations", k * h)
        with tr.repeat(k):
            out = agg_ks(tr, MgCiphertext(lv, g, dict(ready)), giant_steps=h)
        return out.ready
    return _emit(tr, {**op, "op": "rotate"}, g, ready, n, lv, stats)


def build(tr, inv: dict, steps=None, default_level=DEFAULT_LEVEL):
    """Append one block of `inv` to tr; returns {"bootstraps": .., "rotations": ..}."""
    P = tr.cp.P
    stats = _Stats()
    ready = {gpu: () for gpu in range(P)}
    for step in inv["steps"]:
        if steps is not None and step["name"] not in steps:
            continue
        m = step.get("mapping", {})
        phases = m.get("phases") or [dict(m, phase=None)]
        names = [ph.get("phase") for ph in phases]
        with tr.scope(step["name"]):
            for ph in phases:
                pname = ph.get("phase")
                ops = [
                    o for o in step.get("ops", []) if o.get("phase", names[0]) == pname
                ]
                if not ops:
                    continue
                first_body = next(
                    (i for i, o in enumerate(ops) if o["op"] != "receive"), len(ops)
                )
                pre = [o for o in ops[:first_body]]
                body = [o for o in ops[first_body:] if o["op"] != "receive"]
                post = [o for o in ops[first_body:] if o["op"] == "receive"]
                # leading receives: collectives over all GPUs
                for o in pre:
                    ready = _all_receive(tr, o, ready, P, default_level)
                # streams
                plan = groups_for(ph, P)
                total = sum(n for _, n in plan)
                after, first = {}, 0
                for g, n_streams in plan:
                    deps = tuple(i for gpu in g for i in ready.get(gpu, ()))
                    cur = {r: deps for r in range(len(g))}
                    for o in body:
                        if o["op"] == "modswitch":
                            continue
                        for lv, cnt in level_groups(o, P, default_level):
                            n = split(cnt, n_streams, total, first)
                            if n <= 0:
                                continue
                            if o["op"] in ("rotate", "conjugate"):
                                cur = _emit_rotations(tr, o, g, cur, n, lv, stats)
                            else:
                                cur = _emit(tr, o, g, cur, n, lv, stats)
                    for r, gpu in enumerate(g):
                        after[gpu] = cur[r]
                    first += n_streams
                for gpu in range(P):
                    if gpu in after:
                        ready[gpu] = after[gpu]
                for o in post:
                    ready = _all_receive(tr, o, ready, P, default_level)
    return dict(stats)


def _all_receive(tr, op, ready, P, default_level):
    if P == 1:
        return ready
    deps = tuple(i for v in ready.values() for i in v)
    for lv, cnt in level_groups(op, P, default_level):
        with tr.repeat(cnt):
            ids = _receive(tr, op, max(lv, 1), deps, P)
        deps = ids
    return {gpu: deps for gpu in range(P)}


def block_builder(name: str, steps=None):
    """A suite builder for one block of inventory `name`."""

    def fn(tr, **_):
        return build(tr, load(name), steps)

    fn.__name__ = f"block_{name}"
    return fn
