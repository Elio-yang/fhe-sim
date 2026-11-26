"""GPU memory model (branch simai-scale; SimAI 1.6 models GPU memory for LLMs).

Per GPU, the bytes an FHE run needs, checked against HBM capacity:

- static, recorded by the lowering while it builds the trace (Trace.keys,
  Trace.consts):
  - evaluation keys: every key switch's key multiply reads 2 x digits x (own + K)
    limbs of its key; a key is identified by (kind, rotation amount, level, digits,
    K, group size), so repeated uses share one copy. Rotation amounts come from the
    BSGS step lists (bootstrap); for inventory rotations without amounts, the i-th
    rotation of a call reuses key i of its inventory step (our assumption);
  - plaintext constants: the BSGS diagonals (one per baby x giant pair, at
    pt_fraction of a limb per own limb), shared between calls of the same stage
    shape;
  - weights: the plaintexts of inventory multiply-accumulate chains, distinct per
    call and per repeated block (Trace.repeat). With host weight streaming they live
    in host memory and only a window is resident (not modeled: "weights" is the
    total the run touches);
  - extra (per GPU, from the caller): e.g. an encrypted KV cache;
- dynamic, from the schedule: every compute output (out_limbs) and every collective
  receive buffer is live from its end until the last event that depends on it
  ends; the peak of the sum over time per GPU. Repeated events (count > 1) reuse
  one buffer.

``memory_rows`` returns one row per GPU; ``fits`` compares against
GpuModel.hbm_usable_GiB (hbm_GB, decimal GB, in GiB, minus hbm_reserved_GiB). Ground truth for Cerium's compiled programs:
traces.cerium_inputs (keys, plaintexts and scalars each partition loads).
"""

from collections import defaultdict
from typing import Dict, Optional

from simfhe.multigpu.events import CommEvent, ComputeEvent

GiB = float(1 << 30)


def static_limbs(tr) -> Dict[int, Dict[str, float]]:
    """{gpu: {"keys": limbs, "plaintexts": limbs, "weights": limbs}}."""
    out: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for (_ident, gpu), limbs in tr.keys.items():
        out[gpu]["keys"] += limbs
    for (ident, gpu), limbs in tr.consts.items():
        kind = "weights" if ident[0] == "weights" else "plaintexts"
        out[gpu][kind] += limbs
    return out


def distinct_keys(tr) -> int:
    return len({ident for ident, _ in tr.keys})


def live_peak_bytes(res) -> Dict[int, float]:
    """Peak live intermediate bytes per GPU (see the module docstring)."""
    tr = res.trace
    lb = tr.cp.limb_bytes
    users = defaultdict(list)
    for e in tr.events:
        for d in e.deps:
            users[d].append(e.id)
    deltas = defaultdict(list)  # gpu -> [(time, +/- bytes)]
    for e in tr.events:
        if e.id not in res.end:
            continue
        t0 = res.end[e.id]
        t1 = max((res.end.get(u, t0) for u in users.get(e.id, ())), default=t0)
        if isinstance(e, ComputeEvent):
            sizes = {e.gpu: e.meta.get("out_limbs", 0) * lb}
        elif isinstance(e, CommEvent):
            recv = e.chunk_bytes * (e.P if e.collective.value != "allreduce" else 1)
            sizes = {g: recv for g in e.group}
        else:
            continue
        for g, b in sizes.items():
            if b and t1 > t0:
                deltas[g].append((t0, b))
                deltas[g].append((t1, -b))
    peak = {}
    for g in res.gpus:
        cur = best = 0.0
        for _, b in sorted(deltas.get(g, ()), key=lambda x: (x[0], x[1])):
            cur += b
            best = max(best, cur)
        peak[g] = best
    return peak


def memory_rows(
    res, gpu=None, extra_bytes: Optional[Dict[int, float]] = None, repeat: int = 1
):
    """One row per GPU: GiB of keys, plaintexts, weights (x ``repeat`` for a model
    simulated as one block), extra, live peak, total and capacity."""
    tr = res.trace
    gpu = gpu or res.gpu
    lb = tr.cp.limb_bytes
    st = static_limbs(tr)
    live = live_peak_bytes(res)
    cap = gpu.hbm_usable_GiB
    rows = []
    for g in res.gpus:
        s = st.get(g, {})
        keys = s.get("keys", 0.0) * lb / GiB
        pts = s.get("plaintexts", 0.0) * lb / GiB
        w = s.get("weights", 0.0) * lb * repeat / GiB
        ex = (extra_bytes or {}).get(g, 0.0) / GiB
        lv = live.get(g, 0.0) / GiB
        resident = keys + pts + ex + lv
        rows.append(
            {
                "gpu": g,
                "keys_GiB": keys,
                "plaintexts_GiB": pts,
                "weights_GiB": w,
                "extra_GiB": ex,
                "live_peak_GiB": lv,
                "resident_without_weights_GiB": resident,
                "total_with_weights_GiB": resident + w,
                "capacity_GiB": cap,
                "fits_without_weights": resident <= cap,
                "fits_with_weights": resident + w <= cap,
            }
        )
    return rows
