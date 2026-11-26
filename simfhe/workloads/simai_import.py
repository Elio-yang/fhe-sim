"""Plaintext LLM workloads from SimAI / AICB workload files (branch simai-scale).

AICB (github.com/aliyun/aicb) writes SimAI's workload format
(workload_generator/SimAI_training_workload_generator.py, dump_file):

    HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: <tp> ep: <ep> pp: <pp>
        vpp: <layers> ga: <ga> all_gpus: <world> ... pp_comm: <bytes>
    <number of rows>
    <name> <placeholder> <forward_compute_time> <forward_comm> <forward_comm_size>
        <backward_compute_time> <backward_comm> <backward_comm_size>
        <dp_compute_time> <dp_comm> <dp_comm_size> <process_time>

Times are SimAI ticks (ns); sizes are bytes. Semantics as SimAI's own workload layer
(SimAI astra-sim-alibabacloud/astra-sim/workload/Workload.cc, parsing L1270-1520,
iterate_hybrid_parallel_Transformer_fwd_in_bckwd L793-):
- forward, rows 0 .. N-1: wait for the row's weight-gradient collective of the
  previous pass, compute fwd, then the forward collective (blocking); forward sizes
  between 0 and 4096 bytes are rounded up to 4096;
- backward, rows N-1 .. 0: compute the input gradient, its collective (blocking),
  then compute the weight gradient and issue its collective (non-blocking);
- groups: forward and input-gradient collectives without a suffix run on the
  tensor-parallel group, weight-gradient ones on the data-parallel group; _EP and
  _DP_EP suffixes (expert parallelism) and ALLTOALL / BROADCAST are not supported
  and raise unless ``skip_unsupported`` (then counted in the stats).
Pipeline parallelism (pp > 1) and expert parallelism (ep > 1) are not supported.

Simulation: one representative data-parallel replica (as analytical simulators
do; replicas are symmetric). The trace computes on replica 0's TP GPUs (global ranks
0 .. tp - 1, consecutive ranks on one server); a DP collective's group is the same
TP rank of every replica (rank d * tp + t), started when replica 0 is ready.
``passes`` iterations run back to back; the result's makespan / passes is the
iteration time (SimAI reports the same per pass).
"""

from pathlib import Path
from typing import Dict, List, Tuple

from simfhe.multigpu.events import Collective, CommEvent, ComputeEvent, Origin

KINDS = {
    "ALLREDUCE": Collective.ALLREDUCE,
    "ALLGATHER": Collective.ALLGATHER,
    "REDUCESCATTER": Collective.REDUCESCATTER,
}
FIELDS = (
    "name",
    "placeholder",
    "fwd_us",
    "fwd_comm",
    "fwd_bytes",
    "bwd_us",
    "bwd_comm",
    "bwd_bytes",
    "wg_us",
    "dp_comm",
    "dp_bytes",
    "process",
)


def parse(path) -> Tuple[Dict[str, float], List[dict]]:
    lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
    head = lines[0].replace("\t", " ").split()
    meta: Dict[str, float] = {"kind": head[0]}
    for i, tok in enumerate(head[1:-1], 1):
        if tok.endswith(":"):
            try:
                meta[tok[:-1]] = float(head[i + 1])
            except ValueError:
                pass
    rows = []
    for line in lines[2:]:
        parts = line.split()
        if len(parts) < len(FIELDS):
            continue
        r = dict(zip(FIELDS, parts))
        for k in ("fwd_us", "bwd_us", "wg_us"):
            r[k] = float(r[k]) / 1e3  # ns -> us
        for k in ("fwd_bytes", "bwd_bytes", "dp_bytes"):
            r[k] = float(r[k])
        rows.append(r)
    return meta, rows


def _coll(tr, kind, group, nbytes, deps, scope, stats, skip_unsupported):
    base = kind.split("_")[0]
    if base == "NONE" or nbytes <= 0 or len(group) < 2:
        return tuple(deps)
    if base not in KINDS or "_" in kind:
        if not skip_unsupported:
            raise NotImplementedError(f"SimAI collective {kind} is not supported")
        key = "skipped_" + kind.lower()
        stats[key] = stats.get(key, 0) + 1
        return tuple(deps)
    coll = KINDS[base]
    P = len(group)
    if coll == Collective.ALLREDUCE:
        rl, lb = [[0]] * P, max(1, int(nbytes))
    else:  # nbytes is the whole buffer (nccl-tests convention, as SimAI)
        rl, lb = [[r] for r in range(P)], max(1, int(nbytes // P))
    (ev,) = CommEvent.from_rank_limbs(
        tr.new_id(),
        tuple(group),
        coll,
        [rl],
        lb,
        Origin.CROSS_PARTITION,
        fusion=True,
        deps=tuple(deps),
        scope=scope,
    )
    tr.events.append(ev)
    stats["collectives"] = stats.get("collectives", 0) + 1
    stats["comm_bytes"] = stats.get("comm_bytes", 0) + ev.buffer_bytes
    return (ev.id,)


def _compute(tr, gpu, us, deps, scope):
    ev = ComputeEvent(
        id=tr.new_id(),
        gpu=gpu,
        kind="llm_compute",
        limbs=0,
        deps=tuple(deps),
        scope=scope,
        meta={"duration_us": float(us)},
    )
    tr.events.append(ev)
    return ev.id


def build(tr, path, dp=1, passes=1, skip_unsupported=False) -> dict:
    """Append ``passes`` training iterations of the workload file to ``tr``."""
    meta, rows = parse(path)
    tp = int(meta.get("model_parallel_NPU_group", 1))
    if int(meta.get("pp", 1)) > 1 or int(meta.get("ep", 1)) > 1:
        raise NotImplementedError("pipeline / expert parallel SimAI workloads")
    stats: Dict[str, float] = {"tp": tp, "dp": dp, "rows": len(rows)}
    tp_group = tuple(range(tp))

    def dp_group(t):
        return tuple(d * tp + t for d in range(dp))

    cur = {g: () for g in tp_group}
    wg_pending: Dict[tuple, tuple] = {}
    for p in range(passes):
        for i, r in enumerate(rows):  # forward
            for g in tp_group:
                deps = tuple(cur[g]) + wg_pending.pop((i, g), ())
                cur[g] = (_compute(tr, g, r["fwd_us"], deps, f"p{p}/fwd/{r['name']}"),)
            size = r["fwd_bytes"]
            size = 4096 if 0 < size < 4096 else size
            dep = tuple(x for g in tp_group for x in cur[g])
            out = _coll(
                tr,
                r["fwd_comm"],
                tp_group,
                size,
                dep,
                f"p{p}/fwd/{r['name']}",
                stats,
                skip_unsupported,
            )
            cur = {g: out for g in tp_group}
        for i in reversed(range(len(rows))):  # backward
            r = rows[i]
            for g in tp_group:
                cur[g] = (_compute(tr, g, r["bwd_us"], cur[g], f"p{p}/ig/{r['name']}"),)
            dep = tuple(x for g in tp_group for x in cur[g])
            out = _coll(
                tr,
                r["bwd_comm"],
                tp_group,
                r["bwd_bytes"],
                dep,
                f"p{p}/ig/{r['name']}",
                stats,
                skip_unsupported,
            )
            cur = {g: out for g in tp_group}
            for t, g in enumerate(tp_group):
                wg = _compute(tr, g, r["wg_us"], cur[g], f"p{p}/wg/{r['name']}")
                cur[g] = (wg,)
                wg_pending[(i, g)] = _coll(
                    tr,
                    r["dp_comm"],
                    dp_group(t),
                    r["dp_bytes"],
                    (wg,),
                    f"p{p}/dp/{r['name']}",
                    stats,
                    skip_unsupported,
                )
    for g in tp_group:  # the last pass ends when its weight gradients are reduced
        rest = tuple(x for (i, h), v in wg_pending.items() if h == g for x in v)
        _compute(tr, g, 0.0, tuple(cur[g]) + rest, "iteration_end")
    return stats
