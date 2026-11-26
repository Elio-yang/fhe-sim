"""Schedule a trace on a scale-out cluster with the flow model (branch simai-scale).

1. Every collective that spans servers gets its isolated flow-model time on the
   cluster (nccl_flows.collective_time; cached per collective, group and size).
   Collectives inside one server keep the calibrated L1 time (NCCL's ring / NVLS
   model, analytic.py), which the flow model does not replace.
2. With ``contention``: the flows of all collectives that the schedule runs at the
   same time are simulated together, each released at its scheduled start (the
   flows of one collective follow its ring dependencies), so concurrent traffic of
   two collectives (or two jobs) shares links max-min fairly. Each collective's time
   becomes the time from its start to its last flow's end (plus NCCL's base
   latency); the schedule is redone with those times; repeat until no time changes
   by more than ``tol`` or ``iterations`` passes.

Collectives on groups above the flow limit keep their isolated (symmetric fast
path) time. Events repeated ``count`` times are treated as one call for contention.
``merge_traces`` puts several traces (jobs) on one cluster for mixed tenancy.
"""

from dataclasses import replace
from typing import Dict, List, Sequence, Tuple

from simfhe.multigpu.lowering import Trace
from simfhe.netsim.cluster import Cluster
from simfhe.netsim.flowsim import simulate
from simfhe.netsim.nccl_flows import (
    NCCL_BASE_US,
    NcclFlowConfig,
    collective_time,
    flows_for,
    links_of,
)
from simfhe.netsim.scheduler import schedule


def isolated_times(trace, cluster: Cluster, cfg: NcclFlowConfig):
    """{event id: (us, algorithm)} for every collective of the trace."""
    cache: Dict[tuple, Tuple[float, str]] = {}
    out = {}
    for e in trace.comm_events:
        if len({cluster.server(g) for g in e.group}) < 2:
            continue  # inside one server: the L1 model
        key = (e.collective, e.group, e.buffer_bytes, e.one_way)
        if key not in cache:
            cache[key] = collective_time(e, cluster, cfg)
        out[e.id] = cache[key]
    return out


def _contended(trace, res, cluster, cfg, algs) -> Dict[int, float]:
    lg = links_of(cluster)
    flows, owner = [], {}
    ids = iter(range(10**9))
    for e in trace.comm_events:
        if e.id not in algs or len(e.group) > cfg.flow_limit or e.id not in res.start:
            continue
        fl = flows_for(
            cluster,
            lg,
            e.collective,
            list(e.group),
            e.buffer_bytes,
            algs[e.id],
            cfg.channels,
            t0=res.start[e.id],
            ids=ids,
            one_way=e.one_way,
        )
        for f in fl:
            owner[f.id] = e.id
        flows += fl
    if not flows:
        return {}
    simulate(flows, lg.cap, lg.lat)
    end: Dict[int, float] = {}
    for f in flows:
        e = owner[f.id]
        end[e] = max(end.get(e, 0.0), f.end_us)
    return {e: NCCL_BASE_US + t - res.start[e] for e, t in end.items()}


def schedule_on_cluster(
    trace,
    net,
    gpu,
    sched,
    cluster: Cluster,
    cfg: NcclFlowConfig = None,
    contention=True,
    iterations: int = 4,
    tol: float = 0.01,
):
    """(ScheduleResult, info) of ``trace`` on ``cluster`` (see the module doc)."""
    cfg = cfg or NcclFlowConfig()
    iso = isolated_times(trace, cluster, cfg)
    times = {e: t for e, (t, _) in iso.items()}
    algs = {e: a for e, (_, a) in iso.items()}
    res = schedule(trace, net, gpu, replace(sched, comm_time_us=dict(times)))
    passes = 1
    if contention:
        for _ in range(iterations):
            new = _contended(trace, res, cluster, cfg, algs)
            change = max(
                (abs(new[e] - times[e]) / max(times[e], 1e-9) for e in new), default=0
            )
            times.update(new)
            res = schedule(trace, net, gpu, replace(sched, comm_time_us=dict(times)))
            passes += 1
            if change <= tol:
                break
    info = {
        "passes": passes,
        "isolated_us": {e: t for e, (t, _) in iso.items()},
        "final_us": times,
        "algorithms": algs,
    }
    return res, info


def merge_traces(parts: Sequence[Tuple[Trace, object]], cp=None) -> Trace:
    """One trace holding several jobs, ids renumbered: (trace, placement) each, the
    placement an int offset or a {job GPU: cluster GPU} map."""
    out = Trace(cp or parts[0][0].cp)
    for tr, place in parts:

        def at(g, place=place):
            return place[g] if isinstance(place, dict) else g + place

        remap = {}
        for e in tr.events:
            ne = replace(e, id=out.new_id())
            remap[e.id] = ne.id
            ne.deps = tuple(remap[d] for d in e.deps if d in remap)
            if hasattr(ne, "group"):
                ne.group = tuple(at(g) for g in e.group)
            if hasattr(ne, "gpu"):
                ne.gpu = at(e.gpu)
            out.events.append(ne)
    return out


def job_spans(res, gpu_sets: Sequence[set]) -> List[float]:
    """Makespan of each job of a merged trace, given each job's cluster GPUs."""
    spans = []
    for gs in gpu_sets:
        end = 0.0
        for e in res.trace.events:
            if e.id not in res.end:
                continue
            on = {e.gpu} if hasattr(e, "gpu") else set(getattr(e, "group", ()))
            if on & gs:
                end = max(end, res.end[e.id])
        spans.append(end)
    return spans
