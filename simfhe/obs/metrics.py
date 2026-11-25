"""Metrics computed from a ScheduleResult and its interval log (PLAN 7.2).

Per-GPU breakdown (sums to the makespan, PLAN 7.6):
  compute       time the compute stream is busy;
  exposed_comm  comm-stream time not overlapped by compute;
  wait          idle time before the GPU's last activity (waiting on dependencies);
  imbalance     idle time after the GPU's last activity, up to the makespan.
hidden_comm (comm overlapped by compute) is reported separately.
"""

from collections import defaultdict
from typing import Dict, List

from simfhe.multigpu.events import ComputeEvent, HostCopyEvent, SwitchOpEvent
from simfhe.obs.log import (
    COMM,
    COMPUTE,
    HOST,
    LINK,
    SWITCH_COMPUTE,
    intersect_length,
    length,
)


def _spans(log, resource):
    return [(i.start, i.end) for i in log.on(resource)]


def gpu_breakdown(res) -> Dict[int, Dict[str, float]]:
    out = {}
    T = res.makespan
    for g in res.gpus:
        comp = _spans(res.log, f"gpu{g}.{COMPUTE}")
        comm = _spans(res.log, f"gpu{g}.{COMM}")
        host = _spans(res.log, f"gpu{g}.{HOST}")
        c, m = length(comp), length(comm)
        hidden = intersect_length(comp, comm)
        exposed = m - hidden
        last = max((e for _, e in comp + comm), default=0.0)
        active = length(comp + comm)
        out[g] = {
            "compute": c,
            "exposed_comm": exposed,
            "wait": last - active,
            "imbalance": T - last,
            "hidden_comm": hidden,
            "comm": m,
            # host copies run on their own stream; a stall waiting for one is "wait"
            "host": length(host),
            "hidden_host": intersect_length(comp, host),
        }
    return out


def critical_path(res) -> List[int]:
    """Event ids on the critical path, first to last (via binding predecessors)."""
    if not res.end:
        return []
    eid = max(res.end, key=lambda k: res.end[k])
    path = []
    while eid is not None:
        path.append(eid)
        eid = res.pred.get(eid)
    return path[::-1]


def critical_path_composition(res) -> Dict[str, float]:
    comp = defaultdict(float)
    for eid in critical_path(res):
        dur = res.end[eid] - res.start[eid]
        if isinstance(res.event(eid), ComputeEvent):
            comp["compute"] += dur
        elif isinstance(res.event(eid), HostCopyEvent):
            comp["host"] += dur
        elif isinstance(res.event(eid), SwitchOpEvent):
            comp["switch_bconv"] += dur
        else:
            t = res.timings[eid]
            n = res.event(eid).count
            comp["comm_latency"] += t.latency_us * n
            comp["comm_bandwidth"] += t.bandwidth_us * n
            comp["comm_staging"] += res.staging_us.get(eid, 0.0) * n
    return dict(comp)


def kernel_rows(res) -> List[dict]:
    rows = []
    for e in res.trace.compute_events:
        rows.append(
            {
                "id": e.id,
                "gpu": e.gpu,
                "kind": e.kind,
                "scope": e.scope,
                "limbs": e.limbs,
                "mults": e.mults,
                "adds": e.adds,
                "dram_bytes": e.dram_bytes,
                "kernels": e.kernels,
                "count": e.count,
                "start_us": res.start[e.id],
                "end_us": res.end[e.id],
                "bound": res.gpu.bound(e),
            }
        )
    return rows


def collective_rows(res) -> List[dict]:
    """One row per collective call (metrics C), with start, end and exposed time."""
    comp = {g: _spans(res.log, f"gpu{g}.{COMPUTE}") for g in res.gpus}
    rows = []
    for e in res.trace.comm_events:
        s, t_end = res.start[e.id], res.end[e.id]
        exposed = [
            (t_end - s) - intersect_length([(s, t_end)], comp[g]) for g in e.group
        ]
        row = res.timings[e.id].to_row()
        row.update(
            scope=e.scope,
            part=e.part,
            count=e.count,
            group=" ".join(map(str, e.group)),
            start_us=s,
            end_us=t_end,
            staging_us=res.staging_us.get(e.id, 0.0),
            exposed_us=sum(exposed) / len(exposed),
        )
        rows.append(row)
    return rows


def link_rows(res) -> List[dict]:
    """Per link and direction (metrics D): bytes by kind, busy time, utilization."""
    T = res.makespan or 1.0
    by_link = defaultdict(list)
    for i in res.log.intervals:
        if i.kind == LINK:
            by_link[i.resource].append(i)
    rows = []
    for name in sorted(by_link):
        ivs = by_link[name]
        total = sum(i.bytes for i in ivs)
        real = sum(i.real_bytes for i in ivs)
        busy = length([(i.start, i.end) for i in ivs])
        row = {
            "link": name.split(":", 1)[1],
            "bytes": total,
            "real_bytes": real,
            "padding_bytes": total - real,
            "busy_us": busy,
            "utilization": busy / T,
        }
        for coll in ("allgather", "reducescatter", "allreduce"):
            row[f"bytes_{coll}"] = sum(i.bytes for i in ivs if i.label == coll)
        rows.append(row)
    return rows


def traffic_matrix(res) -> Dict[tuple, float]:
    """Logical bytes between endpoints ("gpu<g>" or "sw"), summed over the run.

    Ring: each rank sends to the next rank. Direct: a rank's bytes are split evenly
    over its peers. Switch algorithms: GPU to switch and switch to GPU.
    """
    tm = defaultdict(float)
    for e in res.trace.comm_events:
        t = res.timings[e.id]
        v, G, n = t.volume, e.group, e.count
        for r, g in enumerate(G):
            if t.algorithm == "ring":
                tm[(f"gpu{g}", f"gpu{G[(r + 1) % len(G)]}")] += v.send[r] * n
            elif t.algorithm == "direct":
                for h in G:
                    if h != g:
                        tm[(f"gpu{g}", f"gpu{h}")] += v.send[r] * n / (len(G) - 1)
            else:
                tm[(f"gpu{g}", "sw")] += v.send[r] * n
                tm[("sw", f"gpu{g}")] += v.recv[r] * n
    return dict(tm)


def switch_stats(res) -> Dict[str, float]:
    """Bytes into and out of the switch, and what it replicated or absorbed.

    Every GPU-to-GPU byte crosses the one switch. bytes_in + replicated - absorbed
    = bytes_out (conservation, PLAN 7.6).
    """
    s = defaultdict(float)
    for e in res.trace.comm_events:
        t = res.timings[e.id]
        i, o = sum(t.volume.send) * e.count, sum(t.volume.recv) * e.count
        s["bytes_in"] += i
        s["bytes_out"] += o
        s["real_bytes_in"] += sum(t.volume.send_real) * e.count
        if t.algorithm == "switch_multicast":
            s["replicated"] += o - i
        elif t.algorithm == "switch_reduce":
            s["absorbed"] += i - o
        s[f"calls_{t.algorithm}"] += e.count
    for k in ("replicated", "absorbed"):
        s.setdefault(k, 0.0)
    return dict(s)


def scope_rows(res, depth: int = 1) -> List[dict]:
    """Per scope prefix (first `depth` labels): wall span, compute and comm time."""
    agg = {}
    for e in res.trace.events:
        key = "/".join(e.scope.split("/")[:depth]) if e.scope else "(none)"
        a = agg.setdefault(
            key,
            {
                "scope": key,
                "start_us": float("inf"),
                "end_us": 0.0,
                "compute_us": 0.0,
                "comm_us": 0.0,
                "wire_bytes": 0.0,
                "collectives": 0,
            },
        )
        s, t = res.start[e.id], res.end[e.id]
        a["start_us"], a["end_us"] = min(a["start_us"], s), max(a["end_us"], t)
        if isinstance(e, ComputeEvent):
            a["compute_us"] += t - s
        elif isinstance(e, HostCopyEvent):
            a["host_us"] = a.get("host_us", 0.0) + t - s
        elif isinstance(e, SwitchOpEvent):
            a["comm_us"] += t - s
            a["switch_bconv"] = a.get("switch_bconv", 0) + e.count
        else:
            a["comm_us"] += t - s
            a["wire_bytes"] += res.timings[e.id].wire_bytes * e.count
            a["collectives"] += e.count
    rows = list(agg.values())
    for a in rows:
        a["span_us"] = a["end_us"] - a["start_us"]
    return sorted(rows, key=lambda a: a["start_us"])


def switch_compute_stats(res) -> dict:
    """F5: switch BConvs, MACs, busy time of the engine, bytes up / down, the peak
    SRAM a BConv needs (times the lanes), and GPU-equivalents of the MAC rate."""
    from simfhe.netsim.switch_compute import gpu_equivalent_rate

    evs = [e for e in res.trace.events if isinstance(e, SwitchOpEvent)]
    sc = res.net.switch_compute
    lanes = sorted({i.resource for i in res.log.intervals if i.kind == SWITCH_COMPUTE})
    busy = sum(length(_spans(res.log, lane)) for lane in lanes)
    t = res.switch_timings
    return {
        "events": sum(e.count for e in evs),
        "macs": sum(e.macs * e.count for e in evs),
        "busy_us": busy,
        "up_bytes": sum(t[e.id].up_bytes * e.count for e in evs),
        "down_bytes": sum(t[e.id].down_bytes * e.count for e in evs),
        "sram_peak_bytes": max((t[e.id].sram_bytes for e in evs), default=0.0)
        * sc.lanes,
        "sram_bytes_knob": sc.sram_bytes,
        "mac_rate_gpu_equivalents": sc.mac_rate_per_s / gpu_equivalent_rate(res.gpu),
    }


def _host_summary(res, bd, cp_comp) -> dict:
    """Host-to-GPU copies: bytes and busy time; ``exposed_us`` is the copy time on the
    critical path (the delay copies add to the makespan), ``hidden_fraction`` = 1 -
    exposed / the busiest GPU's copy time (Cerium's "share of host-to-GPU transfer
    hidden"); ``compute_overlap_fraction`` is the copy time that overlaps compute on
    the same GPU (copies may also run while the GPU waits on other GPUs)."""
    host_us = sum(b["host"] for b in bd.values())
    busiest = max((b["host"] for b in bd.values()), default=0.0)
    overlap = sum(b["hidden_host"] for b in bd.values())
    nbytes = sum(
        e.nbytes * e.count for e in res.trace.events if isinstance(e, HostCopyEvent)
    )
    exposed = cp_comp.get("host", 0.0)
    return {
        "bytes": nbytes,
        "busy_us": host_us,
        "exposed_us": exposed,
        "hidden_fraction": max(0.0, 1 - exposed / busiest) if busiest else 0.0,
        "compute_overlap_fraction": overlap / host_us if host_us else 0.0,
    }


def summary(res) -> dict:
    """End-to-end metrics (metrics A, plus B/E totals)."""
    T = res.makespan
    bd = gpu_breakdown(res)
    cp_comp = critical_path_composition(res)
    n = max(len(bd), 1)
    comm_total = sum(b["comm"] for b in bd.values())
    hidden = sum(b["hidden_comm"] for b in bd.values())
    colls = res.trace.comm_events
    wire = sum(res.timings[e.id].wire_bytes * e.count for e in colls)
    real = sum(res.timings[e.id].real_bytes * e.count for e in colls)
    by_type, by_alg, by_origin = defaultdict(int), defaultdict(int), defaultdict(int)
    latency_bound = 0
    for e in colls:
        t = res.timings[e.id]
        by_type[t.collective] += e.count
        by_alg[t.algorithm] += e.count
        by_origin[t.origin] += e.count
        latency_bound += e.count * (t.bound == "latency")
    notes = sorted({note for e in colls for note in res.timings[e.id].notes})
    return {
        "makespan_us": T,
        "gpus": len(res.gpus),
        "events": {"compute": len(res.trace.compute_events), "comm": len(colls)},
        "breakdown_mean_us": {
            k: sum(b[k] for b in bd.values()) / n
            for k in ("compute", "exposed_comm", "wait", "imbalance", "hidden_comm")
        },
        "comm_hidden_fraction": hidden / comm_total if comm_total else 0.0,
        "host": _host_summary(res, bd, cp_comp),
        "switch_compute": switch_compute_stats(res),
        "critical_path_us": cp_comp,
        "bytes": {"wire": wire, "real": real, "padding": wire - real},
        "collectives": {
            "by_type": dict(by_type),
            "by_algorithm": dict(by_alg),
            "by_origin": dict(by_origin),
            "latency_bound": latency_bound,
        },
        "switch": switch_stats(res),
        "warnings": list(getattr(res.trace, "warnings", [])) + list(res.warnings),
        "switch_policy": res.net.switch.policy,
        "notes": notes,
    }


__all__ = [
    "gpu_breakdown",
    "critical_path",
    "critical_path_composition",
    "kernel_rows",
    "collective_rows",
    "link_rows",
    "traffic_matrix",
    "switch_stats",
    "scope_rows",
    "summary",
]
