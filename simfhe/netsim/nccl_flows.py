"""NCCL collectives as flows on a scale-out cluster (branch simai-scale).

SimAI's SimCCL runs NCCL's own code to turn a collective into point-to-point flows.
We port the structure, from NCCL 2.32's source (refs nccl/src):

- ring (NCCL's default across nodes): ``channels`` rings (NCCL channels), each
  carrying S / channels. A ring visits every server's group members in turn; inside
  a server the order is rotated by the channel and alternates direction between
  servers, so consecutive servers are joined through the same rail (NCCL's graph
  search keeps rings rail-aligned; a misaligned hop uses PXN, see cluster.path).
  AllGather / ReduceScatter: P - 1 steps, AllReduce 2 (P - 1); in every step every
  rank sends one chunk (S / P / channels) to its ring successor, after receiving the
  previous step's chunk from its predecessor;
- hierarchical (NCCL's NVLS-tree / ASTRA-sim localBWAware shape): ReduceScatter
  inside each server over NVLink, then a ring among the GPUs of the same local rank
  (one per rail, in parallel), then AllGather inside each server; AllReduce is RS
  then AG; AllGather the mirror.

Latency per step from NCCL's tuning constants (tuning/cost_model.cc, Simple
protocol): 3.4 us on NVLink, 14.0 us on the network, plus the base 8.4 us once per
call. Flows share links max-min fairly (flowsim.py). Groups above ``flow_limit``
ranks use the symmetric fast path: one step's flows are solved once and every step
of the ring is taken to cost the same (exact for an isolated ring; no contention
with other traffic).
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from simfhe.multigpu.events import Collective, CommEvent
from simfhe.netsim.cluster import Cluster, LinkGraph, build_links, path
from simfhe.netsim.flowsim import Flow, max_min_rates, simulate

ALGORITHMS = ("ring", "hierarchical", "auto")
NCCL_BASE_US = 8.4  # ring, Simple
NCCL_STEP_US = {"nvlink": 3.4, "net": 14.0}  # ring, Simple


@dataclass(frozen=True)
class NcclFlowConfig:
    algorithm: str = "auto"  # auto: the faster of ring and hierarchical (NCCL tunes)
    channels: int = 8
    flow_limit: int = 64  # ranks above which the symmetric fast path is used

    def __post_init__(self):
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}")


def ring_order(c: Cluster, group: Sequence[int], channel: int) -> List[int]:
    """The ring of ``channel`` over ``group`` (see the module docstring)."""
    servers: Dict[int, List[int]] = {}
    for g in sorted(group, key=lambda g: (c.server(g), c.local(g))):
        servers.setdefault(c.server(g), []).append(g)
    out: List[int] = []
    for k, s in enumerate(sorted(servers)):
        mem = servers[s]
        r = channel % len(mem)
        seq = mem[r:] + mem[:r]
        out += seq if k % 2 == 0 else list(reversed(seq))
    return out


def _step_us(c: Cluster, a: int, b: int) -> float:
    return NCCL_STEP_US["nvlink" if c.server(a) == c.server(b) else "net"]


def _ring_flows(c, lg, group, steps, chunk, channels, after, ids, t0=0.0):
    """Flows of a ring collective; returns (flows, last flow id per rank & channel).

    ``after`` chains a hierarchical stage onto the previous one by each rank's LAST
    SEND of that stage (not its last receive, which is its predecessor's last send);
    in a symmetric ring the two end within one step of each other."""
    flows: List[Flow] = []
    last: Dict[Tuple[int, int], int] = {}
    for ch in range(channels):
        ring = ring_order(c, group, ch)
        n = len(ring)
        prev = {i: after.get((ring[i], ch)) or after.get(ring[i]) for i in range(n)}
        for k in range(steps):
            cur = {}
            for i in range(n):
                src, dst = ring[i], ring[(i + 1) % n]
                dep = []
                p = prev.get((i - 1) % n) if k else prev.get(i)
                if p is not None:
                    dep += list(p) if isinstance(p, tuple) else [p]
                fid = next(ids)
                flows.append(
                    Flow(
                        fid,
                        path(lg, src, dst, ch),
                        chunk,
                        release_us=t0,
                        after=tuple(dep),
                        delay_us=_step_us(c, src, dst),
                    )
                )
                cur[i] = fid
            prev = cur
        for i in range(n):
            last[(ring[i], ch)] = prev[i]
    return flows, last


def _counter(start=0):
    i = start
    while True:
        yield i
        i += 1


def flows_for(
    c: Cluster,
    lg: LinkGraph,
    coll: Collective,
    group,
    S: float,
    alg: str,
    channels: int,
    t0: float = 0.0,
    ids=None,
    one_way: bool = False,
):
    """Flows of one collective of buffer S (bytes, nccl-tests convention). A
    ``one_way`` call (CommEvent.one_way: a 2-rank AllGather whose second rank sends
    nothing) is one send from group[0] to group[1], split over the channels."""
    ids = ids or _counter()
    P = len(group)
    if P < 2:
        return []
    if one_way and P == 2:
        a, b = group
        return [
            Flow(
                next(ids),
                path(lg, a, b, ch),
                S / 2 / channels,
                release_us=t0,
                delay_us=_step_us(c, a, b),
            )
            for ch in range(channels)
        ]
    if alg == "ring":
        steps = 2 * (P - 1) if coll == Collective.ALLREDUCE else P - 1
        chunk = S / P / channels
        return _ring_flows(c, lg, group, steps, chunk, channels, {}, ids, t0)[0]
    # hierarchical: inside servers, then across (one ring per local rank)
    by_server: Dict[int, List[int]] = {}
    by_local: Dict[int, List[int]] = {}
    for g in group:
        by_server.setdefault(c.server(g), []).append(g)
        by_local.setdefault(c.local(g), []).append(g)
    n_in = max(len(v) for v in by_server.values())
    stages = []
    if coll in (Collective.REDUCESCATTER, Collective.ALLREDUCE):
        stages += [("in", S), ("out", S / n_in)]
    if coll in (Collective.ALLGATHER, Collective.ALLREDUCE):
        stages += [("out", S / n_in), ("in", S)]
    flows: List[Flow] = []
    after: Dict = {}
    for where, buf in stages:
        groups = by_server.values() if where == "in" else by_local.values()
        new_after: Dict = {}
        for sub in groups:
            if len(sub) < 2:
                for g in sub:
                    for ch in range(channels):
                        if (g, ch) in after:
                            new_after[(g, ch)] = after[(g, ch)]
                continue
            m = len(sub)
            fl, last = _ring_flows(
                c, lg, sub, m - 1, buf / m / channels, channels, after, ids, t0
            )
            flows += fl
            new_after.update(last)
        after = new_after
    return flows


def _algorithm_time(c, lg, coll, group, S, alg, cfg, one_way=False) -> float:
    P = len(group)
    if P > cfg.flow_limit:  # symmetric fast paths
        if alg == "hierarchical":
            return NCCL_BASE_US + _fast_hier(c, lg, coll, group, S, cfg)
        return NCCL_BASE_US + _fast_ring(c, lg, coll, group, S, cfg)
    flows = flows_for(c, lg, coll, group, S, alg, cfg.channels, one_way=one_way)
    return NCCL_BASE_US + simulate(flows, lg.cap, lg.lat)


def _fast_ring(c, lg, coll, group, S, cfg) -> float:
    """Symmetric fast path: solve one ring step, multiply by the step count."""
    P = len(group)
    steps = 2 * (P - 1) if coll == Collective.ALLREDUCE else P - 1
    chunk = S / P / cfg.channels
    flows = []
    step_lat = 0.0
    for ch in range(cfg.channels):
        ring = ring_order(c, group, ch)
        for i in range(P):
            a, b = ring[i], ring[(i + 1) % P]
            p = path(lg, a, b, ch)
            flows.append(Flow(len(flows), p, chunk))
            step_lat = max(step_lat, _step_us(c, a, b) + sum(lg.lat[x] for x in p))
    rates = max_min_rates(flows, lg.cap)
    slowest = max(chunk / (1e3 * rates[f.id]) for f in flows)
    return steps * (step_lat + slowest)


def _fast_hier(c, lg, coll, group, S, cfg) -> float:
    by_server: Dict[int, List[int]] = {}
    by_local: Dict[int, List[int]] = {}
    for g in group:
        by_server.setdefault(c.server(g), []).append(g)
        by_local.setdefault(c.local(g), []).append(g)
    n_in = max(len(v) for v in by_server.values())
    t = 0.0
    parts = []
    if coll in (Collective.REDUCESCATTER, Collective.ALLREDUCE):
        parts += [
            (Collective.REDUCESCATTER, by_server, S),
            (Collective.REDUCESCATTER, by_local, S / n_in),
        ]
    if coll in (Collective.ALLGATHER, Collective.ALLREDUCE):
        parts += [
            (Collective.ALLGATHER, by_local, S / n_in),
            (Collective.ALLGATHER, by_server, S),
        ]
    for sub_coll, groups, buf in parts:
        # all sub-groups run in parallel on disjoint resources (symmetric): take one
        sub = max(groups.values(), key=len)
        if len(sub) > 1:
            t += _fast_ring(c, lg, sub_coll, sub, buf, cfg)
    return t


_LG_CACHE: Dict[Cluster, LinkGraph] = {}


def links_of(c: Cluster) -> LinkGraph:
    if c not in _LG_CACHE:
        _LG_CACHE[c] = build_links(c)
    return _LG_CACHE[c]


def collective_time(
    ev: CommEvent, c: Cluster, cfg: NcclFlowConfig = None, gpu_map=None
) -> Tuple[float, str]:
    """(time us, algorithm) of one collective in isolation. ``gpu_map`` maps trace GPU
    ids to cluster GPU ids (default identity)."""
    cfg = cfg or NcclFlowConfig()
    lg = links_of(c)
    group = [gpu_map[g] if gpu_map else g for g in ev.group]
    S = ev.buffer_bytes
    algs = ("ring", "hierarchical") if cfg.algorithm == "auto" else (cfg.algorithm,)
    if ev.one_way and len(group) == 2:
        algs = ("ring",)
    best = None
    for alg in algs:
        t = _algorithm_time(c, lg, ev.collective, group, S, alg, cfg, ev.one_way)
        if best is None or t < best[0]:
            best = (t, alg)
    return best
