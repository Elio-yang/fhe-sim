"""Collective time on multi-block topologies (Milestone B1, PLAN 5.1-5.3).

The Milestone A single switch keeps its original model (analytic._time_with). This
module times the B1 algorithms (halving-doubling, double binary tree, hierarchical)
on any fabric, and every algorithm on the B1 fabrics (fully connected, ring, PCIe,
multi-dimensional). It is ASTRA-sim's per-message, congestion-unaware model with
link sharing inside one step:

- a step in which every GPU sends ``msg`` bytes to the peer ``d`` positions away
  ("shift d") costs, on one dimension:
  - switch / pcie: 2 hops (GPU, switch, GPU); the GPU's link at full bandwidth;
  - fully connected: 1 hop; one pair link, bw / (size - 1);
  - ring: h = min(d, size - d) hops; every directed link carries h messages, each
    at bw / 2 (a GPU's bandwidth is split over its two neighbors);
- an all-to-all step (direct): switch / pcie and fully connected: (size - 1) msg
  through the GPU's links; ring: the per-link load of shortest-path routing.

Algorithms (P = n GPUs on one dimension, chunk c = S / n):
- ring: n - 1 shift-1 steps of c (AllReduce: 2 (n - 1));
- direct: one all-to-all step of c (AllReduce: ReduceScatter + AllGather);
- halving-doubling (n a power of two): log2 n steps of distance 2^k and 2^k c
  bytes (ReduceScatter: the reverse; AllReduce: both);
- tree (AllReduce only): double binary tree, 2 log2 n steps of latency and about
  2 S per GPU each way, pipelined (one 2 S / bw term);
- switch multicast / reduce: as analytic (switch dimensions only).
On several dimensions (a group spanning servers):
- ring, halving-doubling, tree run flat: each step costs its slowest dimension (a
  ring crosses the slow link every step, as NCCL's multi-node ring);
  halving-doubling steps use the dimension their XOR partner differs in;
- direct across dimensions: each message crosses the highest dimension its two GPUs
  differ in, so dimension k carries (size_k - 1) x (GPUs below k) messages;
- on a ring dimension the ring algorithm runs two counter-rotating rings (full
  bandwidth per neighbor step);
- hierarchical (ASTRA-sim localBWAware): ReduceScatter along dimension 0 on the
  full buffer, then along dimension 1 on S / size_0, ...; AllGather mirrors it (the
  slow dimension first on the small chunk, the fast one last on the full buffer);
  AllReduce = both. Each dimension runs ring.
- halving-doubling is topology-unaware recursive doubling: on b200x16 its largest
  exchange (S / 2) crosses the NIC. A topology-aware order that puts the NIC on
  the smallest step is a known variant, not modeled.

Latency: the alpha_beta model charges hops x dimension latency (+ the switch
traversal on switch dimensions) per step, plus collective_sync_us once. The nccl
model charges NCCL's baseLat once plus, per step, hwLat (NVLink or PCIe per
fabric.hw_lat_kind) for a step on dimension 0 and the slow dimension's own latency
for a step that crosses it.
"""

import math
from typing import List, Tuple

from simfhe.multigpu.events import Collective
from simfhe.netsim.topology import FULLY_CONNECTED, PCIE, SWITCH, Dim, Fabric

# NCCL 2.32 cost_model.cc (Simple protocol): base and NVLink / PCIe hwLat per step.
NCCL_BASE = {"ring": 8.4, "tree": 8.4}
NCCL_HW = {
    "nvlink": {"ring": 3.4, "tree": 4.0},
    "pcie": {"ring": 5.7, "tree": 4.0},
}


def _shift(dim: Dim, d: int, msg: float, switch_ns: float, ring_alg=False):
    """(hops, latency_us, bandwidth us) of one shift-d step. ``ring_alg``: a step of
    the ring algorithm, which NCCL runs as several rings over disjoint links (a mesh)
    or two counter-rotating rings (a ring), so it gets the GPU's full bandwidth."""
    n = dim.size
    if dim.kind in (SWITCH, PCIE):
        return 2, 2 * dim.latency_us + switch_ns / 1000.0, msg / (1e3 * dim.bw_GBps)
    if dim.kind == FULLY_CONNECTED:
        share = dim.bw_GBps if ring_alg else dim.bw_GBps / max(1, n - 1)
        return 1, dim.latency_us, msg / (1e3 * share)
    h = min(d % n, n - d % n) or 1  # ring
    if ring_alg and h == 1:
        return 1, dim.latency_us, msg / (1e3 * dim.bw_GBps)
    load = h / 2 if 2 * h == n else h  # at n / 2 both directions are shortest
    return h, h * dim.latency_us, load * msg / (1e3 * dim.bw_GBps / 2)


def _all_to_all(dim: Dim, msg: float, switch_ns: float):
    n = dim.size
    if dim.kind in (SWITCH, PCIE):
        lat = 2 * dim.latency_us + switch_ns / 1000.0
        return 2, lat, (n - 1) * msg / (1e3 * dim.bw_GBps)
    if dim.kind == FULLY_CONNECTED:
        return 1, dim.latency_us, (n - 1) * msg / (1e3 * dim.bw_GBps)
    dist = sum(min(d, n - d) for d in range(1, n))
    load = msg * dist / 2  # per directed link, shortest paths both ways
    return n // 2, (n // 2) * dim.latency_us, load / (1e3 * dim.bw_GBps / 2)


def _dim_of(dims: List[Dim], d: int):
    """(dimension index, distance along it) holding the XOR partner at distance d
    (halving-doubling on a power-of-two grid)."""
    stride = 1
    for j, dim in enumerate(dims):
        if d < stride * dim.size:
            return j, d // stride
        stride *= dim.size
    return len(dims) - 1, d // max(1, stride // dims[-1].size)


def _steps_on(dims: List[Dim], alg: str, coll: Collective, S: float):
    """[(kind, distance, msg bytes, dimension index or None = flat)] for ``alg``."""
    n = math.prod(d.size for d in dims)
    c = S / n
    out = []
    if alg == "ring":
        k = 2 * (n - 1) if coll == Collective.ALLREDUCE else n - 1
        out += [("ring", 1, c, None)] * k
    elif alg == "direct":
        k = 2 if coll == Collective.ALLREDUCE else 1
        out += [("a2a", 0, c, None)] * k
    elif alg == "halving_doubling":
        lg = int(round(math.log2(n)))
        ag = []
        for k in range(lg):
            j, dd = _dim_of(dims, 2**k)
            ag.append(("shift", dd, (2**k) * c, j))
        rs = list(reversed(ag))
        out += {Collective.ALLGATHER: ag, Collective.REDUCESCATTER: rs}.get(
            coll, rs + ag
        )
    elif alg == "tree":
        lg = max(1, math.ceil(math.log2(n)))
        # double binary tree: each GPU is internal in one tree and a leaf in the
        # other, so it sends about 2 S in all (S / 2 per tree up, S down)
        out += [("ring", 1, 0.0, None)] * (2 * lg) + [("pipe", 1, 2 * S, None)]
    else:
        raise ValueError(alg)
    return out


def _flat_cost(dims: List[Dim], steps, switch_ns, hw=0.0, base=0):
    """Cost of steps on a group spanning dims. A flat step (dimension None) pays its
    slowest dimension; a step on dimension j pays that dimension. Returns
    (alpha-beta latency, bandwidth us, steps, NCCL per-step latency sum): NCCL
    charges hw per step on dimension 0 and the dimension's own latency on steps
    that cross a slower one (``base`` = index of dims[0] in the whole fabric)."""
    lat = bw = nccl = 0.0
    for kind, d, msg, j in steps:
        per = []
        idx = range(len(dims)) if j is None else [j]
        slow = [dims[i].latency_us for i in idx if base + i >= 1]
        nccl += max([hw] + slow)
        if kind == "a2a" and len(dims) > 1 and j is None:
            # flat all-to-all over several dimensions: a message crosses the
            # highest dimension in which the two GPUs differ; dimension k carries
            # (size_k - 1) x (GPUs below it) messages per GPU
            below = 1
            for dim in dims:
                n = dim.size
                hops, la, _ = _all_to_all(dim, msg, switch_ns)
                load = (n - 1) * below * msg
                per.append((hops, la, load / (1e3 * dim.bw_GBps)))
                below *= n
            lat += max(p[1] for p in per)
            bw += max(p[2] for p in per)
            continue
        for i in idx:
            dim = dims[i]
            if kind == "a2a":
                per.append(_all_to_all(dim, msg, switch_ns))
            else:
                per.append(
                    _shift(
                        dim, max(1, d % dim.size or 1), msg, switch_ns, kind != "shift"
                    )
                )
        _, l_s, b_s = max(per, key=lambda t: (t[2], t[1]))
        lat += max(p[1] for p in per)
        bw += b_s if kind != "pipe" else max(p[2] for p in per)
    return lat, bw, len(steps), nccl


def topo_time(
    alg: str, coll: Collective, P: int, S: float, fabric: Fabric, model: str, net
) -> Tuple[float, float, int]:
    """(latency_us, bandwidth_us, steps) of one collective of buffer S bytes on a
    group of P GPUs (see the module docstring)."""
    dims = list(fabric.group_dims(P))
    sw = fabric.switch_latency_ns
    key = "tree" if alg == "tree" else "ring"
    hw = NCCL_HW.get(fabric.hw_lat_kind, NCCL_HW["nvlink"])[key]
    lat = bw = nccl = 0.0
    nsteps = 0

    def add(cost):
        nonlocal lat, bw, nsteps, nccl
        la, b, k, nc = cost
        lat, bw, nsteps, nccl = lat + la, bw + b, nsteps + k, nccl + nc

    p4 = getattr(net, "p4", None)
    p4_stages = 0

    def p4_cost(i, dim, up, down, reduce):
        """One P4 in-network call on dimension i (p4.py): the scale-out ToR (i >= 1,
        SHARP-like, + the NIC hop) or the scale-up switch (i = 0); None if P4 is
        not on that dimension."""
        if p4 is None or dim.kind != SWITCH or len(dims) < 2:
            return None
        if not (p4.scaleout if i >= 1 else p4.scaleup):
            return None
        bw = p4.agg_GBps(dim.bw_GBps) if reduce else p4.multicast_GBps(dim.bw_GBps)
        la = p4.call_latency_us + (dim.latency_us if i >= 1 else 0.0)
        return (la, max(up, down) / (1e3 * bw), 1, la)

    def ring_cost(i, dim, stage, buf):
        return _flat_cost([dim], _steps_on([dim], "ring", stage, buf), sw, hw, base=i)

    def total(c):  # the stage time under the run's latency model
        return (c[3] if model == "nccl" else c[0]) + c[1]

    def stage(ring, p4c):
        """The faster of the ring stage and the P4 call (a P4 runtime offers both;
        for reductions over few servers the ring sends fewer bytes)."""
        nonlocal p4_stages
        if p4c is not None and total(p4c) < total(ring):
            p4_stages += 1
            add(p4c)
        else:
            add(ring)

    if alg == "hierarchical":
        top = len(dims) - 1
        # AllReduce: the top dimension's ReduceScatter + AllGather may run as one
        # in-network AllReduce on the shard (SHARP-like: up and down once)
        merge = None
        if coll == Collective.ALLREDUCE and len(dims) > 1:
            shard = S / math.prod(d.size for d in dims[:top])
            two = [
                ring_cost(top, dims[top], c, shard)
                for c in (Collective.REDUCESCATTER, Collective.ALLGATHER)
            ]
            ring = tuple(x + y for x, y in zip(two[0], two[1]))
            p4c = p4_cost(top, dims[top], shard, shard, True)
            if p4c is not None and total(p4c) < total(ring):
                merge = p4c
        if coll in (Collective.REDUCESCATTER, Collective.ALLREDUCE):
            buf = S
            for i, dim in enumerate(dims):  # fast dimension first, full buffer
                if merge is not None and i == top:
                    p4_stages += 1
                    add(merge)
                    break
                stage(
                    ring_cost(i, dim, Collective.REDUCESCATTER, buf),
                    p4_cost(i, dim, buf, buf / dim.size, True),
                )
                buf /= dim.size
        if coll in (Collective.ALLGATHER, Collective.ALLREDUCE):
            # mirror of the ReduceScatter: slow dimension first on the small chunk
            buf = S / math.prod(d.size for d in dims)
            for i in reversed(range(len(dims))):
                dim = dims[i]
                buf *= dim.size
                if merge is not None and i == top:
                    continue
                stage(
                    ring_cost(i, dim, Collective.ALLGATHER, buf),
                    p4_cost(i, dim, buf / dim.size, buf, False),
                )
    else:
        add(_flat_cost(dims, _steps_on(dims, alg, coll, S), sw, hw))
    if model == "nccl":
        # NCCL's base latency once, unless every stage is a P4 call
        lat = (NCCL_BASE[key] if p4_stages < nsteps else 0.0) + nccl
    elif p4_stages < nsteps:
        lat += net.collective_sync_us
    return lat, bw, nsteps
