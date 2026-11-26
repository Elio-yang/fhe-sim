"""Branch simai-scale: cluster topology, flow model, NCCL flows, co-simulation."""

import pytest

from experiments.common import baseline, calibrated
from simfhe import run
from simfhe.multigpu.events import Collective, CommEvent, Origin
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.cluster import Cluster, build_links, path
from simfhe.netsim.cosim import merge_traces, schedule_on_cluster
from simfhe.netsim.flowsim import Flow, max_min_rates, simulate
from simfhe.netsim.nccl_flows import (
    NCCL_BASE_US,
    NCCL_STEP_US,
    NcclFlowConfig,
    collective_time,
    ring_order,
)

LB = 256 * 1024


def _ev(coll, group, m):
    P = len(group)
    if coll == Collective.ALLREDUCE:
        rl = [list(range(m))] * P
    else:
        rl = [list(range(r * m, (r + 1) * m)) for r in range(P)]
    (e,) = CommEvent.from_rank_limbs(
        1, tuple(group), coll, [rl], LB, Origin.BCAST_KS, fusion=True
    )
    return e


def test_paths_nvlink_rail_and_pxn():
    c = Cluster(servers=4, servers_per_leaf=2)
    lg = build_links(c)
    names = lambda p: [lg.name[i] for i in p]  # noqa: E731
    assert names(path(lg, 0, 3)) == ["g0>nv0", "nv0>g3"]
    assert names(path(lg, 0, 8)) == ["g0>net", "net>g8"]  # same rail, same leaf
    far = names(path(lg, 0, 16))  # same rail, other pod: through a spine
    assert far[0] == "g0>net" and far[-1] == "net>g16" and len(far) == 4
    pxn = names(path(lg, 1, 8))  # other rail: NVLink to GPU 0, then rail 0
    assert pxn[:3] == ["g1>nv0", "nv0>g0", "g0>net"]


def test_max_min_fairness_and_flow_times():
    cap = [10.0, 5.0]
    f1, f2, f3 = Flow(1, (0,), 1e3), Flow(2, (0, 1), 1e3), Flow(3, (1,), 1e3)
    r = max_min_rates([f1, f2, f3], cap)
    assert r[2] == pytest.approx(2.5) and r[3] == pytest.approx(2.5)
    assert r[1] == pytest.approx(7.5)
    # two flows on one 10 GB/s link: 1 MB each at 5 GB/s = 200 us, + 1 us latency
    a, b = Flow(1, (0,), 1e6), Flow(2, (0,), 1e6)
    assert simulate([a, b], [10.0], [1.0]) == pytest.approx(201.0)
    c = Flow(3, (0,), 1e6, after=(1,))
    simulate([Flow(1, (0,), 1e6), c], [10.0], [1.0])
    assert c.start_us == pytest.approx(101.0 + 1.0)


def test_rings_are_rail_aligned():
    c = Cluster(servers=2)
    for ch in range(8):
        ring = ring_order(c, list(range(16)), ch)
        assert len(ring) == 16 and sorted(ring) == list(range(16))
        exit0, entry1 = ring[7], ring[8]
        assert c.local(exit0) == c.local(entry1)  # one rail between the servers


def test_ring_on_one_server_matches_closed_form():
    c = Cluster(servers=1)
    S = 8 * 7 * LB
    t, alg = collective_time(
        _ev(Collective.ALLGATHER, range(8), 7), c, NcclFlowConfig(algorithm="ring")
    )
    chunk = S / 8 / 8
    step = (
        NCCL_STEP_US["nvlink"] + 2 * c.nvlink_lat_us + chunk / (1e3 * c.nvlink_GBps / 2)
    )
    # each GPU link carries 8 channels: one inbound and one outbound flow per channel
    assert t == pytest.approx(
        NCCL_BASE_US
        + 7
        * (
            NCCL_STEP_US["nvlink"]
            + 2 * c.nvlink_lat_us
            + 8 * chunk / (1e3 * c.nvlink_GBps)
        ),
        rel=0.05,
    )
    assert alg == "ring" and step > 0


def test_oversubscription_slows_cross_pod_traffic():
    g = [s * 8 for s in range(4)]  # one GPU per server, rail 0
    # one spine, so each cross-pod flow sees the whole leaf uplink (ECMP pins a flow
    # to one spine)
    full = Cluster(servers=4, servers_per_leaf=2, spines=1)
    over = Cluster(servers=4, servers_per_leaf=2, oversubscription=8.0, spines=1)
    e = _ev(Collective.ALLREDUCE, g, 64)
    t_full = collective_time(e, full, NcclFlowConfig(algorithm="ring"))[0]
    t_over = collective_time(e, over, NcclFlowConfig(algorithm="ring"))[0]
    assert t_over > t_full


def test_cosim_contention_between_two_jobs():
    # two 16-GPU bootstraps on four servers, interleaved so both jobs cross between
    # the two pods (2 servers per leaf) over the same oversubscribed leaf uplinks
    cfg = calibrated(baseline(**{"system.gpus": 16, "system.topology": "b200x16"}))
    cp, net, gpu, sched = run.build(cfg)
    from simfhe.workloads import bootstrap_cerium

    jobs = []
    for _ in range(2):
        tr = Trace(cp)
        bootstrap_cerium.bootstrap(tr)
        jobs.append(tr)
    a = {g: (g // 8) * 16 + g % 8 for g in range(16)}  # servers 0 and 2
    b = {g: (g // 8) * 16 + 8 + g % 8 for g in range(16)}  # servers 1 and 3
    merged = merge_traces([(jobs[0], a), (jobs[1], b)], cp)
    c = Cluster(servers=4, servers_per_leaf=2, spines=1, oversubscription=4.0)
    alone_tr = merge_traces([(jobs[0], a)], cp)
    alone, _ = schedule_on_cluster(alone_tr, net, gpu, sched, c, contention=True)
    both, info = schedule_on_cluster(merged, net, gpu, sched, c, contention=True)
    assert both.makespan > alone.makespan
    assert info["passes"] >= 2
