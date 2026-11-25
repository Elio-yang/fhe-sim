"""Milestone B1: topology presets, B1 algorithms (halving-doubling, tree,
hierarchical) and their per-message cost model (simfhe/netsim/topo_time.py)."""

import pytest

from experiments.common import baseline, calibrated
from simfhe import run
from simfhe.multigpu.events import Collective, CommEvent, Origin
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.analytic import NetConfig, candidate_algorithms, time_collective
from simfhe.netsim.collectives import Algorithm, volume
from simfhe.netsim.scheduler import schedule
from simfhe.netsim.topology import PRESETS, fabric
from simfhe.workloads import bootstrap_cerium

MiB = 1 << 20


def ev(coll, P, S):
    if coll == Collective.ALLREDUCE:
        rl, lb = [[0]] * P, S
    else:
        rl, lb = [[r] for r in range(P)], S // P
    (e,) = CommEvent.from_rank_limbs(
        0, tuple(range(P)), coll, [rl], int(lb), Origin.BCAST_KS, fusion=True
    )
    return e


def t(fab, coll, alg, P, S, model="alpha_beta"):
    key = coll.value
    net = NetConfig(fabric=fabric(fab), latency_model=model, **{key: alg})
    return time_collective(ev(coll, P, S), net)


def test_presets_and_group_dims():
    assert {"mesh4", "ring8", "pcie8", "b200x16", "nvl16", "nvl32", "nvl64"} <= set(
        PRESETS
    )
    f = fabric("b200x16")
    assert [(d.kind, d.size) for d in f.group_dims(16)] == [
        ("switch", 8),
        ("switch", 2),
    ]
    assert [(d.kind, d.size) for d in f.group_dims(4)] == [("switch", 4)]
    assert fabric("b200x8").legacy_switch and fabric("nvl16").legacy_switch
    assert not fabric("mesh4").legacy_switch


def test_ring_on_mesh_hand_check():
    # alpha_beta: sync + (n - 1) x (hop latency + c / bw); NCCL's ring on a mesh runs
    # rings over disjoint links, so a step gets the GPU's full bandwidth.
    f = fabric("mesh4")
    d = f.dimensions[0]
    S = 64 * MiB
    c = S / 4
    got = t("mesh4", Collective.ALLGATHER, "ring", 4, S)
    want = 2.0 + 3 * (d.latency_us + c / (1e3 * d.bw_GBps))
    assert got.time_us == pytest.approx(want)


def test_halving_doubling_on_ring_pays_contention():
    # On a physical ring, the distance-4 step of 8 GPUs crosses 4 links and every
    # link carries 4 messages; halving-doubling is far slower than ring there, while
    # on a switch it is not.
    S = 256 * MiB
    ring = t("ring8", Collective.ALLGATHER, "ring", 8, S).time_us
    hd = t("ring8", Collective.ALLGATHER, "halving_doubling", 8, S).time_us
    assert hd > 4 * ring
    sw_hd = t("b200x8", Collective.ALLGATHER, "halving_doubling", 8, S).time_us
    sw_ring = t("b200x8", Collective.ALLGATHER, "ring", 8, S).time_us
    assert sw_hd < 1.1 * sw_ring


def test_two_servers_nic_bound():
    # b200x16: a flat ring crosses a 50 GB/s NIC every step; direct sends 8 of its
    # 15 chunks over the NIC; hierarchical AllReduce moves only S / 8 across.
    S = 256 * MiB
    c = S / 16
    ring = t("b200x16", Collective.ALLGATHER, "ring", 16, S)
    assert ring.bandwidth_us == pytest.approx(15 * c / (1e3 * 50.0))
    direct = t("b200x16", Collective.ALLGATHER, "direct", 16, S)
    assert direct.bandwidth_us == pytest.approx(8 * c / (1e3 * 50.0))
    ar = {
        a: t("b200x16", Collective.ALLREDUCE, a, 16, S).time_us
        for a in ("ring", "direct", "halving_doubling", "hierarchical")
    }
    assert min(ar, key=ar.get) == "hierarchical"


def test_tree_moves_two_buffers():
    e = ev(Collective.ALLREDUCE, 8, 64 * MiB)
    v = volume(e, Algorithm.TREE)
    assert v.send[0] == 2 * 64 * MiB and v.steps == 2 * 3
    assert (
        volume(ev(Collective.ALLGATHER, 8, 64 * MiB), Algorithm.HALVING_DOUBLING).steps
        == 3
    )


def test_algorithm_validation_and_best():
    with pytest.raises(ValueError):
        NetConfig(allgather="tree")  # tree is AllReduce only
    net = NetConfig(fabric=fabric("b200x16"), allreduce="best")
    cands, _ = candidate_algorithms(ev(Collective.ALLREDUCE, 16, MiB), net)
    assert Algorithm.HIERARCHICAL in cands and Algorithm.SWITCH_REDUCE not in cands
    best = time_collective(ev(Collective.ALLREDUCE, 16, 256 * MiB), net)
    each = [
        t("b200x16", Collective.ALLREDUCE, a.value, 16, 256 * MiB, "nccl").time_us
        for a in cands
    ]
    assert best.time_us == pytest.approx(min(each))


def test_legacy_nccl_like_unchanged():
    # nccl_like on the Milestone A switch still offers only ring and NVLS.
    net = NetConfig(allgather="nccl_like")
    cands, _ = candidate_algorithms(ev(Collective.ALLGATHER, 8, MiB), net)
    assert cands == [Algorithm.RING, Algorithm.SWITCH_MULTICAST]


@pytest.mark.parametrize(
    "topology, P", [("mesh4", 4), ("ring8", 8), ("pcie8", 8), ("b200x16", 16)]
)
def test_bootstrap_runs_on_every_preset(topology, P):
    cfg = calibrated(
        baseline("ring_only", **{"system.gpus": P, "system.topology": topology})
    )
    cp, net, gpu, sched = run.build(cfg)
    tr = Trace(cp)
    bootstrap_cerium.bootstrap(tr)
    res = schedule(tr, net, gpu, sched)
    assert res.makespan > 0


def test_pcie_is_slowest():
    times = {}
    for topo in ("b200x8", "ring8", "pcie8"):
        cfg = calibrated(
            baseline("ring_only", **{"system.gpus": 8, "system.topology": topo})
        )
        cp, net, gpu, sched = run.build(cfg)
        tr = Trace(cp)
        bootstrap_cerium.bootstrap(tr)
        times[topo] = schedule(tr, net, gpu, sched).makespan
    assert times["pcie8"] > times["ring8"] and times["pcie8"] > times["b200x8"]
