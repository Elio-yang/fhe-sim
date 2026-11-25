"""Branch p4-switch: a P4-programmable switch, first order (simfhe/netsim/p4.py)."""

import warnings

import pytest

from experiments.common import baseline, calibrated
from simfhe import run
from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.events import Collective, CommEvent, Origin
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.analytic import NetConfig, SwitchFeatures, time_collective
from simfhe.netsim.p4 import P4Switch
from simfhe.netsim.scheduler import schedule
from simfhe.netsim.topology import fabric
from simfhe.workloads import bootstrap_cerium

LB = CeriumParams().limb_bytes


def _ev(coll, P=8, m=7):
    rl = [list(range(r * m, (r + 1) * m)) for r in range(P)]
    if coll == Collective.ALLREDUCE:
        rl = [list(range(m))] * P
    (ev,) = CommEvent.from_rank_limbs(
        1, tuple(range(P)), coll, [rl], LB, Origin.BCAST_KS, fusion=True
    )
    return ev


def test_bandwidths_follow_the_assumptions():
    p4 = P4Switch(enabled=True)
    line = 721.8
    assert p4.agg_GBps(line) == pytest.approx(line * 256 / 320)
    assert p4.agg_GBps(line, mod=True) == pytest.approx(line * 256 / 320 / 2)
    assert p4.multicast_GBps(line) == pytest.approx(line * 4096 / 4160)
    # the register window binds only with large skew: 16 MiB / (1.3 + 40) us
    assert p4.window_GBps() > 10 * line
    skewed = P4Switch(enabled=True, skew_us=40.0)
    assert skewed.agg_GBps(line) == pytest.approx(16 * 2**20 / (1e3 * 41.3))


@pytest.mark.parametrize("coll", list(Collective))
def test_switch_calls_cost_one_p4_call(coll):
    feat = SwitchFeatures(F1=True, F2=True, F4=True)
    nvls = NetConfig(switch=feat)
    p4 = NetConfig(switch=feat, p4=P4Switch(enabled=True, call_latency_us=3.0))
    a, b = time_collective(_ev(coll), nvls), time_collective(_ev(coll), p4)
    assert a.latency_us == pytest.approx(25.0)
    assert b.latency_us == pytest.approx(3.0)
    assert b.algorithm in ("switch_multicast", "switch_reduce")


def test_rmt_has_no_modular_multiplier():
    cfg = calibrated(baseline("p4_rmt", **{"system.switch.F5": True}))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cp, net, _, _ = run.build(cfg)
    assert not cp.switch_bconv and not net.switch.F5
    assert any("no modular multiplier" in str(x.message) for x in w)
    cp, net, _, _ = run.build(calibrated(baseline("p4_extern")))
    assert cp.switch_bconv and net.p4.extern


def test_f7_adds_run_in_the_pipeline():
    cp, net, gpu, sched = run.build(calibrated(baseline("p4_rmt")))
    tr = Trace(cp)
    bootstrap_cerium.bootstrap(tr)
    res = schedule(tr, net, gpu, sched)
    ops = [e for e in tr.events if type(e).__name__ == "SwitchOpEvent"]
    assert ops and all(e.kind == "accumulate" for e in ops)
    assert all(res.switch_timings[e.id].compute_us == 0.0 for e in ops)
    assert all(res.switch_timings[e.id].latency_us == pytest.approx(4.0) for e in ops)


def test_scaleout_replaces_the_inter_server_ring():
    # A hierarchical AllReduce on two B200 servers: with a P4 ToR the inter-server
    # ReduceScatter + AllGather become one in-network AllReduce on the shard
    # (SHARP-like) when that is faster; with P4 at both levels the NVLink stages
    # are P4 calls too. Each stage takes the faster of ring and P4.
    fab = fabric("b200x16")

    def t(m, where):
        net = NetConfig(
            fabric=fab,
            allreduce="hierarchical",
            p4=P4Switch(enabled=where is not None, where=where or "scaleup"),
        )
        return time_collective(_ev(Collective.ALLREDUCE, P=16, m=m), net)

    small = [t(2, w) for w in (None, "scaleout", "both")]
    assert small[1].time_us < small[0].time_us and small[2].time_us < small[1].time_us
    # all stages P4: RS on NVLink (3 us), one AllReduce at the ToR (3 + 5 us NIC
    # hop), AG on NVLink (3 us); no NCCL base latency
    assert small[2].latency_us == pytest.approx(3.0 + 8.0 + 3.0)
    # large shards over two servers: the ring sends half the bytes, so it stays
    big = [t(40, w) for w in (None, "scaleout")]
    assert big[1].time_us == pytest.approx(big[0].time_us)


def test_p4_off_changes_nothing():
    cfg = calibrated(baseline())
    cp, net, gpu, sched = run.build(cfg)
    assert not net.p4.enabled
    tr = Trace(cp)
    bootstrap_cerium.bootstrap(tr)
    assert schedule(tr, net, gpu, sched).makespan == pytest.approx(7500.0, rel=1e-4)


def test_a_call_spanning_servers_goes_through_the_nics():
    # b200x16: the in-server switch aggregates first, so each NIC carries 1/8 of a
    # GPU's data: per-GPU rate min(NVLink x 0.8, NIC x 0.8 x 8), + one NIC hop.
    p4 = P4Switch(enabled=True, where="both")
    lat, bw = p4.span(fabric("b200x16").group_dims(16), reduce=True)
    assert lat == pytest.approx(5.0)
    assert bw == pytest.approx(min(721.8 * 0.8, 50.0 * 0.8 * 8))
