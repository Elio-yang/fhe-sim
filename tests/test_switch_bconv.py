"""G1: F5, in-switch basis conversion (simfhe/netsim/switch_compute.py and the F5
lowering of the broadcast key switch)."""

import pytest

from experiments.common import baseline, calibrated
from simfhe import run
from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.lowering import Trace, bcast_ks
from simfhe.netsim.analytic import NetConfig, switch_step
from simfhe.netsim.scheduler import schedule
from simfhe.netsim.switch_compute import SwitchCompute, time_switch_op
from simfhe.obs import metrics

N = 1 << 16


def _ks(P, f5=True, rotations=1, L=51):
    tr = Trace(CeriumParams(P=P, switch_bconv=f5))
    bcast_ks(tr, tr.ciphertext(L), rotations=rotations)
    return tr


def test_mac_hand_check_L51_P8():
    # Digits 13, 13, 13, 12 and K = 13 at L = 51 (broadcast, any P).
    tr = _ks(8)
    up, down = tr.switch_events
    assert up.macs == (3 * 13 * 51 + 12 * 52) * N == 171_245_568
    assert down.macs == 2 * 13 * 51 * N == 86_900_736
    assert up.macs + down.macs == 258_146_304


def test_bytes_conserved():
    # ModUp: up = every limb once; down = per digit the L - alpha_d complement plus
    # the K special limbs split across GPUs. ModDown: up = 2K special limbs, down =
    # 2L limbs, each exactly once.
    tr = _ks(8)
    up, down = tr.switch_events
    assert sum(up.up_limbs) == 51
    assert sum(up.down_limbs) == (51 - 13) * 3 + (51 - 12) + 4 * 13
    assert sum(down.up_limbs) == 2 * 13
    assert sum(down.down_limbs) == 2 * 51


def test_total_work_matches_one_gpu():
    # Without F5 the GPUs replicate the special limbs (total ops 2.33x one GPU at P =
    # 8); with F5 the GPU ops plus the switch MACs (a mult and an add each) are the
    # 1-GPU ops.
    def ops(tr):
        return sum((e.mults + e.adds) * e.count for e in tr.compute_events)

    one = ops(_ks(1, f5=False))
    base = ops(_ks(8, f5=False))
    tr = _ks(8)
    total = ops(tr) + 2 * sum(e.macs for e in tr.switch_events)
    assert base / one == pytest.approx(2.33, abs=0.01)
    assert total / one == pytest.approx(1.0, abs=0.01)


def test_hoisted_group_shares_modup():
    tr = _ks(8, rotations=4)
    kinds = [e.kind for e in tr.switch_events]
    assert kinds.count("bconv_modup") == 1 and kinds.count("bconv_moddown") == 4


def test_f5_off_and_one_gpu_unchanged():
    assert not _ks(8, f5=False).switch_events
    assert not _ks(1, f5=True).switch_events  # no switch with one GPU


def test_switch_op_timing():
    tr = _ks(8)
    ev = tr.switch_events[0]
    net = NetConfig(latency_model="alpha_beta")
    lat, bw = switch_step(net, 8)
    up = max(ev.up_limbs) * ev.limb_bytes / (1e3 * bw)
    down = max(ev.down_limbs) * ev.limb_bytes / (1e3 * bw)
    sc = SwitchCompute(mac_rate_per_s=1e12, op_latency_us=1.0)
    comp = ev.macs / 1e12 * 1e6
    t = time_switch_op(ev, net, sc)
    # one switch step (GPU -> switch -> GPU), the shape of an in-switch ReduceScatter
    assert t.time_us == pytest.approx(lat + 1.0 + max(up, comp, down))
    sf = time_switch_op(ev, net, SwitchCompute(mac_rate_per_s=1e12, streaming=False))
    assert sf.time_us == pytest.approx(lat + 1.0 + up + comp + down)
    half = time_switch_op(
        ev, net, SwitchCompute(mac_rate_per_s=1e12, step_latency_scale=0.5)
    )
    assert half.time_us == pytest.approx(t.time_us - lat / 2)
    assert sf.sram_bytes == 51 * N * 4 and t.sram_bytes == 51 * 1024 * 4


@pytest.mark.parametrize("lanes", [1, 2])
def test_lanes_contend(lanes):
    # Two independent 2-GPU key switches: one lane serializes their BConvs, two
    # lanes run them side by side.
    cfg = calibrated(
        baseline(
            **{
                "system.gpus": 4,
                "system.switch": {"F5": True},
                "system.switch_compute": {"mac_rate_per_s": 1e11, "lanes": lanes},
            }
        )
    )
    cp, net, gpu, sched = run.build(cfg)
    tr = Trace(cp)
    bcast_ks(tr, tr.ciphertext(51, (0, 1)))
    bcast_ks(tr, tr.ciphertext(51, (2, 3)))
    res = schedule(tr, net, gpu, sched)
    a, b = tr.switch_events[0], tr.switch_events[2]  # the two ModUps
    overlap = min(res.end[a.id], res.end[b.id]) > max(res.start[a.id], res.start[b.id])
    assert overlap == (lanes == 2)
    s = metrics.summary(res)["switch_compute"]
    assert s["events"] == 4 and s["busy_us"] > 0


def test_run_config_enables_f5():
    cfg = calibrated(baseline(**{"system.gpus": 8, "system.switch": {"F5": True}}))
    cp, net, gpu, sched = run.build(cfg)
    assert cp.switch_bconv and net.switch.F5
    tr = Trace(cp)
    bcast_ks(tr, tr.ciphertext(51))
    res = schedule(tr, net, gpu, sched)
    s = metrics.summary(res)
    assert s["switch_compute"]["macs"] == 258_146_304
    assert sum(b["compute"] for b in metrics.gpu_breakdown(res).values()) > 0


@pytest.mark.parametrize(
    "security, on",
    [
        ({"cc_mode": True}, False),
        ({"cc_mode": True, "fhe_flows_exempt": True}, True),
        ({"cc_mode": True, "nvls_in_cc": True}, True),
    ],
)
def test_f5_gated_by_cc(security, on):
    # The switch cannot compute on link-encrypted residues: like F1-F4, F5 is off
    # under CC unless NVLS stays on or FHE flows are exempt.
    cfg = calibrated(
        baseline(
            **{
                "system.gpus": 8,
                "system.switch": {"F5": True},
                "system.security": security,
            }
        )
    )
    cp, net, gpu, sched = run.build(cfg)
    assert cp.switch_bconv == on
    tr = Trace(cp)
    bcast_ks(tr, tr.ciphertext(51))
    res = schedule(tr, net, gpu, sched)
    assert bool(tr.switch_events) == on
    assert any("F5 requested" in w for w in res.warnings) == (not on)


# -- G2: F6 rescale assist, F7 in-switch accumulators, F8 offload bound -------------


def test_f6_rescale_assist_hand_check():
    from simfhe.multigpu.lowering import rescale

    for drop in (1, 2):
        tr = Trace(CeriumParams(P=8, switch_rescale=True))
        rescale(tr, tr.ciphertext(51), drop=drop)
        (op,) = tr.switch_events
        assert op.kind == "rescale_assist" and not tr.comm_events
        assert op.macs == 2 * drop * (51 - drop) * N
        # up: the dropped limb(s) of both polys from their owners; down: every
        # GPU's own remaining limbs of both polys
        assert sum(op.up_limbs) == 2 * drop
        assert sum(op.down_limbs) == 2 * (51 - drop)


@pytest.mark.parametrize("stream", [False, True])
def test_f7_accumulate_replaces_reducescatter(stream):
    from simfhe.multigpu.cerium_params import AGGREGATION, special_limbs
    from simfhe.multigpu.lowering import agg_ks

    L, P, g = 51, 8, 4
    K = special_limbs(AGGREGATION, L, P, P)  # 7 at P = 8
    cp = CeriumParams(P=P, switch_accumulate=True, switch_accumulate_stream=stream)
    tr = Trace(cp)
    agg_ks(tr, tr.ciphertext(L), giant_steps=g)
    ops = tr.switch_events
    assert not tr.comm_events  # no ReduceScatter
    assert len(ops) == (g if stream else 1)
    assert all(sum(o.up_limbs) == P * 2 * (L + K) for o in ops)
    assert sum(ops[-1].down_limbs) == 2 * (L + P * K)  # own limbs + K each
    # each GPU ModDowns only its own limbs: total ModDown output limbs = L per poly
    md = [e for e in tr.compute_events if e.kind == "mod_down"]
    assert sum(e.limbs for e in md) == L


def test_f7_removes_replicated_moddown_work():
    from simfhe.multigpu.lowering import agg_ks

    def ops(cp):
        tr = Trace(cp)
        agg_ks(tr, tr.ciphertext(51), giant_steps=4)
        return sum(
            (e.mults + e.adds) for e in tr.compute_events if e.kind == "mod_down"
        )

    assert ops(CeriumParams(P=8, switch_accumulate=True)) < ops(CeriumParams(P=8)) / 4


def test_f8_offload_bound():
    from simfhe.multigpu.gpu_model import GpuModel
    from simfhe.multigpu.events import ComputeEvent

    ev = ComputeEvent(0, 0, "mod_up", 10, mults=1e9, adds=1e9, dram_bytes=1e9)
    assert GpuModel().kernel_time_us(ev) > 0
    assert GpuModel(offload_kinds=("mod_up",)).kernel_time_us(ev) == 0.0


def test_g2_flags_from_config_and_cc():
    cfg = calibrated(
        baseline(**{"system.gpus": 8, "system.switch": {"F6": True, "F7_stream": True}})
    )
    cp, net, gpu, sched = run.build(cfg)
    assert cp.switch_rescale and cp.switch_accumulate and cp.switch_accumulate_stream
    cfg = calibrated(
        baseline(
            **{
                "system.gpus": 8,
                "system.switch": {"F7": True},
                "system.security": {"cc_mode": True},
            }
        )
    )
    cp, net, gpu, sched = run.build(cfg)
    assert not cp.switch_accumulate


def test_agg_restructured_baseline():
    # F7's GPU-only baseline: one RS of the (L + K)-limb partials and one AG of the
    # K extension limbs, then ModDown of own limbs only (L in all); no switch op.
    from simfhe.multigpu.lowering import agg_ks

    tr = Trace(CeriumParams(P=8, agg_restructured=True))
    agg_ks(tr, tr.ciphertext(51), giant_steps=4)
    kinds = [e.collective.value for e in tr.comm_events]
    assert kinds == ["reducescatter", "allgather"] and not tr.switch_events
    md = [e for e in tr.compute_events if e.kind == "mod_down"]
    assert sum(e.limbs for e in md) == 51
    ag = tr.comm_events[1]
    assert sum(ag.real_limbs) == 2 * 7  # K = 7 extension limbs of both polys
