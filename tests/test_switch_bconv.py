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
