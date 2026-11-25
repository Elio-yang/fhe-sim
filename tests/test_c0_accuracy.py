"""C0: the affine kernel-time model and its two-parameter calibration."""

import pytest

from experiments import common
from simfhe.multigpu.gpu_model import GpuModel
from simfhe.netsim.analytic import NetConfig, time_collective
from tests.test_analytic import bcast_ag


def test_calibrated_constant_matches_a_fresh_fit():
    # Protocol (a): kernel_fixed_us fitted with the scale on P = 1 and P = 8 (Cerium
    # Table 1), starting from the raw b200 preset; gpu_model.py stores the result.
    from simfhe.multigpu.gpu_model import CERIUM_KERNEL_FIXED_US, CERIUM_SCALE

    def m1(P, c):
        cfg = common.baseline(**{"system.gpus": P, "system.gpu": "b200"})
        return common.with_gpu(cfg, kernel_fixed_us=c, launch_per="event")

    c, _ = common.fit_param(m1, 0.0, 20.0, 8, iters=30)
    assert c == pytest.approx(CERIUM_KERNEL_FIXED_US, abs=0.005)
    s = common.scale_for(m1(1, CERIUM_KERNEL_FIXED_US))
    assert s == pytest.approx(CERIUM_SCALE, rel=1e-9)


def test_cli_reproduces_the_paper(tmp_path):
    # The CLI with the shipped config gives the calibrated times (14.5 and 7.50 ms).
    from simfhe import run

    for P, ms in ((1, 14.5), (8, 7.5)):
        res = run.main(
            [
                str(run.CONFIG_DIR / "bootstrap_p8.yaml"),
                "--set",
                f"system.gpus={P}",
                "--out",
                str(tmp_path / str(P)),
            ]
        )
        assert res.makespan / 1000 == pytest.approx(ms, rel=2e-3)


def test_force_override():
    # Explicit GPU keys in cfg win, unless force=True.
    cfg = common.with_gpu(common.baseline(), kernel_fixed_us=4.274)
    assert (
        common.with_gpu(cfg, kernel_fixed_us=2.0)["system"]["gpu"]["kernel_fixed_us"]
        == 4.274
    )
    forced = common.with_gpu(cfg, force=True, kernel_fixed_us=2.0)
    assert forced["system"]["gpu"]["kernel_fixed_us"] == 2.0


def test_default_calibration_hits_p1_and_p8():
    out = {}
    for P in (1, 8):
        res, _ = common.bootstrap_run(
            common.calibrated(common.baseline(**{"system.gpus": P}))
        )
        out[P] = res.makespan / 1000
    assert out[1] == pytest.approx(14.5, rel=1e-9)
    assert out[8] == pytest.approx(7.5, rel=2e-3)


def test_closed_form_scale():
    # T1(s) = F + W / s at P = 1 (one GPU, back-to-back events).
    cfg = common.with_gpu(common.baseline(**{"system.gpus": 1}), kernel_fixed_us=3.0)
    s = common.scale_for(cfg, 12.0)
    res, _ = common.bootstrap_run(common.with_scale(cfg, s))
    assert res.makespan / 1000 == pytest.approx(12.0, rel=1e-9)


def test_affine_kernel_time_and_alias():
    from tests.test_obs_invariants import mixed_trace

    e = next(e for e in mixed_trace(8).compute_events if e.kind == "mod_up")
    g = GpuModel(kernel_fixed_us=4.0)
    assert g.kernel_time_us(e) == pytest.approx(4.0 + g.work_us(e))
    assert g.fixed_us(e) == 4.0
    assert GpuModel(kernel_launch_us=2.5).kernel_fixed_us == 2.5  # old name


def test_latency_knobs():
    # net.latency_scale multiplies the latency part; collective_overhead_us adds to it.
    ev = bcast_ag()
    base = time_collective(ev)
    t = time_collective(ev, NetConfig(latency_scale=2.0, collective_overhead_us=10.0))
    assert t.latency_us == pytest.approx(2 * base.latency_us + 10.0)
    assert t.bandwidth_us == pytest.approx(base.bandwidth_us)
