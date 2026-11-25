"""A7 experiment scripts run end to end and reproduce key numbers (fast ones only;
E3 and E5 take tens of seconds and are run by hand into results/)."""

import csv
import json

import pytest

from experiments import common, e1_keyswitch, e2_bootstrap_traffic, e6_cc


def test_calibration_hits_14_5_ms():
    cfg = common.calibrated(common.baseline(**{"system.gpus": 1}))
    res, _ = common.bootstrap_run(cfg)
    assert res.makespan / 1000 == pytest.approx(14.5, rel=1e-6)


def test_e1(tmp_path, capsys):
    e1_keyswitch.main(["--out", str(tmp_path)])
    rows = list(csv.DictReader(open(tmp_path / "keyswitch.csv")))
    p8 = {r["ks"]: r for r in rows if r["P"] == "8"}
    # Paper pins (tests/test_paper_numbers.py): 3.32x / 2.33x and 4.53x / 1.73x.
    assert round(float(p8["bcast"]["per_gpu_speedup"]), 2) == 3.32
    assert round(float(p8["agg_g8"]["total_ops_growth"]), 2) == 1.73
    # the replication law (r fitted on P = 2) predicts the broadcast KS at P = 8
    b = p8["bcast"]
    assert float(b["r_fit_p2"]) == pytest.approx(0.1897, abs=1e-4)
    assert float(b["per_gpu_speedup_model"]) == pytest.approx(
        float(b["per_gpu_speedup"]), rel=2e-3
    )
    assert float(b["total_ops_model"]) == pytest.approx(
        float(b["total_ops_growth"]), rel=1e-6
    )
    assert (tmp_path / "fig_ks_speedup.pdf").exists()
    assert (tmp_path / "fig_ks_total_work.pdf").exists()


def test_e2(tmp_path, capsys):
    e2_bootstrap_traffic.main(["--out", str(tmp_path)])
    s = json.loads((tmp_path / "summary.json").read_text())
    # as compiled (E4): 46 AG + 8 RS + 6 AR, as in Cerium's ll.functions at P = 8
    assert s["collectives"] == 60 and s["by_type"]["allreduce"] == 6
    assert s["calls_below_crossover"] == 60
    assert (tmp_path / "run" / "timeline.json").exists()
    assert (tmp_path / "fig_phase_bytes.pdf").exists()
    assert (tmp_path / "fig_size_cdf.pdf").exists()


def test_e6(tmp_path, capsys):
    e6_cc.main(["--out", str(tmp_path)])
    rows = {r["variant"]: r for r in csv.DictReader(open(tmp_path / "cc.csv"))}
    assert float(rows["CC on"]["bootstrap_slowdown"]) > 1.0
    assert float(rows["CC on, FHE flows exempt (what-if)"]["bootstrap_slowdown"]) == 1.0
    ring = float(rows["CC on"]["allreduce_ring_busbw_ratio"])
    assert ring == pytest.approx(156 / 185, abs=0.02)
