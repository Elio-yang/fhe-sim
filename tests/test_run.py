"""A5: config files, the runner and sweeps (PLAN 4.10, 7.5)."""

import csv
import json
from pathlib import Path

import pytest
import yaml

from simfhe import run
from simfhe.obs import sweep

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def write(tmp_path, cfg, name="cfg.yaml"):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_defaults_baseline_file_and_overrides(tmp_path):
    p = write(
        tmp_path,
        {
            "baseline": "cerium_as_implemented",
            "workload": {"type": "rescale"},
            "system": {"gpus": 4},
        },
    )
    cfg = run.load_config(p, ["system.switch.F1=true", "run.out=x"])
    assert cfg["system"]["gpus"] == 4  # file beats baseline
    assert cfg["system"]["collective_algorithm"]["allgather"] == "nccl_like"  # baseline
    assert cfg["system"]["switch"]["F1"] is True  # --set, parsed as YAML
    assert cfg["system"]["topology"] == "b200x8"  # default
    cp, net, gpu, sched = run.build(cfg)
    assert cp.P == 4 and net.switch.F1 and sched.staging_copies


def test_run_writes_directory_and_reproduces(tmp_path):
    p = write(
        tmp_path,
        {
            "workload": {"type": "keyswitch", "scheme": "agg", "giant_steps": 2},
            "run": {"out": str(tmp_path / "a"), "dump_trace": True},
        },
    )
    res = run.main([str(p)])
    out = tmp_path / "a"
    for name in (
        "config.json",
        "summary.json",
        "collectives.csv",
        "timeline.json",
        "events.jsonl",
    ):
        assert (out / name).exists()
    # PLAN A5: one config file reproduces a run (here, the recorded config.json).
    again = run.main([str(out / "config.json"), "--out", str(tmp_path / "b")])
    assert again.makespan == res.makespan
    a = json.loads((out / "summary.json").read_text())
    b = json.loads((tmp_path / "b" / "summary.json").read_text())
    assert a == b


def test_grid_sweep(tmp_path):
    cfg = run.load_config(None, [])
    cfg["workload"] = {"type": "rescale"}
    cfg["run"]["sweep"] = {"system.gpus": [2, 4, 8], "system.switch.F1": [False, True]}
    out = sweep.run_sweep(cfg, tmp_path / "s")
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert len(rows) == 6
    assert {r["system.gpus"] for r in rows} == {"2", "4", "8"}
    f1 = [r for r in rows if r["system.switch.F1"] == "True"]
    assert all("switch_multicast" in r["algorithms"] for r in f1)
    assert len(list(out.glob("run_*"))) == 6


def test_ladder_and_one_at_a_time(tmp_path):
    cfg = run.load_config(None, [])
    cfg["workload"] = {"type": "mixed"}
    feats = {f"system.switch.F{i}": [False, True] for i in (1, 2, 3, 4)}
    cfg["run"]["sweep"], cfg["run"]["sweep_mode"] = feats, "ladder"
    rows = list(
        csv.DictReader(open(sweep.run_sweep(cfg, tmp_path / "l") / "sweep.csv"))
    )
    assert len(rows) == 5  # baseline, +F1, +F2, +F3, +F4
    assert (
        rows[0]["system.switch.F1"] == "False" and rows[4]["system.switch.F4"] == "True"
    )
    cfg["run"]["sweep"] = {"system.gpus": [2, 4, 8]}
    cfg["run"]["sweep_mode"] = "one_at_a_time"
    rows = list(
        csv.DictReader(open(sweep.run_sweep(cfg, tmp_path / "o") / "sweep.csv"))
    )
    assert [r["system.gpus"] for r in rows] == ["", "2", "4"]  # base is 8


def test_bad_names_fail_loudly(tmp_path):
    with pytest.raises(KeyError):
        run.load_config(write(tmp_path, {"baseline": "nope"}))
    cfg = run.load_config(None, ["workload.type=nope"])
    with pytest.raises(KeyError):
        run.run_config(cfg, tmp_path / "x", write=False)


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_configs_build(path):
    cfg = run.load_config(path)
    cp, net, gpu, sched = run.build(cfg)
    assert cp.P == cfg["system"]["gpus"]
