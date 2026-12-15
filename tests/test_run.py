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


def test_bundled_config_from_another_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert run.load_config("bootstrap_p8.yaml") == run.load_config(
        CONFIGS / "bootstrap_p8.yaml"
    )
    # A local file with the same name still takes precedence.
    write(tmp_path, {"system": {"gpus": 2}}, "bootstrap_p8.yaml")
    assert run.load_config("bootstrap_p8.yaml")["system"]["gpus"] == 2
    with pytest.raises(FileNotFoundError):
        run.load_config(tmp_path / "missing" / "bootstrap_p8.yaml")


@pytest.mark.parametrize("item", ["system.gpus", "=8", "system..gpus=8", "run.out="])
def test_malformed_override_reports_usage(item, capsys):
    with pytest.raises(SystemExit) as exc:
        run.main(["bootstrap_p8.yaml", "--set", item])
    assert exc.value.code == 2
    assert "expected --set KEY=VALUE" in capsys.readouterr().err


def test_config_requires_a_mapping(tmp_path):
    with pytest.raises(ValueError, match="expected a YAML mapping"):
        run.load_config(write(tmp_path, ["bad"]))


def test_run_provenance_is_independent_of_working_directory(tmp_path, monkeypatch):
    from simfhe.obs.export import git_hash

    expected = git_hash()
    monkeypatch.chdir(tmp_path)
    assert git_hash() == expected


@pytest.mark.parametrize("app", ["llama_matmul", "bert_gelu"])
def test_cli_reports_repeated_calls_and_active_gpus(tmp_path, capsys, app):
    cfg = {
        "baseline": "cerium_as_implemented",
        "workload": {"type": "suite", "app": app},
    }
    result = run.main([str(write(tmp_path, cfg)), "--out", str(tmp_path / "out")])
    output = capsys.readouterr().out
    if app == "llama_matmul":
        nodes = result.trace.comm_events
        calls = sum(e.count for e in nodes)
        assert calls > len(nodes)
        assert f"{calls} collective calls ({len(nodes)} communication nodes)" in output
    else:
        assert len(result.gpus) < 8
        assert f"{len(result.gpus)} active GPUs (8 configured)" in output


def _ladder(tmp_path, policy, name):
    cfg = run.load_config(None, [])
    cfg = run.deep_merge(cfg, run.load_baseline("cerium_as_implemented"))
    cfg["workload"] = {"type": "mixed"}
    cfg["system"]["switch"]["policy"] = policy
    cfg["run"]["sweep"] = {f"system.switch.F{i}": [False, True] for i in (1, 2, 3, 4)}
    cfg["run"]["sweep_mode"] = "ladder"
    out = sweep.run_sweep(cfg, tmp_path / name)
    return list(csv.DictReader(open(out / "sweep.csv")))


def test_available_policy_ladder_never_slower(tmp_path):
    # switch.policy = available: a feature only adds a candidate, so each ladder step
    # (baseline, +F1, +F2, +F3, +F4) is at most as slow as the one before.
    rows = _ladder(tmp_path, "available", "avail")
    t = [float(r["makespan_us"]) for r in rows]
    assert all(b <= a + 1e-9 for a, b in zip(t, t[1:]))
    assert {r["switch_policy"] for r in rows} == {"available"}


def test_force_policy_can_be_slower(tmp_path):
    # Forcing F1 puts the P/2 half-group AllGathers on NVLS, which NCCL's model
    # rates slower than ring there (review of A5).
    rows = _ladder(tmp_path, "force", "force")
    assert float(rows[1]["makespan_us"]) > float(rows[0]["makespan_us"])


def test_gpu_preset_dict():
    cfg = run.load_config(None, ["system.gpu={preset: h100, ops_eff: 0.5}"])
    _, _, gpu, _ = run.build(cfg)
    assert gpu.name == "h100" and gpu.ops_eff == 0.5


def test_dotted_keys_below_a_preset_string(tmp_path):
    # gpu: b200_cerium (a string) becomes {preset: b200_cerium} when a deeper key is set,
    # both through --set and in a sweep.
    cfg = run.load_config(None, ["system.gpu.kernel_fixed_us=2.0"])
    assert cfg["system"]["gpu"] == {"preset": "b200_cerium", "kernel_fixed_us": 2.0}
    _, _, gpu, _ = run.build(cfg)
    assert gpu.kernel_fixed_us == 2.0 and gpu.name == "b200_cerium"
    assert (
        run.get_dotted(run.load_config(None, []), "system.gpu.preset") == "b200_cerium"
    )
    cfg = run.load_config(None, [])
    cfg["workload"] = {"type": "rescale"}
    cfg["run"]["sweep"] = {"system.gpu.kernel_fixed_us": [1.0, 2.0]}
    rows = list(
        csv.DictReader(open(sweep.run_sweep(cfg, tmp_path / "s") / "sweep.csv"))
    )
    assert len(rows) == 2 and float(rows[0]["makespan_us"]) < float(
        rows[1]["makespan_us"]
    )
    cfg["run"]["sweep_mode"] = "one_at_a_time"
    rows = list(
        csv.DictReader(open(sweep.run_sweep(cfg, tmp_path / "o") / "sweep.csv"))
    )
    assert len(rows) == 3
