"""Artifact checks exercise both the fast path and isolated subprocess output."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import reproduce


def test_smoke_runs_from_outside_checkout(tmp_path):
    command = [sys.executable, str(Path(reproduce.__file__).resolve()), "--out", "demo"]
    run = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    dest = tmp_path / "demo"
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["mode"] == "smoke" and summary["status"] == "pass"
    assert summary["tables"]["signatures.csv"] == 8
    with (dest / "smoke.csv").open() as f:
        rows = {r["check"]: float(r["actual"]) for r in csv.DictReader(f)}
    assert rows["Simple penalty without NVLS"] > rows["Expanded penalty without NVLS"]
    assert rows["CT x CT local restoration"] > rows["CT x CT distributed restoration"]
    assert rows["CT x CT local traffic"] < rows["CT x CT distributed traffic"]
    assert rows["Multicast packets"] == 3584


def test_full_writes_fresh_tables_and_propagates_mismatch(tmp_path, monkeypatch):
    # Run one small survey through the actual subprocess instead of all sweeps.
    monkeypatch.setattr(reproduce, "JOBS", [("matrix_grid", "gemm_placement", "grid")])
    monkeypatch.setattr(reproduce, "supporting_tables", lambda out, summary: None)
    rel = Path("gemm_placement/grid.csv")
    ref = reproduce.REFERENCE / rel
    before = ref.read_bytes()
    dest = tmp_path / "run"
    assert reproduce.main(["--full", "--out", str(dest)]) == 0
    assert (dest / rel).is_file() and ref.read_bytes() == before
    # Corrupt only the test's private copy of the reference table.
    changed = tmp_path / "reference"
    for path in (rel, reproduce.EXTRACT):
        (changed / path).parent.mkdir(parents=True, exist_ok=True)
        (changed / path).write_bytes((reproduce.REFERENCE / path).read_bytes())
    (changed / rel).write_bytes(before.splitlines(keepends=True)[0])
    monkeypatch.setattr(reproduce, "REFERENCE", changed)
    assert reproduce.main(["--full", "--out", str(dest)]) == 1
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["status"] == "fail" and "grid.csv" in summary["error"]


@pytest.mark.parametrize(
    "args",
    [
        ["--out", str(reproduce.REFERENCE)],
        ["--out", str(reproduce.REFERENCE / "gemm_system")],
        ["--workers", "0"],
    ],
)
def test_unsafe_destination_or_worker_count_is_rejected(args):
    with pytest.raises(SystemExit) as e:
        reproduce.main(args)
    assert e.value.code == 2


def test_numeric_tolerance_does_not_hide_changed_counts(tmp_path):
    ref = tmp_path / "expected.csv"
    out = tmp_path / "actual.csv"
    header = "count,model_ms,build_median_ms\n"
    ref.write_text(header + "4294967296,7.5,2.1\n")
    out.write_text(header + "4294967296,7.500000001,3.5\n")
    assert reproduce.compare(ref, out, reproduce.HOST_FIELDS) == 1
    out.write_text(header + "4294967297,7.500000001,3.5\n")
    with pytest.raises(ValueError, match="count"):
        reproduce.compare(ref, out, reproduce.HOST_FIELDS)
    out.write_text(header + "4294967296,7.5,nan\n")
    with pytest.raises(ValueError, match="build_median_ms"):
        reproduce.compare(ref, out, reproduce.HOST_FIELDS)


def test_plot_controls_reject_modified_savings(tmp_path):
    from scripts.plot_results import CONTROLS, control_table

    dest = tmp_path / CONTROLS
    dest.parent.mkdir()
    with (reproduce.REFERENCE / CONTROLS).open() as src:
        rows = list(csv.DictReader(src))
    for row in rows:
        if row["service"] == "replacement":
            row["saving_pct"] = "-999"
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Switch savings"):
        control_table(tmp_path)


def test_plot_output_protects_both_result_sets(tmp_path):
    from scripts.plot_results import main

    source = tmp_path / "input"
    for path in (source, source / "subdir", reproduce.REFERENCE / "plots"):
        with pytest.raises(SystemExit) as exc:
            main(["--results", str(source), "--out", str(path)])
        assert exc.value.code == 2
        assert not path.exists()
