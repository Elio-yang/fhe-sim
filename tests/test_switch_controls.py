"""Check switch controls and distinguish logical from injected traffic."""

import csv

import pytest

from experiments.common import RESULTS
from experiments.offload_controls import WORKLOADS, evaluate
from scripts.control_table import render


def records(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


def test_control_table_uses_frozen_graphs():
    rows = records("switch_budget/controls.csv")
    assert len(rows) == len(WORKLOADS) * 8
    for app in WORKLOADS:
        subset = [r for r in rows if r["app"] == app]
        ref = next(
            r for r in subset if r["service"] == "nvls" and r["startup_us"] == "25"
        )
        assert len({(r["service"], r["startup_us"]) for r in subset}) == 8
        for row in subset:
            assert float(row["baseline_us"]) == float(ref["total_us"])
            assert float(row["saving_pct"]) == pytest.approx(
                100 * (1 - float(row["total_us"]) / float(ref["total_us"]))
            )
            if row["service"] == "multicast_only":
                assert int(row["switch_reduce"]) == 0
        calls = [
            sum(int(r[k]) for k in ("ring", "switch_multicast", "switch_reduce"))
            for r in subset
        ]
        assert len(set(calls)) == 1 and calls[0] > 0


def test_control_table_checks_all_workloads():
    text = render(RESULTS / "switch_budget/controls.csv")
    actual = [
        line.rstrip("\\").split(" & ")[2:]
        for line in text.splitlines()
        if " & " in line and not line.startswith("Service")
    ]
    assert [[float(value) for value in row] for row in actual] == [
        [0.36, 0.20, 0.08, 0.62],
        [5.18, 2.18, 0.10, 0.30],
        [4.26, 2.35, 0.57, 1.29],
        [9.42, 4.14, 0.52, 0.77],
        [10.04, 4.43, 0.60, 1.29],
    ]


def test_matched_bootstrap_changes_the_protocol_mix():
    base = next(
        r
        for r in records("critical_path/comparisons.csv")
        if r["app"] == "bootstrap"
        and r["protocols"] == "expanded"
        and r["P"] == "8"
        and r["variant"] == "base"
    )
    sweep = {(r["service"], r["startup_us"]): r for r in evaluate("bootstrap", base)}
    assert sweep["replacement", 25]["saving_pct"] == pytest.approx(0.36, abs=0.005)
    assert sweep["nvls", 3]["saving_pct"] == pytest.approx(5.18, abs=0.005)
    assert sweep["replacement", 3]["saving_pct"] == pytest.approx(10.04, abs=0.005)
    assert sweep["nvls", 25]["ring"] == 54
    assert sweep["replacement", 3]["ring"] == 0


def test_logical_and_injected_byte_shares():
    bert = [r for r in records("gemm_placement/phases.csv") if r["app"] == "bert"]
    for field, target in [
        ("payload_MiB", 86.3),
        ("sent_MiB", 58.7),
        ("cp_startup_us", 70.5),
    ]:
        total = sum(float(r[field]) for r in bert)
        softmax = sum(float(r[field]) for r in bert if r["phase"] == "Softmax")
        assert 100 * softmax / total == pytest.approx(target, abs=0.05)
