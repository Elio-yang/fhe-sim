"""Checks for the published, replayed and matrix-only comparisons."""

import csv

import pytest

from experiments.common import RESULTS
from experiments.scaling_policies import BUS_RATES, GPUS, PRODUCTS
from simfhe.workloads.suite import SUITE


def read(name):
    with (RESULTS / "gemm_system" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def test_program_denominators_and_provenance():
    rows = read("program_scaling")
    index = {(r["app"], int(r["gpus"])): r for r in rows}
    measured = {app for (app, _), r in index.items() if r["measured_ms"]}
    assert measured == {"bootstrap", "bert", "llama_block", "resnet20"}
    assert len(index) == len(rows) == 19 * len(GPUS)
    for (name, p), r in index.items():
        one = float(index[name, 1]["reference_ms"])
        for policy in ("reference", "switch"):
            assert float(r[policy + "_speedup"]) == pytest.approx(
                one / float(r[policy + "_ms"])
            )
        if name in measured:
            times = SUITE[name].published_ms
            assert float(r["measured_ms"]) == times[p]
            assert float(r["measured_speedup"]) == pytest.approx(times[1] / times[p])
        else:
            assert not r["measured_speedup"]
        assert float(r["saving_pct"]) == pytest.approx(
            100 * (1 - float(r["switch_ms"]) / float(r["reference_ms"]))
        )


def test_placement_uses_same_work_and_network():
    rows = read("matrix_scaling")
    index = {
        (
            r["product"],
            int(r["tokens"]),
            int(r["gpus"]),
            float(r["bus_GBps"]),
            r["fabric"],
            r["policy"],
        ): r
        for r in rows
    }
    assert len(index) == len(rows) == len(PRODUCTS) * len(GPUS) * len(BUS_RATES) * 2 * 2
    for (kind, t, p, bw, fabric, policy), r in index.items():
        fixed = index[kind, t, p, bw, fabric, "fixed"]
        assert fixed["rows"] == "1"
        assert r["fp_ops"] == fixed["fp_ops"]
        assert r["layout"] == "coeff"
        assert float(r["total_ms"]) <= float(fixed["total_ms"])
        single = float(index[kind, t, 1, bw, "expanded", "fixed"]["total_ms"])
        assert float(r["speedup"]) == pytest.approx(single / float(r["total_ms"]))
        assert float(r["placement_saving_pct"]) == pytest.approx(
            100 * (1 - float(r["total_ms"]) / float(fixed["total_ms"]))
        )
        if kind == "ctct" and policy == "selected" and p > 1:
            assert fixed["restore_mode"] == "local"
            assert float(r["total_ms"]) == pytest.approx(
                min(float(fixed["total_ms"]), float(fixed["distributed_ms"]))
            )


@pytest.mark.parametrize("p,first_rate", [(2, 128), (4, 96), (8, 80)])
def test_restoration_crossover(p, first_rate):
    rows = [
        r
        for r in read("matrix_scaling")
        if r["product"] == "ctct"
        and r["fabric"] == "expanded"
        and r["policy"] == "fixed"
        and int(r["gpus"]) == p
    ]
    assert len(rows) == len(BUS_RATES)
    for r in rows:
        assert (float(r["distributed_ms"]) < float(r["total_ms"])) == (
            float(r["bus_GBps"]) >= first_rate
        )
