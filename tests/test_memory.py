"""Branch simai-scale: the GPU memory model (simfhe/obs/memory.py)."""

import pytest

from experiments.common import baseline, calibrated
from simfhe import run
from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.scheduler import schedule
from simfhe.obs import memory
from simfhe.workloads import bootstrap_cerium, inventory, traces

GiB = 1 << 30


def _run(P, build):
    cp, net, gpu, sched = run.build(calibrated(baseline(**{"system.gpus": P})))
    tr = Trace(cp)
    build(tr)
    return schedule(tr, net, gpu, sched)


def test_bootstrap_keys_match_ceriums_compiled_inputs():
    # Cerium's compiled bootstrap_32K at P = 8 (E4 output, partition_j/inputs<j>)
    # loads 1.75-1.79 GiB of evaluation keys and 0.21-0.27 GiB of plaintexts per GPU.
    res = _run(8, bootstrap_cerium.bootstrap)
    rows = memory.memory_rows(res)
    for r in rows:
        assert 1.70 <= r["keys_GiB"] <= 1.85
        assert 0.20 <= r["plaintexts_GiB"] <= 0.30
        assert r["fits_without_weights"]


def test_keys_shard_with_the_group_and_are_shared_by_repeats():
    one = _run(1, bootstrap_cerium.bootstrap)
    eight = _run(8, bootstrap_cerium.bootstrap)
    k1 = memory.memory_rows(one)[0]["keys_GiB"]
    k8 = memory.memory_rows(eight)[0]["keys_GiB"]
    assert 2.0 < k1 / k8 < 8.0  # limb-split shards, plus the K special limbs everywhere

    def twice(tr):
        bootstrap_cerium.bootstrap(tr)
        bootstrap_cerium.bootstrap(tr)

    two = _run(8, twice)
    assert memory.distinct_keys(two.trace) == memory.distinct_keys(eight.trace)
    assert memory.memory_rows(two)[0]["keys_GiB"] == pytest.approx(k8)


def test_weights_scale_with_repeated_blocks():
    tr = Trace(CeriumParams(P=1))
    inventory.build(tr, inventory.load("llama3_8b_block"), steps=["attention_o"])
    one = memory.static_limbs(tr)[0]["weights"]
    tr2 = Trace(CeriumParams(P=1))
    with tr2.repeat(4):
        inventory.build(tr2, inventory.load("llama3_8b_block"), steps=["attention_o"])
    assert memory.static_limbs(tr2)[0]["weights"] == pytest.approx(4 * one)


def test_live_peak_is_positive_and_bounded():
    res = _run(8, bootstrap_cerium.bootstrap)
    peak = memory.live_peak_bytes(res)
    assert all(0 < v < 4 * GiB for v in peak.values())


def test_cerium_inputs_parser(tmp_path):
    d = tmp_path / "fn" / "partition_0"
    d.mkdir(parents=True)
    (d / "inputs0").write_text(
        "Input Stream:\n"
        "k1 | K:1:20:3:12288:c0:[7] | [19,61,62,63]\n"
        "k2 | K:1:20:3:12288:c1:[7] | [19,61,62,63]\n"
        "p3 | foo:p:32768 | [0,8,16]\n"
        "s4 | bar:s | [0,8]\n"
    )
    (d / "inputs_remapable0").write_text("Remapable Stream:\np5 | w:p:256 | [0,1]\n")
    got = traces.cerium_inputs(tmp_path / "fn")[0]
    assert got["keys"] == 8 and got["plaintexts"] == 3 and got["scalars"] == 2
    assert got["remapable"] == 2 and got["distinct_keys"] == 2
