"""Workloads beyond Cerium's benchmarks (simfhe/workloads/extra.py, suite.EXTRA)."""

from collections import Counter

import pytest

from experiments.common import baseline, calibrated
from simfhe import run
from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.scheduler import schedule
from simfhe.workloads import extra, inventory, suite


def colls(tr):
    return Counter(e.collective.value for e in tr.comm_events for _ in range(e.count))


def test_extra_apps_are_registered_and_kept_out_of_the_default_suite():
    for name in suite.EXTRA:
        assert name in suite.SUITE
        assert suite.SUITE[name] not in suite.apps()
    kinds = {suite.SUITE[n].kind for n in suite.EXTRA}
    assert kinds == {"cerium", "extrapolation", "what-if", "non-FHE"}


def test_gemv_is_one_bsgs():
    # 64 baby x 64 giant steps: one hoisted AllGather for the 63 baby rotations and
    # one ReduceScatter for the 63 aggregated giant steps.
    tr = Trace(CeriumParams(P=8))
    out = extra.gemv(tr)
    assert colls(tr) == {"allgather": 1, "reducescatter": 1}
    assert out.level == 11


def test_enc_stats_collectives():
    # 64 squares (relinearize + rescale gathers), 2 x 15 rotations, the variance's
    # square (2 more): 2 * 64 + 30 + 2 = 160 AllGathers.
    tr = Trace(CeriumParams(P=4))
    extra.enc_stats(tr)
    assert colls(tr) == {"allgather": 160}


def test_simplepir_splits_rows_and_gathers_the_answer():
    cfg = calibrated(baseline(**{"system.gpus": 8}))
    cp, net, gpu, sched = run.build(cfg)
    tr = Trace(cp)
    info = extra.simplepir(tr, db_gib=1.0, batch=1)
    assert info["side"] == 32768 and info["answer_bytes"] == 32768 * 4
    (ag,) = tr.comm_events
    assert ag.collective.value == "allgather" and ag.buffer_bytes == 32768 * 4
    work = [e for e in tr.compute_events if e.kind == "pir_matvec"]
    assert len(work) == 8 and len(tr.host_events) == 8
    # memory-bound: each GPU reads its eighth of the 1 GiB database once
    assert all(e.dram_bytes >= (1 << 30) / 8 for e in work)
    res = schedule(tr, net, gpu, sched)
    assert res.makespan > 0


def test_llama_decode_inventory():
    inv = inventory.load("llama3_8b_decode")
    assert inv["what_if"] is True
    tr = Trace(CeriumParams(P=1))
    st = inventory.build(tr, inv)
    assert st["bootstraps"] == 23


def test_gpt2_is_twelve_bert_layers_plus_head():
    tr = Trace(CeriumParams(P=1))
    st = extra.gpt2_small(tr)
    one = Trace(CeriumParams(P=1))
    b = inventory.build(one, inventory.load("bert_base_layer"))
    # the LM head adds no bootstraps; ln_f adds the LayerNorm's own
    ln = Trace(CeriumParams(P=1))
    inv = inventory.load("bert_base_layer")
    lnst = inventory.build(
        ln, {**inv, "steps": [s for s in inv["steps"] if s["name"] == "layernorm_ffn"]}
    )
    assert st["bootstraps"] == 12 * b["bootstraps"] + lnst["bootstraps"]


@pytest.mark.parametrize("name", ["gemv", "enc_stats", "simplepir", "llama_decode"])
def test_extra_apps_schedule(name):
    cfg = calibrated(baseline(**{"system.gpus": 4}))
    cp, net, gpu, sched = run.build(cfg)
    tr = Trace(cp)
    suite.build_app(tr, name)
    assert schedule(tr, net, gpu, sched).makespan > 0
