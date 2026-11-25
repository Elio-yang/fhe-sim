"""Milestone C: applications built from Cerium operation inventories (Llama-3-8B
block, BERT-base layer, ResNet-20)."""

import pytest

from experiments.common import baseline, calibrated
from simfhe import run
from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.scheduler import schedule
from simfhe.workloads import bootstrap_cerium, inventory, suite


@pytest.mark.parametrize("P", [1, 2, 4, 8])
def test_llama_block_bootstraps(P):
    # 184 bootstraps per Llama-3-8B block (14 + 128 + 14 + 28), exact.
    tr = Trace(CeriumParams(P=P))
    stats = inventory.build(tr, inventory.load("llama3_8b_block"))
    assert stats["bootstraps"] == 184
    assert stats["bootstraps_b35_2"] == 96 and stats["bootstraps_b33_2"] == 28
    assert inventory.load("llama3_8b_block")["totals"]["bootstraps"] == 184


@pytest.mark.parametrize("P, per_layer", [(1, 83), (2, 99), (4, 83), (8, 83)])
def test_bert_bootstraps(P, per_layer):
    # 83 per layer and 997 for 12 layers + pooler (Cerium); the 2-GPU program runs a
    # 4th softmax call per layer (bert_cerium.py:L1236-1242), so 99 at P = 2.
    tr = Trace(CeriumParams(P=P))
    stats = inventory.build(tr, inventory.load("bert_base_layer"))
    assert stats["bootstraps"] == per_layer
    tr = Trace(CeriumParams(P=P))
    stats = suite.build_app(tr, "bert")
    assert stats["bootstraps"] == 12 * per_layer + 1


@pytest.mark.parametrize("P", [1, 8])
def test_resnet20_bootstraps(P):
    tr = Trace(CeriumParams(P=P))
    stats = inventory.build(tr, inventory.load("resnet20"))
    assert stats["bootstraps"] == 20
    assert stats["bootstraps_b33_relu"] == 19


def test_llama_mac_chains():
    # Matmul accumulator chains = c_ptmult - c_add per step and level (inventory
    # llama3_8b_block.json: QKV llama_cerium.py:L107-126 196608 - 195840; O 131072 -
    # 130560; FFN up/gate (VW) 458752 - 456960 at levels 12 and 6; FFN down 458752 -
    # 458240).
    inv = inventory.load("llama3_8b_block")
    steps = {s["name"]: s for s in inv["steps"]}
    want = {
        "attention_qkv": {13: 768},
        "attention_o": {6: 512},
        "ffn_vw": {12: 1792, 6: 1792},
        "ffn_o": {6: 512},
    }
    for name, levels in want.items():
        ops = steps[name]["ops"]
        pairs, _ = inventory.mac_pairs(ops, 8)
        got = {}
        for o in ops:
            for lv, c in inventory.level_groups(o, 8):
                if (id(o), lv) in pairs:
                    got[lv] = c - pairs[(id(o), lv)]
        assert got == levels, name


@pytest.mark.parametrize(
    "name, variant, rotations",
    [
        ("llama3_8b_block", "b35_2", 83),  # inventory per_call_ops.rotations
        ("llama3_8b_block", "b33_2", 86),
        ("bert_base_layer", "b35", 83),
        ("resnet20", "b33_relu", 76),  # 6 BSGS per call
    ],
)
def test_bootstrap_variant_structures(name, variant, rotations):
    st = inventory.bootstrap_variants(inventory.load(name))[variant]
    stages = st["cts"] + st["stc"] + (st["stc"][-1:] if st["twice_last"] else [])
    assert sum(zb + zg for _, _, zb, zg in stages) == rotations
    # Output level: ModRaise, 2 levels per CtS stage + 1, EvalMod 20, 1 per StC
    # stage + 1 (b35: 49 -> 16; b33: 52 -> 21).
    tr = Trace(CeriumParams(P=1))
    st_out = bootstrap_cerium.bootstrap(tr, group=(0,), structure=st)
    assert st_out.level == {49: 16, 52: 21}[st["modraise"]]


@pytest.mark.parametrize("name", ["llama3_8b_block", "bert_base_layer"])
def test_two_blocks_take_twice_one_block(name):
    # Blocks are structurally identical and separated by all-GPU receives, so the
    # full model can be simulated as one block times the block count. A GPU that
    # finishes block 1 early starts block 2 a few us early, so two blocks take
    # slightly less than twice one block (1.4e-6 relative for Llama at P = 4).
    cfg = calibrated(baseline(**{"system.gpus": 4}))
    cp, net, gpu, sched = run.build(cfg)
    inv = inventory.load(name)
    one = Trace(cp)
    inventory.build(one, inv)
    two = Trace(cp)
    inventory.build(two, inv)
    inventory.build(two, inv)
    t1 = schedule(one, net, gpu, sched).makespan
    t2 = schedule(two, net, gpu, sched).makespan
    assert t2 <= 2 * t1
    assert t2 == pytest.approx(2 * t1, rel=1e-5)


def test_mapping_groups():
    # Cerium streams: 8 streams of 1 GPU on 4 GPUs -> 2 per GPU; "min(P,7)" at P=8
    # leaves one GPU idle; stream size "max(1,P/4)" at P=8 gives 4 groups of 2.
    g = inventory.groups_for({"stream_size": 1, "num_streams": 8}, 4)
    assert [n for _, n in g] == [2, 2, 2, 2]
    g = inventory.groups_for({"stream_size": 1, "num_streams": "min(P,7)"}, 8)
    assert len(g) == 7
    g = inventory.groups_for(
        {"stream_size": "max(1,P/4)", "num_streams": "min(4,P)"}, 8
    )
    assert [grp for grp, _ in g] == [(0, 1), (2, 3), (4, 5), (6, 7)]
