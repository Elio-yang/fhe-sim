"""Milestone C: applications built from Cerium operation inventories (Llama-3-8B
block, BERT-base layer, ResNet-20)."""

import pytest

from experiments.common import baseline, calibrated
from simfhe import run
from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.lowering import Trace
from simfhe.multigpu.gpu_model import GpuModel
from simfhe.netsim.scheduler import schedule
from simfhe.obs import metrics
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
                if (id(o), lv) in pairs:  # QKV: the Q and KV phases (E4) add up
                    got[lv] = got.get(lv, 0) + c - pairs[(id(o), lv)]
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
    # Blocks are structurally identical and joined by all-GPU receives, so the full
    # model can be simulated as one block times the block count. Block 2 can start
    # a little early (GPUs that finish block 1 early; output receives of block 1
    # overlapping block 2's first moves), so two blocks take slightly less than
    # twice one block: 1.4e-4 relative for Llama at P = 4 (0.5 ms per boundary, so
    # 32 x block overstates the prefill by under 0.05%).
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
    assert t2 <= 2 * t1 * (1 + 1e-12)  # equal up to rounding when nothing overlaps
    assert t2 == pytest.approx(2 * t1, rel=1e-3)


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


def _llama(P, **opts):
    cp, net, gpu, sched = run.build(calibrated(baseline(**{"system.gpus": P})))
    tr = Trace(cp)
    inventory.build(tr, inventory.load("llama3_8b_block"), **opts)
    return tr, schedule(tr, net, gpu, sched)


def test_host_weights_bytes():
    # 14,389,248 weight limbs per block (MAC chains: QKV 196608 x 13, O 131072 x 6,
    # VW 458752 x (12 + 6), FFN-O 458752 x 6, SV masks 4096 x 9) x 256 KiB / 119.
    want = 14_389_248 * 2**18 / 119
    for P in (1, 8):
        tr, _ = _llama(P)
        assert sum(e.nbytes * e.count for e in tr.host_events) == pytest.approx(want)


def test_host_prefetch_hidden_and_exposed_costs():
    # Prefetched copies never delay the block (Cerium: 99% of host-to-GPU traffic
    # hidden on 4 B200); copies that wait for their inputs do.
    _, off = _llama(4, host_weights="off")
    _, pre = _llama(4, host_weights="prefetch")
    _, exp = _llama(4, host_weights="exposed")
    assert pre.makespan == pytest.approx(off.makespan, rel=1e-9)
    assert metrics.summary(pre)["host"]["hidden_fraction"] >= 0.99
    assert exp.makespan > 1.05 * off.makespan
    assert metrics.summary(exp)["host"]["exposed_us"] > 0


def test_host_copy_time():
    g = GpuModel()
    # 64 GB/s x 0.85, shared by 2 GPUs behind one uplink when both stream.
    assert g.host_copy_us(54.4e9, 1) == pytest.approx(10 + 1e6)
    assert g.host_copy_us(54.4e9, 8) == pytest.approx(10 + 2e6)


def test_bert_has_no_host_copies():
    tr = Trace(CeriumParams(P=2))
    suite.build_app(tr, "bert")
    assert tr.host_events == []


def test_llama_gpu_to_gpu_hiding():
    # Cerium: 58% of GPU-to-GPU transfer time hidden for a Llama block on 4 B200.
    # Stream receives wait only for their own stream and overlap other chunks'
    # compute (pipeline_chunks); whole-stream barriers hide almost nothing.
    _, res = _llama(4)
    assert 0.5 <= metrics.summary(res)["comm_hidden_fraction"] <= 0.65
    _, res1 = _llama(4, pipeline_chunks=1)
    assert metrics.summary(res1)["comm_hidden_fraction"] < 0.15


@pytest.mark.parametrize("mapping", ["limb_only", "task_only"])
def test_mappings_keep_work_and_change_placement(mapping):
    # C2: every mapping keeps the operations (184 bootstraps); limb_only moves no
    # ciphertexts between partitions and runs everything on all GPUs; task_only
    # keeps every ciphertext whole (no collective spans more than 2 GPUs).
    tr = Trace(CeriumParams(P=4))
    stats = inventory.build(tr, inventory.load("llama3_8b_block"), mapping=mapping)
    assert stats["bootstraps"] == 184
    if mapping == "limb_only":
        # only the bootstrap's own EvalMod streams (2 x P/2 GPUs) move ciphertexts
        moves = [e for e in tr.comm_events if e.origin.value == "cross_partition"]
        assert moves and all("/EvalMod/" in e.scope for e in moves)
        assert max(len(e.group) for e in tr.comm_events) == 4
    else:
        assert {len(e.group) for e in tr.comm_events} == {2}
        # point-to-point sends are one-way: no padding on the wire
        _, net, _, _ = run.build(calibrated(baseline(**{"system.gpus": 4})))
        res = schedule(tr, net, GpuModel(), None)
        b = metrics.summary(res)["bytes"]
        assert b["wire"] == pytest.approx(b["real"]) and b["wire"] > 0


def test_mappings_agree_on_one_gpu():
    t = {m: _llama(1, mapping=m)[1].makespan for m in inventory.MAPPINGS}
    assert t["limb_only"] == pytest.approx(t["cerium"], rel=1e-9)
    assert t["task_only"] == pytest.approx(t["cerium"], rel=1e-9)


def test_pipeline_chunks_keep_key_switch_calls():
    # E4: chunking a stream never splits an aggregated or hoisted call: the QKV K/V
    # streams at P = 8 issue one ReduceScatter per RotateAccumulateMany (2 per output
    # ciphertext, plus 1 per mask call), 24 in all, as in Cerium's compiled
    # attention_matmul_qkv_8gpu (23 calls, one of them two fused).
    cp = CeriumParams(P=8)
    tr = Trace(cp)
    inventory.build(tr, inventory.load("llama3_8b_block"), steps=["attention_qkv"])
    rs = [e for e in tr.comm_events if e.collective.value == "reducescatter"]
    assert sum(e.count for e in rs) == 24 and {e.P for e in rs} == {2}
    _ = inventory._chunk_calls(
        {"op": "rotate", "hoisting": "output_aggregated", "count": 60}, 8, 60, 8, 0
    )
    total = [
        inventory._chunk_calls(
            {"op": "rotate", "hoisting": "output_aggregated", "count": 60}, 8, 60, 8, k
        )
        for k in range(8)
    ]
    assert sum(r for r, _ in total) == 60 and sum(c for _, c in total) == 4
