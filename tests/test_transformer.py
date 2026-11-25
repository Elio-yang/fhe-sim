"""Milestone C: transformer blocks built from Cerium operation inventories."""

import pytest

from experiments.common import baseline, calibrated
from simfhe import run
from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.scheduler import schedule
from simfhe.workloads import inventory


@pytest.mark.parametrize("P", [1, 2, 4, 8])
def test_llama_block_bootstraps(P):
    # 184 bootstraps per Llama-3-8B block (14 + 128 + 14 + 28), exact.
    tr = Trace(CeriumParams(P=P))
    stats = inventory.build(tr, inventory.load("llama3_8b_block"))
    assert stats["bootstraps"] == 184
    assert inventory.load("llama3_8b_block")["totals"]["bootstraps"] == 184


def test_two_blocks_take_twice_one_block():
    # Blocks are structurally identical and separated by all-GPU receives, so the
    # full model can be simulated as one block times the block count. A GPU that
    # finishes block 1 early starts block 2 a few us early, so two blocks take
    # slightly less than twice one block (1.4e-6 relative at P = 4).
    cfg = calibrated(baseline(**{"system.gpus": 4}))
    cp, net, gpu, sched = run.build(cfg)
    inv = inventory.load("llama3_8b_block")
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
