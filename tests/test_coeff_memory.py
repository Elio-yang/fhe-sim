"""Coefficient GEMM storage assumptions and consistency with the timing model."""

import pytest

from simfhe.workloads.coeff_memory import coeff_memory
from simfhe.workloads.gemm_system import Rates, producer
from simfhe.workloads.transpose_plan import transpose_plan

MIB = 2**20
GIB = 2**30


@pytest.mark.parametrize("encrypted", [False, True])
def test_gemm_producer_allocation(encrypted):
    m = coeff_memory(encrypted=encrypted)
    _, counts = producer("coeff", 8192, 1024, 8192, encrypted, Rates())
    assert m["operands"] == counts["operands"]
    assert m["partial"] == counts["partial"]
    # A result remains resident even when FP64 scratch is tiled.
    assert m["partial"] == (2 if encrypted else 1) * GIB
    assert m["panel_outputs"] == (128 if encrypted else 64) * MIB
    assert m["packed_inputs"] == (1536 if encrypted else 768) * MIB
    assert m["peak_stage"] == "producer"
    assert m["peak_bytes"] == (4224 * MIB + 256 * 1024 if encrypted else 2 * GIB)


@pytest.mark.parametrize("p", [1, 2, 8, 16, 32, 64])
def test_cmt_key_assignment_and_received_planes(p):
    n = 8192
    m = coeff_memory(n, p)
    # Each automorphism index except zero requires one key on the rank
    # owning its bit-reversed physical slot, shared by both transposes.
    bins = [set() for _ in range(p)]
    for j in range(1, n):
        index = int(f"{j:013b}"[::-1], 2)
        bins[index // (n // p)].add(2 * j + 1)
    assert sum(map(len, bins)) == n - 1
    assert m["rotation_keys"] == max(map(len, bins))
    assert m["relin_keys"] == 1
    assert (m["digits"], m["special_limbs"]) == (1, 2)
    assert m["key_bytes"] == 2 * 1 * (2 + 2) * 4 * n
    assert m["keys"] == (max(map(len, bins)) + 1) * m["key_bytes"]
    plan = transpose_plan(n, p, 2)
    assert m["peer_receive"] == (plan["second_bytes"] if p > 1 else 0)
    assert m["receive"] == m["peer_receive"]
    assert m["transpose_banks"] == 2 * plan["second_bytes"]


def test_local_and_plain_controls():
    a, b = coeff_memory(), coeff_memory(distributed=False)
    assert b["rotation_keys"] == 8191
    assert b["keys"] == 2 * GIB
    assert b["transpose_banks"] == 8 * a["transpose_banks"]
    assert b["peer_receive"] == 0
    assert b["receive"] == a["receive"] // 2
    assert b["peak_stage"] == "restoration"
    assert b["peak_bytes"] == 8672 * MIB
    assert coeff_memory(encrypted=False) == coeff_memory(
        encrypted=False, distributed=False
    )
    c = coeff_memory(encrypted=False)
    assert not (c["keys"] or c["rotation_keys"] or c["switch_workspace"])
    assert c["restore_scratch"] == c["receive"] == 128 * MIB


@pytest.mark.parametrize("n", [8192, 16384, 32768, 65536])
@pytest.mark.parametrize("p", [8, 16, 32, 64])
def test_panel_workspace_sweep(n, p):
    panel = coeff_memory(n, p)
    full = coeff_memory(n, p, panel_rows=None)
    assert panel["resident_bytes"] == full["resident_bytes"]
    assert panel["panel_outputs"] * n == 128 * full["panel_outputs"]
    assert full["panel_outputs"] == 4 * full["partial"]
    assert panel["peak_bytes"] <= full["peak_bytes"]
    assert panel["peak_bytes"] == panel["resident_bytes"] + max(
        panel["restore_scratch"], panel["fp64_scratch"]
    )
    assert panel["peak_GiB"] == panel["peak_bytes"] / GIB
    assert panel["switch_workspace"] == 128 * 2 * 3 * 4 * n * 4


def test_memory_limits_and_small_rings():
    # Neither operand nor native partial is discarded during restoration.
    m = coeff_memory(n=64, p=8)
    assert m["panel_rows"] == 64
    assert m["switch_workspace"] == 2 * (64 // 8) * 2 * 3 * 4 * 64 * 4
    assert m["peak_bytes"] >= m["operands"] + m["partial"] + m["keys"]
    for kw in (
        {"n": 12},
        {"p": 3},
        {"p": 16384},
        {"panel_rows": 0},
        {"switch_batch": 0},
        {"limbs": 0},
    ):
        with pytest.raises(ValueError):
            coeff_memory(**kw)
