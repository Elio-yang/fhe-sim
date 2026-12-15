"""Storage checks for the resident and panelized BSGS producer."""

import pytest

from simfhe.workloads.gemm_system import Rates, producer
from simfhe.workloads.slot_gemm import slot_gemm
from simfhe.workloads.slot_memory import slot_memory


@pytest.mark.parametrize("n", (8192, 16384, 32768, 65536))
@pytest.mark.parametrize("p", (8, 16, 32, 64))
@pytest.mark.parametrize("fixed", (False, True))
def test_square_storage(n, p, fixed):
    d = 128 if fixed else n // p
    out = slot_memory(n, n // p, n, n=n, d=d)
    ct = 2 * 2 * n * 4
    assert out["left_bytes"] == n * (n // p) // d * ct
    assert out["right_bytes"] == n // p * ct
    assert out["partial_bytes"] == n * ct
    assert out["key_bytes"] == (out["baby"] + out["giant"] - 1) * 2 * 4 * n * 4
    assert out["floor_bytes"] == sum(
        out[k + "_bytes"] for k in ("left", "right", "key", "partial")
    )
    assert out["workspace_bytes"] == sum(
        out[k + "_bytes"] for k in ("baby", "subtotal", "switch_scratch")
    )
    assert out["peak_bytes"] == out["floor_bytes"] + out["workspace_bytes"]
    assert out["peak_bytes"] <= out["full_peak_bytes"]


@pytest.mark.parametrize("paired", (True, False))
@pytest.mark.parametrize("encrypted", (True, False))
def test_matches_producer(paired, encrypted):
    # The positions of the row and inner cuts have already been applied.
    out = slot_memory(2048, 4096, 128, d=256, paired=paired, encrypted=encrypted)
    _, cost = producer(
        "paired" if paired else "slots", 2048, 4096, 128, encrypted, Rates(), d=256
    )
    assert out["operand_bytes"] == cost["operands"]
    assert out["partial_bytes"] == cost["partial"]


def test_column_panel_live_sets():
    m, k, t = 8192, 1024, 640
    local = slot_gemm(
        m,
        k,
        t // 2,
        n=8192,
        p=1,
        encrypted_left=True,
        token_sharded=False,
        tile=128,
        row_blocks=1,
    )
    ct = 131072
    panel = slot_memory(m, k, t, panel=4)
    full = slot_memory(m, k, t, panel=100)
    assert panel["column_tiles"] == 10 and panel["panels"] == 3
    assert panel["panel_tiles"] == 4 and full["panel_tiles"] == 10
    assert panel["full_peak_bytes"] == full["peak_bytes"]
    assert full["baby_bytes"] == local["baby_rotations"] * ct
    assert full["subtotal_bytes"] == local["relinearizations"] * 3 * ct // 2
    for key in ("baby_bytes", "subtotal_bytes"):
        assert 10 * panel[key] == 4 * full[key]
    assert panel["floor_bytes"] == full["floor_bytes"]
    assert panel["switch_scratch_bytes"] == full["switch_scratch_bytes"]


def test_keys_and_temporary_reuse():
    one = slot_memory(8192, 1024, 8192)
    many = slot_memory(8192, 1024, 8192, parallel_ks=4)
    # One switch holds five Q polynomials and six extended polynomials.
    assert one["switch_scratch_bytes"] == (5 * 2 + 6 * 4) * 8192 * 4
    assert many["peak_bytes"] - one["peak_bytes"] == 3 * one["switch_scratch_bytes"]
    short = slot_memory(8192, 1024, 128)
    assert short["key_bytes"] == one["key_bytes"]
    assert short["left_bytes"] == one["left_bytes"]
    assert 64 * short["right_bytes"] == one["right_bytes"]


def test_multidigit_storage():
    out = slot_memory(8192, 1024, 128, limbs=28)
    assert out["partial_bytes"] == 14 * 16 * 2**20
    assert out["key_bytes"] > slot_memory(8192, 1024, 128)["key_bytes"]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n=0),
        dict(limbs=0),
        dict(d=0),
        dict(d=127),
        dict(panel=0),
        dict(parallel_ks=0),
        dict(d=8192),
    ],
)
def test_invalid_shape(kwargs):
    with pytest.raises(ValueError):
        slot_memory(8192, 1024, 128, **kwargs)


def test_incomplete_token_tile():
    with pytest.raises(ValueError, match="whole"):
        slot_memory(8192, 1024, 127)
