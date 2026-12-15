"""Verify packet sizes, strip alignment and scope of the new matrix sweeps."""

import numpy as np
import pytest
from experiments.gemm_placement import MIB, N, P, blocking, exchange, plan, sweep


@pytest.mark.parametrize("ctct", [False, True])
def test_square_preconversion_exchange(ctct):
    one, paired, coeff = [
        plan(layout, ctct, N) for layout in ("slots", "paired", "coefficient")
    ]
    assert [r["buffer_bytes"] // MIB for r in (one, paired, coeff)] == [
        2048,
        1024,
        2048 if ctct else 1024,
    ]
    assert [r["operand_bytes"] // MIB for r in (one, paired, coeff)] == (
        [1280, 1152, 256] if ctct else [768, 640, 192]
    )
    assert one["rotations"] == 374784 and one["relinearizations"] == 262144 * ctct
    for r in (one, paired, coeff):
        for profile in ("simple", "expanded", "switch"):
            a, b = (exchange(r, c * MIB, profile) for c in (8, 64))
            assert a["calls"] == b["calls"] * 8
            assert (
                a["sent_bytes"] == b["sent_bytes"] == r["buffer_bytes"] * (P - 1) // P
            )
            assert a["total_us"] > b["total_us"]


def test_token_width_and_nonuniform_tail():
    a = plan("coefficient", False, 128)
    assert a["buffer_bytes"] == 520 * MIB and a["sent_bytes"] == 455 * MIB
    b = exchange(a, 64 * MIB)
    assert b["calls"] == 9 and b["largest_MiB"] <= 64
    assert b["total_us"] == pytest.approx(989.37, abs=0.1)
    assert plan("slots", False, 128)["sent_bytes"] == 28 * MIB
    with pytest.raises(ValueError):
        plan("coefficient", True, 128)
    with pytest.raises(ValueError):
        exchange(a, 1)


def test_equal_owner_strips_and_tile_sweep():
    for r in sweep():
        assert r["largest_MiB"] <= r["max_MiB"]
        assert r["buffer_bytes"] % (r["strips"] * r["ranks"] * 4) == 0
        assert r["total_us"] == pytest.approx(r["startup_us"] + r["transfer_us"])
    b = list(blocking())
    assert len(b) == 12 and len({r["rs_send_bytes"] for r in b}) == 1


def test_two_real_columns_per_slot():
    # Multiplication by real diagonals and real permutations acts on both
    # halves independently. Check the linear stage, not CKKS rounding.
    rng = np.random.default_rng(1221)
    w = rng.integers(-4, 4, (8, 8))
    x = rng.integers(-4, 4, (8, 16))
    z = x[:, ::2] + 1j * x[:, 1::2]
    actual = sum(
        w[np.arange(8), (np.arange(8) + i) % 8, None] * np.roll(z, -i, axis=0)
        for i in range(8)
    )
    np.testing.assert_array_equal(actual.real, (w @ x)[:, ::2])
    np.testing.assert_array_equal(actual.imag, (w @ x)[:, 1::2])


def test_grid_ownership_and_bandwidth():
    from experiments.matrix_grid import grid, run_grid, sweep as grids

    for r in (1, 2, 4, 8):
        tr = grid(8192, 8192, 128, r)
        for name, active in [("inputs", r > 1), ("outputs", r < 8)]:
            ranks = [g for e in tr.comm_events if e.scope == name for g in e.group]
            assert sorted(ranks) == (list(range(8)) if active else [])
        for layout in ("slots", "coefficient"):
            a = run_grid(8192, 8192, 128, r, layout=layout)
            assert (
                a["sent_MiB"]
                == (r + 8 // r - 2) * plan(layout, False, 128)["buffer_bytes"] / 8 / MIB
            )
    with pytest.raises(ValueError):
        grid(8192, 8192, 128, 1, bits=30)
    assert len(list(grids())) == 256


@pytest.mark.parametrize("enc", [False, True])
def test_pipeline_reuse_and_fixed_workspace(enc):
    from experiments.gemm_overlap import replay

    row = plan("coefficient", enc, N)
    a = replay(row, 64, 3000, 1, "expanded")
    b = replay(row, 32, 3000, 2, "expanded")
    assert a["workspace_MiB"] == b["workspace_MiB"] == 64
    assert a["total_us"] > b["total_us"] and a["service_us"] < b["service_us"]
    assert b["calls"] == 2 * a["calls"]
    assert b["total_us"] == pytest.approx(4730.1 if enc else 3073.2, abs=0.1)
