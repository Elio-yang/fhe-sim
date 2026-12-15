"""Check slot alignment independently of any cryptographic implementation."""

import numpy as np
import pytest

from simfhe.workloads.slot_gemm import slot_gemm


def _evaluate(a, x, p, plan, encrypted):
    # Exact integer slot check. A noisy CKKS product or its accuracy is not
    # simulated. Counts are accumulated from operations on actual packed tiles.
    m, t = a.shape[0], x.shape[1]
    d, g, h = (plan[k] for k in ("tile", "row_blocks", "columns"))
    b = plan["baby"]
    inner, rows = plan["inner_tiles"], plan["row_tiles"]
    cols = plan["column_tiles"] // p

    def rotate(v, shift):
        return np.roll(v, -shift * g * h)

    blocks = []
    for aa, xx in zip(np.split(a, p, axis=1), np.split(x, p, axis=0)):
        aa = np.pad(aa, ((0, rows * g * d - m), (0, inner * d - aa.shape[1])))
        xx = np.pad(xx, ((0, inner * d - xx.shape[0]), (0, 0)))
        weights = {}
        idx = np.arange(d)
        for r in range(rows):
            for u in range(inner):
                w = aa[r * g * d : (r + 1) * g * d, u * d : (u + 1) * d].reshape(
                    g, d, d
                )
                for shift in range(d):
                    diagonal = w[:, idx, (idx + shift) % d].T
                    packed = np.repeat(diagonal, h).ravel()
                    weights[r, u, shift] = rotate(packed, -(shift // b) * b)
        assert len(weights) == plan["left_ct"] + plan["left_pt"]
        products = rotations = relins = outputs = inputs = 0
        owner_outputs = []
        for token_group in np.split(xx, p, axis=1):
            xpad = np.pad(token_group, ((0, 0), (0, cols * h - t // p)))
            out = np.zeros((rows * g * d, cols * h), dtype=int)
            for c in range(cols):
                babies = {}
                for u in range(inner):
                    right = xpad[u * d : (u + 1) * d, c * h : (c + 1) * h]
                    packed = np.repeat(right[:, None, :], g, axis=1).ravel()
                    inputs += 1
                    for j in range(b):
                        babies[u, j] = rotate(packed, j)
                        rotations += int(j != 0)
                for r in range(rows):
                    tile = 0
                    for z in range(0, d, b):
                        subtotal = 0
                        for u in range(inner):
                            for j in range(b):
                                subtotal += weights[r, u, z + j] * babies[u, j]
                                products += 1
                        relins += int(encrypted)
                        tile += rotate(subtotal, z)
                        rotations += int(z != 0)
                    out[r * g * d : (r + 1) * g * d, c * h : (c + 1) * h] = (
                        tile.reshape(d, g, h).transpose(1, 0, 2).reshape(d * g, h)
                    )
                    outputs += 1
            owner_outputs.append(out[:m, : t // p])
        assert inputs == plan["right_ct"]
        assert outputs == plan["partial_ct"]
        assert rotations == plan["rotations"]
        assert products == plan["products"]
        assert relins == plan["relinearizations"]
        blocks.append(np.hstack(owner_outputs))
    return np.sum(blocks, axis=0)


@pytest.mark.parametrize("encrypted", [False, True])
@pytest.mark.parametrize(
    "m,k,t,p,g", [(8, 8, 8, 2, 1), (13, 20, 12, 2, 2), (8, 16, 4, 4, 4)]
)
def test_slot_identity(encrypted, m, k, t, p, g):
    rng = np.random.default_rng(887)
    a = rng.integers(-10, 11, size=(m, k))
    x = rng.integers(-10, 11, size=(k, t))
    plan = slot_gemm(
        m, k, t, n=32, p=p, tile=4, baby=2, row_blocks=g, encrypted_left=encrypted
    )
    np.testing.assert_array_equal(_evaluate(a, x, p, plan, encrypted), a @ x)
    assert plan["padded_ct"] == plan["partial_ct"]
    assert plan["partial_ct"] * 16 >= m * t


def test_square_and_partial_sizes():
    n = 2**16
    pt = slot_gemm(n, n, n)
    ct = slot_gemm(n, n, n, encrypted_left=True)
    assert (ct["tile"], ct["row_blocks"], ct["columns"]) == (8192, 1, 4)
    assert ct["left_ct"] == pt["left_pt"] == 65536
    assert ct["right_ct"] == 16384
    assert (ct["baby"], ct["giant"]) == (256, 32)
    assert ct["rotations"] == 16384 * 255 + 131072 * 31
    assert ct["relinearizations"] == 131072 * 32 and pt["relinearizations"] == 0
    assert pt["buffer_bytes"] == ct["buffer_bytes"] == 128 * 2**30
    assert ct["rs_send_bytes"] == 112 * 2**30
    assert ct["operand_bytes"] == 80 * 2**30
    assert pt["operand_bytes"] == 48 * 2**30


def test_padding_and_ownership():
    token = slot_gemm(4096, 4096, 8)
    free = slot_gemm(4096, 4096, 8, token_sharded=False)
    assert token["columns"] == 1 and token["partial_ct"] == 8
    assert free["partial_ct"] == 1 and free["padded_ct"] == 8
    assert token["rs_send_bytes"] == free["rs_send_bytes"]
    assert slot_gemm(8, 8, 8, p=1)["rs_send_bytes"] == 0


@pytest.mark.parametrize(
    "params", [dict(p=3), dict(n=9), dict(row_blocks=3), dict(tile=5), dict(baby=0)]
)
def test_bad_layout(params):
    with pytest.raises(ValueError):
        slot_gemm(32, 32, 32, **params)
