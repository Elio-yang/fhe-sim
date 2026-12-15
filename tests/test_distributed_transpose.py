"""Arithmetic and placement checks for two concurrent packing transposes."""

import numpy as np
import pytest

from simfhe.workloads.matrix_algebra import (
    merge_partials,
    negacyclic_toeplitz,
    sharded_products,
)
from simfhe.workloads.transpose_plan import transpose_clear, transpose_plan


@pytest.mark.parametrize("p", [1, 2, 4, 8])
@pytest.mark.parametrize("n,q", [(8, 97), (16, 193), (32, 15)])
def test_integer_transpose(n, q, p):
    rng = np.random.default_rng(22)
    rows = rng.integers(-q, q, size=(n, n))
    np.testing.assert_array_equal(transpose_clear(rows, q, p), rows.T % q)


@pytest.mark.parametrize("p", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("n", [16, 8192])
def test_ownership_and_peer_volume(n, p):
    x = transpose_plan(n, p, 2)
    bits = n.bit_length() - 1
    logp = p.bit_length() - 1
    block = n // p

    def reverse(j):
        return int(f"{j:0{bits}b}"[::-1], 2)

    owners = x["input_owners"]
    assert sorted(owners) == list(range(p))
    for j in range(n):
        source = (pow(2 * j + 1, -1, 2 * n) - 1) // 2
        assert owners[reverse(source) // block] == reverse(j) // block
    assert x["rounds"] == len(x["partners"]) == 2 * logp
    sent = [0] * p
    for s, peers in enumerate(x["partners"]):
        first = s < logp
        bit = bits - 1 - s if first else bits - logp + s - logp
        columns = owners if first else tuple(range(p))
        per = (2 if first else 4) * n * 2 * 4
        for i in range(n):
            rank = columns[i // block]
            peer = columns[(i ^ (1 << bit)) // block]
            assert peers[rank] == peer and peers[peer] == rank and rank != peer
            sent[rank] += per
    assert sent == [x["sent_bytes"]] * p
    assert x["first_bytes"] == 2 * block * n * 2 * 4
    assert x["second_bytes"] == 4 * block * n * 2 * 4


@pytest.mark.parametrize("p", [1, 2, 4, 8])
def test_row_output_uses_c00_and_c01_columns(p):
    n, q = 16, 193
    rng = np.random.default_rng(3)
    s = np.array(negacyclic_toeplitz(rng.integers(-1, 2, n), q))
    a, b, ar, br = rng.integers(0, q, size=(4, n, n))
    left = (s @ a + b) % q
    right = (ar @ s.T + br) % q
    expected = left @ right % q
    parts = sharded_products((a, b), (ar, br), q, p)
    c00, c01, c10, c11 = np.array(merge_partials(parts, q))
    # For each sender concatenate a whole-column slice of the first two
    # planes and a whole-row slice of the last two per destination.
    owners = transpose_plan(n, p, 2)["input_owners"]
    messages = np.empty((2, n, n), dtype=int)
    local = []
    for rank in range(p):
        i = owners.index(rank)
        columns = slice(i * n // p, (i + 1) * n // p)
        rows = slice(rank * n // p, (rank + 1) * n // p)
        packed = [
            np.concatenate((part[:2, :, columns].transpose(0, 2, 1), part[2:, rows, :]))
            for part in np.asarray(parts)
        ]
        assert np.asarray(packed).shape == (p, 4, n // p, n)
        merged = sum(packed) % q
        np.testing.assert_array_equal(merged[:2], [c00.T[columns], c01.T[columns]])
        np.testing.assert_array_equal(merged[2:], [c10[rows], c11[rows]])
        # Each column of C00 or C01 is the first component of (column, 0).
        messages[:, columns, :] = merged[:2] @ s.T % q
        local.append(merged[2:])
    d0, d1 = [np.array(transpose_clear(m, q, p)) for m in messages]
    for rank, (linear, constant) in enumerate(local):
        rows = slice(rank * n // p, (rank + 1) * n // p)
        result = (d0[rows] @ s.T + d1[rows] + linear @ s.T + constant) % q
        np.testing.assert_array_equal(result, expected[rows])
    assert not np.array_equal((d0 @ s.T + d1 + c01 @ s.T + c11) % q, expected)


def test_invalid_transpose_arguments():
    for n, p in [(12, 4), (4, 8), (8, 3), (8, 0)]:
        with pytest.raises(ValueError):
            transpose_plan(n, p, 2)
    with pytest.raises(ValueError):
        transpose_clear([[1, 2], [3, 4]], 8)
