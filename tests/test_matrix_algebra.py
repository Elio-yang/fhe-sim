"""Check the pre-conversion products with noiseless integer identities."""

import numpy as np
import pytest

from simfhe.workloads.matrix_algebra import (
    merge_partials,
    negacyclic_toeplitz,
    sharded_products,
)


def test_toeplitz_matches_polynomial_product():
    secret = (1, 0, -1, 1, 1, -1, 0, 1)
    poly = np.arange(1, 9)
    q = 97
    raw = np.convolve(secret, poly)
    expected = (raw[:8] - np.append(raw[8:], 0)) % q
    s = np.asarray(negacyclic_toeplitz(secret, q))
    np.testing.assert_array_equal((s @ poly) % q, expected)
    np.testing.assert_array_equal((poly @ s.T) % q, expected)


@pytest.mark.parametrize("n,k", [(8, 8), (16, 8)])
@pytest.mark.parametrize("ranks", [1, 2, 4, 8])
@pytest.mark.parametrize("q", [97, 193, 2013265921])
def test_sharded_clear_and_encrypted_products(n, k, ranks, q):
    # Form noiseless test fixtures with one shared secret. Use Python integer
    # references so that the largest modulus also exercises wide dot products.
    rng = np.random.default_rng(31)
    s = np.asarray(negacyclic_toeplitz(rng.integers(-1, 2, n), q), dtype=object)
    u = rng.integers(-4, 5, (n, k)).astype(object)
    v = rng.integers(-4, 5, (k, n)).astype(object)
    a = rng.integers(0, q, (n, k)).astype(object)
    b = (u - s @ a) % q
    ar = rng.integers(0, q, (k, n)).astype(object)
    br = (v - ar @ s.T) % q
    expected = (u @ v) % q
    for left in [(u,), (a, b)]:
        partials = sharded_products(left, (ar, br), q, ranks)
        assert len(partials) == ranks
        assert np.asarray(partials).shape == (ranks, 2 * len(left), n, n)
        assert all(0 <= v < q for v in np.asarray(partials).flat)
        merged = np.asarray(merge_partials(partials, q), dtype=object)
        direct = [(x @ y) % q for x in left for y in (ar, br)]
        np.testing.assert_array_equal(merged, direct)
        if len(left) == 1:
            ua, ub = merged
            value = ua @ s.T + ub
        else:
            c00, c01, c10, c11 = merged
            value = s @ c00 @ s.T + s @ c01 + c10 @ s.T + c11
        np.testing.assert_array_equal(value % q, expected)


def test_bad_shards_do_not_silently_truncate():
    eye = np.eye(8, dtype=int)
    with pytest.raises(ValueError, match="divisible"):
        sharded_products((eye,), (eye, eye), 97, 3)
    with pytest.raises(ValueError, match="planes"):
        sharded_products((eye,), (eye, eye[:-1]), 97, 2)
    with pytest.raises(ValueError, match="shapes"):
        merge_partials([(eye, eye), (eye, eye[:-1])], 97)
