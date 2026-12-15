"""Batched, distributed packing transposes for the row-output CC-MM plan.

Apply Bae et al., arXiv:2503.16080, Algorithm 8 to Y.T. The two inputs to
Algorithm 4 have zero second components. The analytical plan counts surviving
polynomials before local automorphisms and both components afterwards.
The exact reference below works on clear polynomial messages only. It tests
the index arithmetic of Algorithm 4, not key switching, noise, or precision.
"""


def _reverse(i, bits):
    out = 0
    for _ in range(bits):
        out = (out << 1) | (i & 1)
        i >>= 1
    return out


def _h(j, n):
    """Inverse of the odd exponent 2j+1, encoded as another index."""
    return (pow(2 * j + 1, -1, 2 * n) - 1) // 2


def transpose_plan(n, p, limbs, word=4):
    """Peer matchings and per-rank injection for two simultaneous C-MTs.

    The first ReduceScatter directs column block b of C00 and C01 to rank
    input_owners[b]. C10 and C11 go to their ordinary row block owners.
    Each entry of partners is a tuple mapping each rank to its unique peer.
    The input and final scatters themselves are outside these byte counts.
    """
    if not 1 <= p <= n or (p & (p - 1)) or (n & (n - 1)):
        raise ValueError("need powers of two, 1 <= p <= n")
    if limbs < 1 or word < 1:
        raise ValueError("positive limb count and word size required")
    bits = p.bit_length() - 1
    # At a bit-reversed physical index, the high bits are the reversal
    # of the low bits of the logical index. h_n(j) mod p = h_p(j mod p).
    # Since h_p is its own inverse, so is this block permutation.
    owners = tuple(_reverse(_h(_reverse(b, bits), p), bits) for b in range(p))
    # DIF visits high bits first. DIT visits them last, in reverse order.
    first = tuple(
        tuple(owners[owners[r] ^ (1 << k)] for r in range(p))
        for k in reversed(range(bits))
    )
    second = tuple(tuple(r ^ (1 << k) for r in range(p)) for k in range(bits))
    plane = n * n * limbs * word // p
    return dict(
        input_owners=owners,
        partners=first + second,
        rounds=2 * bits,
        first_bytes=2 * plane,
        second_bytes=4 * plane,
        sent_bytes=6 * bits * plane,
    )


def _monomial(poly, q, shift=0, power=1):
    """X^shift f(X^power) for odd power in Z_q[X]/(X^N+1)."""
    n = len(poly)
    out = [0] * n
    for i, v in enumerate(poly):
        wrap, j = divmod(power * i + shift, n)
        out[j] = (-int(v) if wrap & 1 else int(v)) % q
    return out


def _butterflies(v, q, inverse, owners, partners):
    """Compute ring butterflies in physical index order and audit routing."""
    n = len(v)
    block = n // len(owners)
    bits = range(n.bit_length() - 1)
    for k in bits if inverse else reversed(bits):
        half = 1 << k
        peers = next(partners) if half >= block else None
        for start in range(0, n, 2 * half):
            for j in range(half):
                a, b = start + j, start + j + half
                ra, rb = owners[a // block], owners[b // block]
                assert (
                    (ra == rb)
                    if peers is None
                    else (peers[ra] == rb and peers[rb] == ra)
                )
                exp = n * j // half
                x, y = v[a], v[b]
                if inverse:
                    y = _monomial(y, q, -exp)
                v[a] = [(u + w) % q for u, w in zip(x, y)]
                diff = [(u - w) % q for u, w in zip(x, y)]
                v[b] = diff if inverse else _monomial(diff, q, exp)


def transpose_clear(rows, q, p=1):
    """Apply the distributed DIF/DIT schedule to an N-by-N clear array.

    Each input row is a coefficient vector of a polynomial. Output row j
    is the vector of coefficients formerly at position j in all inputs.
    Index i always denotes a physical slot, regardless of its owning rank.
    """
    n = len(rows)
    plan = transpose_plan(n, p, 1)
    if any(len(row) != n for row in rows) or q <= 1 or q % 2 == 0:
        raise ValueError("expected a square matrix and an odd modulus > 1")
    bits = n.bit_length() - 1
    block = n // p
    owners = plan["input_owners"]
    partners = iter(plan["partners"])
    v = [_monomial(row, q, i) for i, row in enumerate(rows)]
    _butterflies(v, q, False, owners, partners)
    inv = pow(n, -1, q)
    middle = [None] * n
    for j in range(n):
        src = _reverse(_h(j, n), bits)
        dst = _reverse(j, bits)
        assert owners[src // block] == dst // block
        scaled = [inv * x % q for x in v[src]]
        middle[dst] = _monomial(scaled, q, power=2 * j + 1)
    # Negative twiddles give output j directly in place of (-j mod N).
    _butterflies(middle, q, True, tuple(range(p)), partners)
    assert next(partners, None) is None
    return [_monomial(poly, q, -j) for j, poly in enumerate(middle)]
