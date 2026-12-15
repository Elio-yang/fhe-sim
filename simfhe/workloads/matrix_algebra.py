"""Exact small-matrix oracle for coefficient-packed CKKS traffic experiments.

Use one RNS prime at a time. Python integers avoid overflow before reduction.
The inputs are already in the orientations of Bae et al. (arXiv:2503.16080,
§5.3, Algorithm 8, step 2). A clear left operand gives the row-packed
counterpart of their Algorithm 6. No ciphertext conversion, noise, rounding,
or cryptographic key operation is simulated here.
"""

from typing import Sequence, Tuple

Matrix = Sequence[Sequence[int]]
Planes = Tuple[Matrix, ...]


def negacyclic_toeplitz(secret: Sequence[int], q: int) -> Matrix:
    """Column action of multiplication by s modulo X**N + 1 and q."""
    n = len(secret)
    if not n or n & (n - 1) or q <= 1 or q % 2 == 0:
        raise ValueError("expected a power-of-two degree and an odd modulus > 1")
    return tuple(
        tuple((1 if i >= j else -1) * int(secret[i - j]) % q for j in range(n))
        for i in range(n)
    )


def _shape(matrix: Matrix):
    if (
        not len(matrix)
        or not len(matrix[0])
        or any(len(row) != len(matrix[0]) for row in matrix)
    ):
        raise ValueError("expected a nonempty rectangular matrix")
    return len(matrix), len(matrix[0])


def _product(left: Matrix, right: Matrix, q: int) -> Matrix:
    columns = tuple(zip(*right))
    return tuple(
        tuple(sum(int(x) * int(y) for x, y in zip(row, col)) % q for col in columns)
        for row in left
    )


def sharded_products(
    left: Planes, right: Planes, q: int, ranks: int
) -> Tuple[Planes, ...]:
    """Split N×K by K×N over K. Return one set of output planes per rank.

    For (U,) and (A', B'), the order is UA', UB'. For (A, B) and (A', B'),
    the order is AA', AB', BA', BB'. All partials are canonical residues.
    """
    if len(left) not in (1, 2) or len(right) != 2:
        raise ValueError("expected one or two left planes and two right planes")
    n, k = _shape(left[0])
    if k > n or n & (n - 1) or ranks <= 0 or k % ranks or q <= 1 or q % 2 == 0:
        raise ValueError(
            "expected power-of-two N, K <= N divisible by ranks and odd q > 1"
        )
    if any(_shape(a) != (n, k) for a in left) or any(
        _shape(b) != (k, n) for b in right
    ):
        raise ValueError("expected N by K left planes and K by N right planes")
    width = k // ranks
    return tuple(
        tuple(
            _product([row[i : i + width] for row in a], b[i : i + width], q)
            for a in left
            for b in right
        )
        for i in range(0, k, width)
    )


def merge_partials(partials: Sequence[Planes], q: int) -> Planes:
    """Sum every raw output coordinate before any rescaling or conversion."""
    if not partials or len(partials[0]) not in (2, 4) or q <= 1 or q % 2 == 0:
        raise ValueError("expected two or four planes per rank and odd q > 1")
    shape = _shape(partials[0][0])
    if any(
        len(rank) != len(partials[0]) or any(_shape(p) != shape for p in rank)
        for rank in partials
    ):
        raise ValueError("all ranks must contribute the same plane shapes")
    return tuple(
        tuple(
            tuple(sum(map(int, values)) % q for values in zip(*rows))
            for rows in zip(*planes)
        )
        for planes in zip(*partials)
    )
