"""Per-rank communication and local operation counts for slot-packed CKKS GEMM.

A[m,k] @ X[k,t], X encrypted, A plaintext or encrypted under the same key.
Each of p ranks owns k/p matching columns of A and rows of X, including every
RNS prime, and computes its own partial [m,t] result. Operands are provisioned
in the layout below. Format conversion, key storage, scale management, and
numerical accuracy are outside this count model. No complex packing of pairs
of real values. The exchange is after local relinearization, before rescaling.

The diagonal BSGS identity follows Halevi and Shoup (ePrint 2018/244). For
encrypted diagonals see also the column/diagonal product in MOAI (2025/991).
For each D x D weight tile, lay out N/2 slots as [D,G,H] with H contiguous.
The G output row blocks share X, and the H token columns share A. Pre-shifted
diagonals of A repeat over H, X repeats over G, and rotations by multiples
of G*H wrap the D rows exactly. The left tiles are reused across ALL token
groups and the rotated X tiles across ALL output row groups.
"""

from typing import Optional


def _ceil_div(a, b):
    return (a + b - 1) // b


def _power_of_two(n):
    return n > 0 and n & (n - 1) == 0


def slot_gemm(
    m: int,
    k: int,
    t: int,
    *,
    n: int = 65536,
    p: int = 8,
    limbs: int = 2,
    word_bytes: int = 4,
    encrypted_left: bool = False,
    token_sharded: bool = True,
    tile: Optional[int] = None,
    row_blocks: Optional[int] = None,
    baby: Optional[int] = None,
) -> dict:
    """Return counts on one GPU, excluding temporary values and keys.

    The default packs equal contiguous token ranges for ReduceScatter.
    With token_sharded=False an owner may get arbitrary whole ciphertexts
    and the final rank chunks are padded to equal size. Edge tiles execute
    densely, including their zero slots. A plaintext polynomial is counted
    at full RNS width. No local key switch generates inter-GPU traffic here.
    """
    if min(m, k, t, p, limbs, word_bytes) < 1 or n < 2 or not _power_of_two(n):
        raise ValueError("positive dimensions and a power-of-two ring degree required")
    if k % p:
        raise ValueError("equal inner-dimension shards require p to divide k")
    if token_sharded and t % p:
        raise ValueError("equal token owners require p to divide t")
    slots = n // 2
    if tile is None:
        tile = 1 << (min(m, k // p, slots).bit_length() - 1)
    if not _power_of_two(tile) or tile > slots:
        raise ValueError("tile must be a power of two no larger than n/2")
    # Prefer packing independent columns to duplicating X across row blocks.
    # For an undersized matrix choose the smallest G that fills each token
    # owner's rows as far as possible without cutting a ciphertext in two.
    owners = p if token_sharded else 1
    if row_blocks is None:
        row_blocks = 1
        while slots // (tile * row_blocks) > t // owners:
            row_blocks *= 2
    if not _power_of_two(row_blocks) or tile * row_blocks > slots:
        raise ValueError("tile * row_blocks must divide the slot count")
    columns = slots // (tile * row_blocks)
    inner = _ceil_div(k // p, tile)
    rows = _ceil_div(m, tile * row_blocks)
    cols = owners * _ceil_div(t // owners, columns)
    right = inner * cols
    left = rows * inner * tile
    partial = rows * cols
    chunk = _ceil_div(partial, p)

    # Each right tile can produce its baby rotations once. Sum local K tiles
    # before relinearizing each giant subtotal, then rotate it into place.
    if baby is None:
        baby = min(
            (1 << j for j in range(tile.bit_length())),
            key=lambda b: right * (b - 1) + partial * (tile // b - 1),
        )
    if baby <= 0 or tile % baby:
        raise ValueError("baby count must be a positive divisor of tile")
    giant = tile // baby
    baby_rotations = right * (baby - 1)
    giant_rotations = partial * (giant - 1)
    poly_bytes = limbs * n * word_bytes
    return dict(
        tile=tile,
        row_blocks=row_blocks,
        columns=columns,
        row_tiles=rows,
        inner_tiles=inner,
        column_tiles=cols,
        baby=baby,
        giant=giant,
        left_ct=left if encrypted_left else 0,
        left_pt=0 if encrypted_left else left,
        right_ct=right,
        operand_bytes=(2 * right + (2 if encrypted_left else 1) * left) * poly_bytes,
        partial_ct=partial,
        padded_ct=p * chunk,
        chunk_ct=chunk,
        buffer_bytes=p * chunk * 2 * poly_bytes,
        rs_send_bytes=(p - 1) * chunk * 2 * poly_bytes,
        baby_rotations=baby_rotations,
        giant_rotations=giant_rotations,
        rotations=baby_rotations + giant_rotations,
        products=partial * inner * tile,
        relinearizations=partial * giant if encrypted_left else 0,
    )
