"""Per-device HBM allocation for a local slot-packed BSGS product.

m, k, t are already local extents. The right operand is a ciphertext. Pairing
places two real token columns in the real and imaginary parts of a slot and
requires real left diagonals, even when they are encrypted. Inputs are
prepacked and the output is the complete two-component partial before rescale.
All numbers are resident bytes, not the repeated HBM transfers in slot_cost.

The floor assumes all operands, distinct evaluation keys and a separate
complete partial output coexist. It is not a lower bound for operand or output
streaming. The peak is a constructive allocation for the schedule below.
Instead of claiming the panelized schedule has the latency of a single launch,
we also report the space needed if the producer has global stage barriers.
Neither projection includes collective scratch, output redistribution,
allocator overhead, key generation, scale conversion or library workspaces.
"""

from simfhe.workloads.slot_cost import slot_cost
from simfhe.workloads.slot_gemm import slot_gemm


def slot_memory(
    m,
    k,
    t,
    n=8192,
    limbs=2,
    d=128,
    paired=True,
    encrypted=True,
    panel=4,
    parallel_ks=1,
):
    """Count one GPU's resident allocation, with 32-bit RNS words.

    A panel consists of up to 'panel' complete groups of token columns.
    Process one panel at a time. Produce its baby rotations once per inner
    tile, sharing the hoisted decomposition, and keep all nonidentity babies
    across row tiles. Identity aliases the right operand. Fuse the dot products
    over inner tiles and baby offsets, writing one subtotal per giant offset
    and output. Relinearize three-component subtotals in place, then rotate
    the nonidentity giants in place and sum into the reserved partial output.

    Scratch permits 'parallel_ks' independent local switches in flight. Each
    switch uses in-place transforms and dedicated temporary arrays for one
    source pair, an inverse transform, a result pair, original and permuted
    lifted digits, an extended key product pair and a ModDown work pair.
    These are deliberately separate allocations. A hoisted group retains
    its lifted digits until all of that group's baby rotations finish.
    On-chip accumulators are not additional HBM. No claim of timing or
    occupancy follows from the selected number of concurrent switches.
    """
    if any(
        type(x) is not int or x <= 0 for x in (m, k, t, n, limbs, d, panel, parallel_ks)
    ):
        raise ValueError(
            "dimensions, level and workspace sizes must be positive integers"
        )
    packing = 2 if paired else 1
    if n % (2 * d) or m % d or k % d or t % (packing * (n // (2 * d))):
        raise ValueError("require whole row, inner, and token tiles")
    plan = slot_gemm(
        m,
        k,
        t // packing,
        n=n,
        p=1,
        limbs=limbs,
        encrypted_left=encrypted,
        token_sharded=False,
        tile=d,
        row_blocks=1,
    )
    cost = slot_cost(plan, n=n, limbs=limbs)
    poly = n * limbs * 4
    left = (2 * plan["left_ct"] + plan["left_pt"]) * poly
    right = 2 * plan["right_ct"] * poly
    keys = cost["distinct_key_bytes"]
    partial = plan["buffer_bytes"]
    floor = left + right + keys + partial
    cols = plan["column_tiles"]
    width = min(panel, cols)
    # Reserve a single set of panel buffers; the next panel reuses them.
    babies = plan["inner_tiles"] * (plan["baby"] - 1) * 2 * poly
    subtotals = plan["row_tiles"] * plan["giant"] * (3 if encrypted else 2) * poly
    extended = (limbs + cost["special_limbs"]) * n * 4
    switch_scratch = (
        parallel_ks * (5 * poly + (2 * cost["digits"] + 4) * extended)
        if cost["key_switches"]
        else 0
    )
    workspace = width * (babies + subtotals) + switch_scratch
    return dict(
        baby=plan["baby"],
        giant=plan["giant"],
        column_tiles=cols,
        panel_tiles=width,
        panels=(cols + width - 1) // width,
        left_bytes=left,
        right_bytes=right,
        operand_bytes=left + right,
        key_bytes=keys,
        partial_bytes=partial,
        baby_bytes=width * babies,
        subtotal_bytes=width * subtotals,
        switch_scratch_bytes=switch_scratch,
        workspace_bytes=workspace,
        floor_bytes=floor,
        peak_bytes=floor + workspace,
        full_peak_bytes=floor + cols * (babies + subtotals) + switch_scratch,
    )
