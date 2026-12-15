"""Per-GPU storage budget for a square, K-sharded coefficient product.

This is a specified allocation policy, not a measured CUDA high-water mark.
It assumes native 32-bit planes and the single-rank switching template used
by slot_cost and gemm_system. Counts stop before rescaling. Native operands,
raw products and resident keys are retained throughout. The FP64 workspace
is released before restoration. No host spill, register or L2 residency
credit, allocator overhead, library workspace, or transport internals.

N is both the square matrix dimension and ring degree. Increasing P is only
a storage experiment. For instance, 32 or 64 canonical 28-bit contributions
generally need wider sums or modular correction during reduction. The two
FP64 digit planes are a storage assumption independent of numerical validity.
"""

from simfhe.multigpu.cerium_params import BROADCAST, digit_split, special_limbs

WORD = 4
FP64 = 8


def coeff_memory(
    n=8192,
    p=8,
    limbs=2,
    encrypted=True,
    distributed=True,
    *,
    panel_rows=128,
    switch_batch=128,
):
    """Return byte counts on the busiest GPU, plus key counts and peak GiB.

    encrypted=True means CT x CT with complementary input orientations.
    False means PT x CT. With distributed restoration, both transposes are
    batched after ReduceScatter. The control restores a whole partial product
    on each rank, then scatters the two resulting native planes.

    panel_rows controls FP64 output scratch only (None materializes all rows).
    All input digit buffers are resident during the producer. switch_batch
    limits the local per-vector scratch shared across key-switch operations.
    """
    if n < 2 or n & (n - 1) or not 1 <= p <= n or p & (p - 1):
        raise ValueError("need power-of-two degree and ranks, 1 <= p <= n")
    if limbs < 1 or switch_batch < 1 or (panel_rows is not None and panel_rows < 1):
        raise ValueError("positive limb, panel and batch sizes required")

    rows = n if panel_rows is None else min(n, panel_rows)
    planes = 4 if encrypted else 2
    plane = n * n * limbs * WORD
    operands = (4 if encrypted else 3) * (plane // p)
    partial = planes * plane

    # Match the independent-product pack stage. Per product and active prime,
    # each rank keeps two FP64 left digits and one right plane of N²/P values.
    # Each panel temporarily writes two FP64 results per raw output. Combine
    # directly into the final destination layout in the full native buffer.
    packed_inputs = planes * limbs * 3 * FP64 * n * (n // p)
    panel_outputs = planes * limbs * 2 * FP64 * rows * n
    fp64_scratch = packed_inputs + panel_outputs

    # After bit reversal, rank r owns j for which rev(j mod p)=r.
    # Only rank zero omits the j=0 identity. Each key serves both C-MTs.
    # The busiest rank holds all n/p keys when p>1. A local restoration
    # instead uses all n-1 nontrivial automorphisms on every GPU.
    groups = p if encrypted and distributed else 1
    vectors = n // groups
    rotation_keys = vectors - int(groups == 1) if encrypted else 0
    relin_keys = int(encrypted)
    digits = len(digit_split(BROADCAST, limbs, 1)) if encrypted else 0
    special = special_limbs(BROADCAST, limbs, 1) if encrypted else 0
    extended = (limbs + special) * n * WORD
    key_bytes = 2 * digits * extended
    keys = (rotation_keys + relin_keys) * key_bytes

    # Reserve a distinct receive buffer for the one ReduceScatter. For a
    # local restoration its send buffer is the two-plane relinearized result.
    recv_planes = 4 if encrypted and distributed else 2
    receive = recv_planes * (plane // p) if p > 1 else 0
    if encrypted:
        u = plane // groups
        # C10 and C11 remain in native storage. Two banks of four planes
        # hold the batched transpose values and one more receives peer data.
        # The two banks also suffice for assembly (4 in, 3 out) and relin
        # (3 in, 2 out). One staging pool covers both automorphisms and relin.
        # For each active switch reserve two copies of the extended digits
        # and two extended accumulator polynomials, each double buffered.
        transpose_banks = 8 * u
        peer_receive = 4 * u if distributed and p > 1 else 0
        switch_workspace = min(switch_batch, 2 * vectors) * 2 * (digits + 2) * extended
    else:
        transpose_banks = peer_receive = switch_workspace = 0
    # Conservative reservation: peer receive and switch workspace coexist,
    # even though their active phases differ. Transport may read directly
    # from the product or one of the transpose banks.
    restore_scratch = receive + transpose_banks + peer_receive + switch_workspace
    resident = operands + partial + keys
    peak = resident + max(fp64_scratch, restore_scratch)
    return dict(
        n=n,
        p=p,
        limbs=limbs,
        encrypted=encrypted,
        restore_mode=("distributed" if distributed else "local")
        if encrypted
        else "none",
        panel_rows=rows,
        switch_batch=switch_batch,
        operands=operands,
        partial=partial,
        digits=digits,
        special_limbs=special,
        rotation_keys=rotation_keys,
        relin_keys=relin_keys,
        key_bytes=key_bytes,
        keys=keys,
        resident_bytes=resident,
        packed_inputs=packed_inputs,
        panel_outputs=panel_outputs,
        fp64_scratch=fp64_scratch,
        receive=receive,
        transpose_banks=transpose_banks,
        peer_receive=peer_receive,
        switch_workspace=switch_workspace,
        restore_scratch=restore_scratch,
        peak_stage="producer" if fp64_scratch >= restore_scratch else "restoration",
        peak_bytes=peak,
        peak_GiB=peak / 2**30,
    )
