"""EvalMod: approximate modular reduction with a Chebyshev polynomial and squarings.

The polynomial is evaluated with the baby-step giant-step method in the Chebyshev
basis, using T_{m+n} = 2 * T_m * T_n - T_{|m-n|}.
"""

import logging
from math import ceil, log2

from simfhe import evaluator, params
from simfhe.perf_counter import PerfCounter

log = logging.getLogger(__name__)


def baby_step_basis(
    poly_ctxt: params.PolyContext,
    arch_params: params.ArchParam,
    degree: int,
):
    """Compute the baby-step basis T_1 .. T_{2^ell} level by level."""
    stats = PerfCounter()

    m = int(ceil(log2(degree + 1)))
    ell = m // 2

    max_baby_step_index = pow(2, ell)

    index_reached = 1
    current_level = 1

    # initial read performed at bootstrapping level
    key_cached = arch_params.cache_style >= params.CacheStyle.HUGE

    while index_reached < max_baby_step_index:
        reachable_index = min(pow(2, current_level), max_baby_step_index)

        # from 2^i +1 to 2^{i+1}
        # perform all multiplications
        for i in range(index_reached, reachable_index):
            # perform all multiplications for the new ciphertexts
            current_index = i + 1
            if current_index % 2 == 0:
                evaluator.double_multiply(
                    poly_ctxt, arch_params, sqr=True, key_cached=key_cached
                )
            else:
                evaluator.double_multiply(poly_ctxt, arch_params, key_cached=key_cached)

        # memory is empty

        red_ctxt = poly_ctxt.drop()

        # rescale all previous ciphertexts
        for _ in range(index_reached):
            # TODO: large cache check
            stats.arch.dram_limb_rd += 2 * poly_ctxt.size_in_bytes
            evaluator.multiply_plain(poly_ctxt, arch_params)
            evaluator.mod_reduce_rescale(poly_ctxt, arch_params)
            stats.arch.dram_limb_wr += 2 * red_ctxt.size_in_bytes

        # memory is empty

        # from 2^i +1 to 2^{i+1}
        # perform subtraction
        for i in range(index_reached, reachable_index):
            # The ciphertext being subtracted is always T_1, whose limbs are still
            # in memory from the rescaling loop above, so it is not read again.
            # TODO: large cache check
            stats.arch.dram_limb_rd += 2 * red_ctxt.size_in_bytes
            current_index = i + 1
            if current_index % 2:
                evaluator.add_plain(red_ctxt, arch_params)
            else:
                evaluator.add(red_ctxt, arch_params)

            # write out result
            # TODO: large cache check
            stats.arch.dram_limb_wr += 2 * red_ctxt.size_in_bytes

        index_reached = reachable_index
        current_level += 1
        poly_ctxt = red_ctxt

    log.debug("baby step result limbs: %d", poly_ctxt.limbs)

    return stats


def giant_step_basis(
    poly_ctxt: params.PolyContext,
    arch_params: params.ArchParam,
    degree: int,
):
    """Compute the giant-step basis T_{2^ell} .. T_{2^(m-1)} by repeated squaring."""
    stats = PerfCounter()

    m = int(ceil(log2(degree + 1)))
    ell = m // 2

    # initial read handled at bootstrapping level
    key_cached = arch_params.cache_style >= params.CacheStyle.HUGE

    # start from 2^ell
    # drop limb to account for constant multiplication
    giant_step_ctxt = poly_ctxt.drop()
    curr_index = pow(2, ell)
    while curr_index < pow(2, m - 1):
        # square and double
        evaluator.double_multiply(
            giant_step_ctxt, arch_params, sqr=True, key_cached=key_cached
        )
        giant_step_ctxt = giant_step_ctxt.drop()
        # no need to read in for add because we can just add before
        # the write in the double_square
        evaluator.add_plain(giant_step_ctxt, arch_params)
        curr_index *= 2

    return stats


def leaf_prods(
    poly_ctxt: params.PolyContext,
    arch_params: params.ArchParam,
    degree: int,
):
    """Leaf polynomials: linear combinations of the baby steps, one per leaf."""
    stats = PerfCounter()

    m = int(ceil(log2(degree + 1)))
    ell = m // 2

    log.debug("leaf multiplication input limbs: %d", poly_ctxt.limbs)
    num_giant_steps = m - ell  # [ell, m-1] inclusive
    num_leaves = pow(2, num_giant_steps)

    # poly_ctxt is the context of the starting baby steps
    # begin by multiplying the baby step polynomials by the Chebyshev constants
    num_baby_steps = pow(2, ell)
    log.debug("leaves: %d, baby steps: %d", num_leaves, num_baby_steps)
    for _ in range(num_leaves):
        for i in range(num_baby_steps):
            # reading in inner product input
            # TODO: try to reuse this across all limbs
            # TODO: large cache check
            stats.arch.dram_limb_rd += 2 * poly_ctxt.size_in_bytes
            evaluator.multiply_plain(poly_ctxt, arch_params)
            if i == 0:
                evaluator.add_plain(poly_ctxt, arch_params)
            else:
                evaluator.add(poly_ctxt, arch_params)
            # no need to write out result
            # we are computing the last limb first so that we
            # can immediately begin the rescale once that limb
            # is computed. We then finish the rescale operation on
            # all subsequent completed limbs.
        evaluator.mod_reduce_rescale(poly_ctxt, arch_params)
        red_ctxt = poly_ctxt.drop()
        # write out result
        # TODO: large cache check
        stats.arch.dram_limb_wr += 2 * red_ctxt.size_in_bytes
    poly_ctxt = poly_ctxt.drop()

    log.debug("leaf multiplication result limbs: %d", poly_ctxt.limbs)

    return stats


def tree_up(
    poly_ctxt: params.PolyContext,
    arch_params: params.ArchParam,
    degree: int,
):
    """Combine the leaves up the tree, multiplying by the giant steps."""
    stats = PerfCounter()

    m = int(ceil(log2(degree + 1)))
    ell = m // 2

    num_giant_steps = m - ell  # [ell, m-1] inclusive

    # initial key read handled at bootstrapping level
    key_cached = arch_params.cache_style >= params.CacheStyle.HUGE

    for i in range(num_giant_steps - 1, -1, -1):
        num_nodes = pow(2, i)
        for _ in range(num_nodes):
            # Apart from the alpha+1 inner product that generates the mod-reduction
            # limbs, everything works on the same limb index, so the multiplication
            # needs no writes until the end of this loop. Without alpha caching the
            # L-1 correction terms would have to go to DRAM in coefficient form.
            evaluator.multiply(
                poly_ctxt, arch_params, wr_out=False, key_cached=key_cached
            )
            red_ctxt = poly_ctxt.drop()

            # rescale addition operand
            # TODO: large cache check
            stats.arch.dram_limb_rd += 2 * poly_ctxt.size_in_bytes
            evaluator.multiply_plain(poly_ctxt, arch_params)
            evaluator.mod_reduce_rescale(poly_ctxt, arch_params)

            evaluator.add(red_ctxt, arch_params)

            # TODO: large cache check
            stats.arch.dram_limb_wr += 2 * red_ctxt.size_in_bytes

        poly_ctxt = poly_ctxt.drop()

    return stats


def r_square(
    poly_ctxt: params.PolyContext,
    arch_params: params.ArchParam,
    r: int,
):
    """The r double-angle squarings that finish EvalMod."""
    stats = PerfCounter()

    # initial read handled at the bootstrapping level
    key_cache = arch_params.cache_style >= params.CacheStyle.HUGE

    for _ in range(r):
        evaluator.double_multiply(
            poly_ctxt, arch_params, sqr=True, key_cached=key_cache
        )
        # do this add before the final write in double_square
        evaluator.add_plain(poly_ctxt, arch_params)
        poly_ctxt = poly_ctxt.drop()

    log.debug("eval_sine result limbs: %d", poly_ctxt.limbs)

    return stats


def eval_sine(
    poly_ctxt: params.PolyContext,
    scheme_params: params.SchemeParams,
):
    """Evaluate the degree-d Chebyshev approximation, then r squarings.

    The baby steps T_1 .. T_{2^ell} are computed depth-optimally; the giant steps
    T_{2^ell} .. T_{2^(m-1)} by repeated squaring. Memory is self-contained: nothing is
    on chip at the start or at the end.
    """
    stats = PerfCounter()
    arch = scheme_params.arch_param
    degree = scheme_params.poly_degree

    m = int(ceil(log2(degree + 1)))
    ell = m // 2
    num_giant_steps = m - ell  # giant steps T_{2^ell} .. T_{2^(m-1)}
    start_limbs = poly_ctxt.limbs
    log.debug("degree %d, m %d, ell %d, start limbs %d", degree, m, ell, start_limbs)

    baby_step_basis(poly_ctxt, arch, degree)
    poly_ctxt = poly_ctxt.drop(ell)  # one level per baby-step round

    giant_step_basis(poly_ctxt, arch, degree)
    leaf_prods(poly_ctxt, arch, degree)
    poly_ctxt = poly_ctxt.drop()  # multiplying the leaves by their coefficients

    tree_up(poly_ctxt, arch, degree)
    poly_ctxt = poly_ctxt.drop(num_giant_steps)  # one level per tree level

    r_square(poly_ctxt, arch, scheme_params.r)
    poly_ctxt = poly_ctxt.drop(scheme_params.r)

    assert start_limbs - scheme_params.eval_sine_limbs == poly_ctxt.limbs
    return stats
