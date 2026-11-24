"""Polynomial-level operations: add, multiply, NTT/iNTT and automorphism.

These functions count compute only. Reading inputs and writing results to DRAM is
the caller's job.
"""

from math import ceil

from simfhe import params
from simfhe.perf_counter import PerfCounter


def add(poly_ctxt: params.PolyContext, arch_param: params.ArchParam):
    stats = PerfCounter()
    stats.sw.add = poly_ctxt.N * poly_ctxt.limbs
    stats.arch.add_cyc_fm = stats.sw.add / (arch_param.funits * arch_param.sets)
    stats.arch.add_cyc_sm = arch_param.add_lat + stats.arch.add_cyc_fm
    return stats


def mult(poly_ctxt: params.PolyContext, arch_param: params.ArchParam):
    stats = PerfCounter()
    stats.sw.mult = poly_ctxt.N * poly_ctxt.limbs
    stats.arch.mult_cyc_fm = stats.sw.mult / (arch_param.funits * arch_param.sets)
    stats.arch.mult_cyc_sm = arch_param.mult_lat + stats.arch.mult_cyc_fm
    return stats


def ntt_common(poly_ctxt: params.PolyContext, arch_param: params.ArchParam):
    """Compute cost shared by the NTT and the inverse NTT."""
    stats = PerfCounter()

    logN = poly_ctxt.logN
    N = poly_ctxt.N
    num_limbs = poly_ctxt.limbs

    stats.sw.ntt = num_limbs
    stats.sw.mult = (N // 2) * logN * stats.sw.ntt
    stats.sw.add = 2 * stats.sw.mult

    stats.arch.add_cyc_fm = stats.sw.add / (arch_param.funits * arch_param.sets)
    stats.arch.add_cyc_sm = arch_param.add_lat + stats.arch.add_cyc_fm
    stats.arch.mult_cyc_fm = stats.sw.mult / (arch_param.funits * arch_param.sets)
    stats.arch.mult_cyc_sm = arch_param.mult_lat + stats.arch.mult_cyc_fm

    stats.arch.ntt_cyc_fm = (N * logN * num_limbs) / (
        2 * arch_param.funits * arch_param.sets
    )
    stats.arch.ntt_cyc_sm = (
        arch_param.ntt_lat
        + ((N * num_limbs) / (2 * arch_param.funits * arch_param.sets))
    ) * logN

    return stats


def compute_phi(poly_ctxt: params.PolyContext, arch_params: params.ArchParam):
    """Generate the phi (and phi inverse) values for the NTT on the fly.

    Assumes N multiplications produce all N values and that they fit on chip.
    """
    stats = PerfCounter()
    stats.sw.mult = poly_ctxt.N * poly_ctxt.limbs
    stats.arch.ntt_otf_cyc_fm = (poly_ctxt.N * poly_ctxt.limbs) / (
        arch_params.funits * arch_params.sets
    )
    stats.arch.ntt_otf_cyc_sm = arch_params.mult_lat + stats.arch.ntt_otf_cyc_fm
    return stats


def compute_tf(poly_ctxt: params.PolyContext, arch_params: params.ArchParam):
    """Generate the twiddle factors (and their inverses) for the NTT on the fly.

    Assumes N/2 multiplications produce all N/2 values and that they fit on chip.
    """
    stats = PerfCounter()
    stats.sw.mult = int(ceil(poly_ctxt.N / 2)) * poly_ctxt.limbs
    stats.arch.mult_cyc_fm = stats.sw.mult / (arch_params.funits * arch_params.sets)
    stats.arch.mult_cyc_sm = arch_params.mult_lat + stats.arch.mult_cyc_fm
    stats.arch.ntt_otf_cyc_fm = stats.arch.mult_cyc_fm
    stats.arch.ntt_otf_cyc_sm = stats.arch.mult_cyc_sm
    return stats


def ntt(poly_ctxt: params.PolyContext, arch_params: params.ArchParam):
    """Forward NTT, including generating its phi and twiddle factors."""
    compute_phi(poly_ctxt, arch_params)
    compute_tf(poly_ctxt, arch_params)
    ntt_common(poly_ctxt, arch_params)
    return PerfCounter()


def intt(poly_ctxt: params.PolyContext, arch_params: params.ArchParam):
    """Inverse NTT, including generating its phi and twiddle factors."""
    compute_phi(poly_ctxt, arch_params)
    compute_tf(poly_ctxt, arch_params)
    ntt_common(poly_ctxt, arch_params)
    return PerfCounter()


def automorph(poly_ctxt: params.PolyContext, arch_param: params.ArchParam):
    """Permute coefficients (a rotation). Costs cycles but no modular arithmetic."""
    stats = PerfCounter()
    stats.arch.auto_cyc_fm_wc = poly_ctxt.N * poly_ctxt.limbs
    stats.arch.auto_cyc_fm_bc = (poly_ctxt.N * poly_ctxt.limbs) / (
        arch_param.funits * arch_param.sets
    )
    stats.arch.auto_cyc_sm_wc = arch_param.auto_lat + stats.arch.auto_cyc_fm_wc
    stats.arch.auto_cyc_sm_bc = arch_param.auto_lat + stats.arch.auto_cyc_fm_bc
    return stats
