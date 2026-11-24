"""CKKS bootstrapping: CoeffToSlot, EvalMod (twice) and SlotToCoeff."""

from simfhe import eval_sine, evaluator, fft, params
from simfhe.perf_counter import PerfCounter


def conj_and_add(poly_ctxt: params.PolyContext, arch_params: params.ArchParam):
    """Conjugate the ciphertext and form the sum and difference with the original.

    Memory is self-contained: nothing is on chip at the start or at the end.
    """
    stats = PerfCounter()

    # TODO: large cache check
    stats.arch.dram_limb_rd += 2 * poly_ctxt.size_in_bytes

    evaluator.rotate(poly_ctxt, arch_params)

    # read in the input again for the addition and subtraction
    # TODO: large cache check
    stats.arch.dram_limb_rd += 2 * poly_ctxt.size_in_bytes

    evaluator.add(poly_ctxt, arch_params)
    evaluator.add(poly_ctxt, arch_params)

    # TODO: large cache check
    stats.arch.dram_limb_wr += 2 * poly_ctxt.size_in_bytes

    return stats


def coeff_to_slot(input_ctxt: params.PolyContext, scheme_params: params.SchemeParams):
    """CoeffToSlot: homomorphic FFT, then split real and imaginary parts.

    Memory is self-contained: nothing is on chip at the start or at the end.
    """
    stats = PerfCounter()

    fft.fft(input_ctxt, scheme_params)

    # fft() asserts that it consumed exactly he_fft_limbs limbs.
    conj_ctxt = input_ctxt.drop(scheme_params.he_fft_limbs)
    conj_and_add(conj_ctxt, scheme_params.arch_param)

    # the multiplication by i is absorbed into the next multiplication of the
    # non-linear approximation.

    return stats


def slot_to_coeff(poly_ctxt: params.PolyContext, scheme_params: params.SchemeParams):
    """SlotToCoeff: recombine real and imaginary parts, then the inverse FFT."""
    stats = PerfCounter()

    # the last multiplication by i was folded into the polynomial evaluation
    evaluator.add(poly_ctxt, scheme_params.arch_param)
    fft.fft(poly_ctxt, scheme_params)

    return stats


def bootstrap(scheme_params: params.SchemeParams):
    """Full bootstrap of one ciphertext, starting right after modulus raising."""
    stats = PerfCounter()

    # modulus raising itself is not counted
    coeff_to_slot(scheme_params.mod_raise_ctxt, scheme_params)

    if scheme_params.arch_param.cache_style >= params.CacheStyle.HUGE:
        # cache the multiplication key
        key_ctxt = scheme_params.cts_ctxt.key_switch_context()
        stats.arch.dram_auto_rd += scheme_params.arch_param.key_sz(
            key_ctxt.size_in_bytes
        )

    for _ in range(2):
        eval_sine.eval_sine(scheme_params.cts_ctxt, scheme_params)
    # write out eval sine result
    # TODO: large cache check
    stats.arch.dram_limb_wr += 2 * 2 * scheme_params.eval_sine_ctxt.size_in_bytes
    slot_to_coeff(scheme_params.eval_sine_ctxt, scheme_params)

    return stats
