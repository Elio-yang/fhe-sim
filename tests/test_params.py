import pytest

from simfhe import params


def test_N():
    assert params.SchemeParams().N == 2**17
    assert params.SchemeParams(logN=16).N == 2**16


def test_poly_context_sizes():
    ctxt = params.PolyContext(logq=50, logN=17, dnum=2, limbs=40)
    assert ctxt.alpha == 20
    assert ctxt.size_in_bytes == 2**17 * 40 * 50 / 8
    assert ctxt.key_switch_context().limbs == 40 + 20 + 1
    assert ctxt.drop(6).limbs == 34


def test_best_params_limb_budget():
    p = params.BEST_PARAMS
    assert p.max_limbs == 3069 // 50
    assert p.he_fft_limbs == 6  # one limb per FFT iteration
    assert p.eval_sine_limbs == 9  # ceil(log2(63)) + r + 1
    assert p.bootstrapping_Q0_limbs == 40  # (61 - 1) * dnum // (dnum + 1)
    assert p.limbs_PQ == 61  # 40 + ceil(40 / dnum) + 1
    assert p.fresh_limbs == 19  # 40 - 2 * 6 - 9


def test_bootstrap_level_chain():
    p = params.BEST_PARAMS
    assert p.mod_raise_ctxt.limbs == 40
    assert p.cts_ctxt.limbs == 34  # after CoeffToSlot
    assert p.eval_sine_ctxt.limbs == 25  # after EvalMod
    assert p.fresh_ctxt.limbs == 19  # after SlotToCoeff


def test_override_q0_limbs():
    p = params.GPU_PARAMS
    assert p.bootstrapping_Q0_limbs == 38
    assert p.fresh_limbs == 23  # 38 - 2 * 3 - (ceil(log2(31)) + 3 + 1)


@pytest.mark.parametrize(
    "logN,fft_iters,expected",
    [
        (17, 3, [5, 5, 6]),
        (17, 6, [2, 2, 3, 3, 3, 3]),
        (16, 4, [3, 4, 4, 4]),
    ],
)
def test_bsgs_iters(logN, fft_iters, expected):
    p = params.SchemeParams(logN=logN, fft_iters=fft_iters)
    assert p.bsgs_iters == expected
    assert sum(p.bsgs_iters) == logN - 1


def test_not_enough_fresh_limbs():
    p = params.SchemeParams(logN=16, dnum=1, fft_iters=15)
    with pytest.raises(ValueError, match="not enough fresh limbs"):
        _ = p.fresh_limbs
