"""Print the bootstrapping start level and the size of one key-switching key."""

from simfhe.params import BEST_ARCH_PARAMS, FFTStyle, SchemeParams

params = SchemeParams(
    logq=50,
    logN=17,
    dnum=2,
    fft_iters=6,
    fft_style=FFTStyle.UNROLLED_HOISTED,
    arch_param=BEST_ARCH_PARAMS,
)

print("Q0 limbs", params.bootstrapping_Q0_limbs)
key_ctxt = params.cts_ctxt.key_switch_context()
key_switch_size = params.arch_param.key_sz(key_ctxt.size_in_bytes)
print("key switch key size", key_switch_size / 1000000, "MB")
