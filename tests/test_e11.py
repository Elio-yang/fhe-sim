"""Branch p4-switch: E11's closed-form check (experiments/e11_p4_switch.py)."""

from experiments import e11_p4_switch as e11


def test_latency_bound_tracks_the_p4_gain():
    # sum over the NVLS critical path of max(0, alpha_j - c): the bound shrinks as
    # the P4 call latency grows and reaches the NVLS-only 30 us at 25 us. Up to
    # 10 us it explains 80-90% of the simulated P4 (F1 + F2 + F4) gain; the rest is
    # padding elimination (F4), which the latency bound leaves out.
    rows = e11.bound_rows()
    b = [r["bound_us"] for r in rows]
    assert b == sorted(b, reverse=True)
    last = rows[-1]
    assert last["call_latency_us"] == 25.0 and abs(last["bound_us"] - 30.2) < 1.0
    for r in rows:
        if r["call_latency_us"] <= 10.0:
            assert 0.75 * r["p4_gain_us"] <= r["bound_us"] <= r["p4_gain_us"]
