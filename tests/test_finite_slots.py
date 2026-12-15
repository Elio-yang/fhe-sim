"""Finite accumulation credits for ordered, lossless ReduceScatter."""

from dataclasses import replace

import pytest

from simfhe.netsim.packet import SwitchHW, run_collective

HW = SwitchHW(
    mtu_bytes=256,
    header_bytes=64,
    link_GBps=721.8,
    adder_GBps=640,
    input_buffer_bytes=1024 * 1024,
)


def run(p, packets, slots, starts=None, tail=0, hw=HW):
    capacity = None if slots is None else slots * hw.mtu_bytes * p
    result = run_collective(
        "switch_reduce",
        p,
        p * (packets * hw.mtu_bytes + tail),
        replace(hw, reduction_pool_bytes=capacity),
        start_us=starts,
    )
    if slots is not None:
        assert result.max_reduction_bytes <= result.max_slot_reserved <= capacity
    assert result.packets == p * (p - 1) * (packets + int(tail > 0))
    assert result.wire_bytes == (p - 1) * result.down_bytes
    return result


@pytest.mark.parametrize("p", [2, 3, 4, 8])
@pytest.mark.parametrize("slots", [1, 2, 5])
def test_credit_wrap_with_tail_and_stragglers(p, slots):
    # Each source holds the first position of a different destination
    # in its transmit FIFO. A per-packet allocation with no reuse by
    # peers would deadlock in the one-slot-per-destination case.
    starts = [(r * 13) % 7 for r in range(p)]
    full = run(p, 13, None, starts, tail=37)
    small = run(p, 13, slots, starts, tail=37, hw=replace(HW, log_packets=True))
    assert small.time_us >= full.time_us
    assert max(small.slot_wait_us) > 0
    assert sorted((d, tag[1]) for _, d, _, tag in small.log) == [
        (d, i) for d in range(p) for i in range(14)
    ]
    assert small.down_bytes == p * (13 * 256 + 37 + 14 * 64)


def test_late_contributor_must_not_request_second_storage_slot():
    # All contributors of the only generation share each destination slot.
    p = 8
    r = run(p, 1, 1, starts=[0] * 7 + [100])
    assert r.slot_wait_us == [0] * p
    assert r.max_slot_reserved == p * HW.mtu_bytes
    assert r.time_us == pytest.approx(run(p, 1, None, [0] * 7 + [100]).time_us)


def test_small_window_serializes_with_known_credit_cycle():
    # With two ranks, one remote contribution per destination, and one
    # slot, this is stop-and-wait. One new offset begins immediately on
    # receipt of the preceding credit. Last data also needs downlink TX.
    packets = 7
    frame = (HW.mtu_bytes + HW.header_bytes) / (1000 * HW.link_GBps)
    add = HW.mtu_bytes / (1000 * HW.adder_GBps)
    credit = 2 * HW.link_latency_us + HW.switch_latency_us + frame + add
    r = run(2, packets, 1)
    assert r.time_us == pytest.approx(packets * credit + frame)
    assert r.slot_wait_us == pytest.approx([(packets - 1) * (credit - frame)] * 2)


def test_large_window_matches_unlimited_even_with_slow_adder():
    p = 8
    starts = [0] * 7 + [3]
    hw = replace(HW, adder_GBps=90, input_buffer_bytes=4 * 320)
    free = run(p, 120, None, starts, hw=hw)
    wide = run(p, 120, 120, starts, hw=hw)
    assert wide.time_us == pytest.approx(free.time_us)
    assert wide.max_reduction_bytes == free.max_reduction_bytes
    assert wide.slot_wait_us == [0] * p
    assert wide.max_input_reserved <= hw.input_buffer_bytes


def test_finite_reservation_caps_actual_state_under_skew():
    p = 8
    starts = [0] * 7 + [8]
    free = run(p, 128, None, starts)
    bounded = run(p, 128, 8, starts)
    assert bounded.max_reduction_bytes < free.max_reduction_bytes
    assert max(bounded.slot_wait_us) > 0
    assert bounded.time_us > free.time_us


def test_invalid_pool_size_or_collective():
    with pytest.raises(ValueError, match="one slot"):
        run_collective("switch_reduce", 4, 4096, replace(HW, reduction_pool_bytes=1023))
    with pytest.raises(ValueError, match="switch_reduce"):
        run_collective(
            "switch_multicast", 4, 4096, replace(HW, reduction_pool_bytes=1024)
        )
