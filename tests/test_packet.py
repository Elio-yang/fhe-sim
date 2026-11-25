"""Milestone D: L2 packet-level model of one collective on one switch."""

import pytest

from simfhe.netsim.packet import SwitchHW, ideal_time_us, run_collective

MiB = 1 << 20


def test_bytes_match_the_analytic_volumes():
    # payload per uplink / downlink as collectives.volume, plus one header per packet
    hw = SwitchHW()
    P, S = 8, 12 * MiB
    c = S // P
    pk = c // hw.mtu_bytes
    hdr = hw.header_bytes
    ring = run_collective("ring_ag", P, S, hw)
    assert ring.wire_bytes == P * (P - 1) * (c + pk * hdr)
    mc = run_collective("switch_multicast", P, S, hw)
    assert mc.wire_bytes == P * (c + pk * hdr)  # each chunk goes up once
    assert mc.down_bytes == P * (P - 1) * (c + pk * hdr)
    red = run_collective("switch_reduce", P, S, hw)
    assert red.wire_bytes == P * (P - 1) * (c + pk * hdr)
    assert red.down_bytes == P * (c + pk * hdr)  # one summed chunk per destination


@pytest.mark.parametrize("alg", ["direct_ag", "switch_multicast", "switch_reduce"])
def test_one_step_algorithms_match_l1(alg):
    # Without skew and with buffers above the bandwidth-delay product, the packet
    # model agrees with the alpha-beta time up to the header overhead (64 / 4096).
    r = run_collective(alg, 8, 12 * MiB)
    assert r.time_us == pytest.approx(ideal_time_us(alg, 8, 12 * MiB), rel=0.02)


def test_ring_pipelines_its_steps():
    # Per-packet forwarding hides the ring's step latencies at large sizes: the time
    # approaches the bandwidth floor (P - 1) c / bw and never exceeds L1.
    r = run_collective("ring_ag", 8, 64 * MiB)
    floor = 7 * (8 * MiB) / (1e3 * SwitchHW().link_GBps)
    assert floor <= r.time_us <= ideal_time_us("ring_ag", 8, 64 * MiB)


def test_skew_grows_the_reduction_buffer():
    aligned = run_collective("switch_reduce", 8, 12 * MiB)
    late = run_collective("switch_reduce", 8, 12 * MiB, start_us=[0.0] * 7 + [5.0])
    assert late.max_reduction_bytes > 50 * aligned.max_reduction_bytes
    assert late.time_us > aligned.time_us


def test_credits_below_bdp_slow_the_links():
    # 0.25 MiB of buffer per output queue is under the credit loop's bandwidth-delay
    # product (about 0.94 MB), so senders stall waiting for credits.
    small = run_collective(
        "direct_ag", 8, 12 * MiB, SwitchHW(port_buffer_bytes=256 * 1024)
    )
    big = run_collective("direct_ag", 8, 12 * MiB)
    assert small.time_us > 1.5 * big.time_us
    assert small.max_queue_bytes <= 256 * 1024


def test_packet_log():
    r = run_collective("switch_multicast", 4, 64 * 1024, SwitchHW(log_packets=True))
    assert len(r.log) == 4 * 3 * (16 * 1024 // 4096)
    with pytest.raises(ValueError):
        run_collective("tree", 4, 1024)


def test_credit_loop_throughput():
    # With a 256 KiB output queue below the bandwidth-delay product, each downlink
    # receives at most Q per credit loop (2 link latencies + switch = 1.3 us): the
    # direct AllGather of 12 MiB moves 7 x 1.5 MiB into every downlink at about
    # Q / 1.3 us (plus header overhead and the first-packet latency).
    hw = SwitchHW(port_buffer_bytes=256 * 1024)
    r = run_collective("direct_ag", 8, 12 * MiB, hw)
    loop = 2 * hw.link_latency_us + hw.switch_latency_us
    rate = 256 * 1024 / loop  # bytes per us
    per_down = 7 * (12 * MiB // 8) * (1 + hw.header_bytes / hw.mtu_bytes)
    assert r.time_us == pytest.approx(per_down / rate, rel=0.06)
