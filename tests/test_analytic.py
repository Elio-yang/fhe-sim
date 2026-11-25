"""A3: analytic (L1) collective timing, hand-checked against NCCL's formulas.

NCCL references are to NCCL 2.32.7 (github.com/NVIDIA/nccl): src/tuning/ring.cc
(ring model and Blackwell plateau), src/tuning/nvls.cc (NVLS model),
src/tuning/cost_model.cc:148-170 (latency constants), src/tuning/tuning_general.cc:58-72
(time = lat + nBytes / (1000 * bw)), src/graph/topo.h:24-26 (per-link bandwidth).
"""

import pytest

from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.events import Collective, CommEvent, Origin
from simfhe.multigpu.lowering import Trace, agg_ks, bcast_ks, rescale
from simfhe.netsim.analytic import NetConfig, SwitchFeatures, time_collective
from simfhe.netsim.security import SecurityConfig, payload_bytes
from simfhe.netsim.topology import fabric

LIMB = 262144
B200_BUS = 18 * 40.1  # GB/s, topo.h SM100_NVLINK_BW * 18 links
H100_BUS = 18 * 20.6


def event(op, P=8):
    tr = Trace(CeriumParams(P=P))
    op(tr, tr.ciphertext(51))
    (ev,) = tr.comm_events
    return ev


def bcast_ag(P=8):
    return event(lambda t, c: bcast_ks(t, c), P)


def agg_rs(P=8):
    return event(lambda t, c: agg_ks(t, c), P)


def rescale_ag(P=8):
    return event(lambda t, c: rescale(t, c), P)


def allreduce(P=8, limbs=102):
    full = tuple(range(limbs))
    return CommEvent.from_rank_limbs(
        0, range(P), Collective.ALLREDUCE, [[full] * P], LIMB, Origin.AGG_KS
    )[0]


def plateau(steps, S, P, channels=16):
    """NCCL ring.cc plateau factor, single Blackwell NVLink domain, Simple."""
    per = S / (channels * P)
    eff = 0.4 - (0.1 * min(1, (per - 262144) / 262144) if per > 262144 else 0)
    return 1 + (1 - 0.25 ** max(0, steps - 1)) * eff


def test_ring_allgather_matches_nccl():
    # Ring/Simple on 8 x B200: lat = (8.4 + 7 * 3.4) * plateau;
    # bw part = S / (1000 * busBW * P / steps), S = 8 * 7 limbs.
    S = 8 * 7 * LIMB
    t = time_collective(bcast_ag())
    assert t.algorithm == "ring" and t.steps == 7 and t.buffer_bytes == S
    assert t.latency_us == pytest.approx((8.4 + 7 * 3.4) * plateau(7, S, 8))
    assert t.bandwidth_us == pytest.approx(S / (1000 * B200_BUS * 8 / 7))
    assert t.time_us == pytest.approx(62.8727, abs=1e-3)
    assert t.bound == "latency"


def test_ring_h100_has_no_plateau():
    # The plateau factor applies only to Blackwell NVLink (ring.cc isBlackwellNvLink).
    S = 8 * 14 * LIMB
    t = time_collective(agg_rs(), NetConfig(fabric=fabric("h100x8")))
    assert t.latency_us == pytest.approx(8.4 + 7 * 3.4)
    assert t.bandwidth_us == pytest.approx(S / (1000 * H100_BUS * 8 / 7))


def test_ring_allreduce_matches_nccl():
    # AllReduce: 2 (P - 1) steps; NCCL bw = busBW * P / steps.
    ev = allreduce()
    S = 102 * LIMB
    t = time_collective(ev)
    assert t.steps == 14
    assert t.latency_us == pytest.approx((8.4 + 14 * 3.4) * plateau(14, S, 8))
    assert t.bandwidth_us == pytest.approx(S / (1000 * B200_BUS * 8 / 14))


def test_ll_protocol():
    # LL: base 6.6, hw 0.6 per step, no plateau; bandwidth min(busBW / 2, llMaxBw),
    # with llMaxBw = 2 * 141.2 for Blackwell single node (cost_model.cc llMaxBws).
    t = time_collective(bcast_ag(), NetConfig(protocol="ll"))
    assert t.latency_us == pytest.approx(6.6 + 7 * 0.6)
    assert t.bandwidth_us == pytest.approx(7 * 7 * LIMB / (1000 * 2 * 141.2))


def test_nvls_reducescatter_matches_nccl():
    # nvls.cc: lat = 25 us; bw = busBW * eff * (nCh - 1) / nCh * (P - 1) / P against S.
    S = 8 * 14 * LIMB
    net = NetConfig(switch=SwitchFeatures(F2=True))
    t = time_collective(agg_rs(), net)
    assert t.algorithm == "switch_reduce" and t.steps == 1
    assert t.latency_us == 25.0
    bw = B200_BUS * 0.74 * 15 / 16 * 7 / 8
    assert t.time_us == pytest.approx(25 + S / (1000 * bw))


def test_nvls_allreduce_matches_nccl():
    # nvls.cc: AllReduce bw = 2 * busBW * eff * (nCh - 1) / nCh, then * P / nSteps.
    S = 102 * LIMB
    t = time_collective(allreduce(), NetConfig(switch=SwitchFeatures(F2=True)))
    alg_bw = 2 * B200_BUS * 0.74 * 15 / 16 * 8 / 14
    assert t.time_us == pytest.approx(25 + S / (1000 * alg_bw))
    assert t.steps == 2


def test_alpha_beta_model():
    # Our model: sync + steps * (2 hops + switch) + busiest link / (bw * efficiency).
    net = NetConfig(latency_model="alpha_beta")
    t = time_collective(bcast_ag(), net)
    assert t.latency_us == pytest.approx(2.0 + 7 * (2 * 1.0 + 0.3))
    assert t.bandwidth_us == pytest.approx(49 * LIMB / (1000 * B200_BUS))
    sw = time_collective(
        bcast_ag(),
        NetConfig(latency_model="alpha_beta", switch=SwitchFeatures(F1=True)),
    )
    assert sw.latency_us == pytest.approx(2.0 + 1 * 2.3)


def test_switch_features_cut_steps_not_the_busy_link():
    # Multicast leaves each GPU's downlink with (P - 1) m limbs, and switch reduce
    # leaves each uplink with (P - 1) m limbs (PLAN 2.4): the busiest link is
    # unchanged, while steps drop from 7 to 1.
    ring = time_collective(agg_rs())
    red = time_collective(agg_rs(), NetConfig(switch=SwitchFeatures(F2=True)))
    assert ring.max_link_bytes == red.max_link_bytes == 98 * LIMB
    assert (ring.steps, red.steps) == (7, 1)
    links = red.links(fabric())
    assert links["gpu0->sw"][0] == 98 * LIMB and links["sw->gpu0"][0] == 14 * LIMB


def test_f4_shrinks_rescale_bandwidth_time():
    # Rescale at P = 8: the busiest link carries 14 limbs (multicast) or 2 (F4).
    f1 = time_collective(rescale_ag(), NetConfig(switch=SwitchFeatures(F1=True)))
    f4 = time_collective(
        rescale_ag(), NetConfig(switch=SwitchFeatures(F1=True, F4=True))
    )
    assert (f1.max_link_bytes, f4.max_link_bytes) == (14 * LIMB, 2 * LIMB)
    assert f4.bandwidth_us == pytest.approx(f1.bandwidth_us / 7)
    assert f4.eliminate_padding and f4.real_bytes == f4.wire_bytes == 2 * LIMB


def test_cc_mode():
    # Under CC, switch features fall back to ring and bandwidth drops by 156 / 185.
    cc = SecurityConfig(cc_mode=True)
    feats = SwitchFeatures(F1=True, F2=True)
    plain = time_collective(agg_rs())
    t = time_collective(agg_rs(), NetConfig(security=cc, switch=feats))
    assert (
        t.algorithm == "ring" and t.encrypted and "unavailable under CC" in t.notes[0]
    )
    assert t.bandwidth_us == pytest.approx(plain.bandwidth_us * 185 / 156)
    # What-ifs: FHE flows exempt keeps the switch and skips encryption;
    # NVLS in CC keeps the switch but encrypts.
    ex = SecurityConfig(cc_mode=True, fhe_flows_exempt=True)
    t = time_collective(agg_rs(), NetConfig(security=ex, switch=feats))
    assert t.algorithm == "switch_reduce" and not t.encrypted
    nv = SecurityConfig(cc_mode=True, nvls_in_cc=True)
    t = time_collective(agg_rs(), NetConfig(security=nv, switch=feats))
    assert t.algorithm == "switch_reduce" and t.encrypted


def test_cc_calibration_large_allreduce():
    # PLAN 2.7 / 4.8: 4-GPU all-reduce busBW drops from 185 to 156 GB/s under CC.
    # For a bandwidth-bound call our busBW ratio approaches 156 / 185.
    ev = allreduce(P=4, limbs=4096)
    plain = time_collective(ev).busbw_GBps
    cc = time_collective(ev, NetConfig(security=SecurityConfig(cc_mode=True)))
    assert cc.busbw_GBps / plain == pytest.approx(156 / 185, rel=0.01)


def test_f2_overflow_falls_back_and_f3_does_not():
    # F2 adds uint32 residues: P * q < 2^32 only up to P = 16 (PLAN 2.3, F3 in 4.7).
    P = 32
    layout = [tuple(range(r, 51, P)) for r in range(P)]
    (ev,) = CommEvent.from_rank_limbs(
        0, range(P), Collective.REDUCESCATTER, [layout], LIMB, Origin.AGG_KS
    )
    t = time_collective(ev, NetConfig(switch=SwitchFeatures(F2=True)))
    assert t.algorithm == "ring" and "overflow" in t.notes[0]
    t = time_collective(ev, NetConfig(switch=SwitchFeatures(F3=True)))
    assert t.algorithm == "switch_reduce"


def test_busbw_and_payload():
    t = time_collective(rescale_ag())
    assert t.algbw_GBps == pytest.approx(t.buffer_bytes / (1e3 * t.time_us))
    assert t.busbw_GBps == pytest.approx(t.algbw_GBps * 7 / 8)
    # What the switch sees on a ring rescale: 14 real limbs, 98 zero limbs.
    seen = payload_bytes(t.volume)
    assert seen == {"ciphertext": 14 * LIMB, "zero_pad": 98 * LIMB, "plaintext": 0}
    row = t.to_row()
    assert row["padding_bytes"] == 98 * LIMB and row["bound"] == "latency"


def test_nccl_like_picks_the_faster_of_ring_and_nvls():
    # NCCL's tuner takes the lowest predicted time (src/tuning/tuning.cc). At P = 8
    # on B200: bcast AG and rescale AG go to NVLS, the agg RS stays on ring, and a
    # 51-limb AllReduce goes to NVLS (ring 62.9 / NVLS 58.5, ring 80.7 / NVLS 92.0,
    # ring 50.2 / NVLS 34.6, ring 110.8 / NVLS 48.4 us).
    nl = NetConfig(
        allgather="nccl_like", reducescatter="nccl_like", allreduce="nccl_like"
    )
    picks = {
        "bcast": time_collective(bcast_ag(), nl),
        "agg": time_collective(agg_rs(), nl),
        "rescale": time_collective(rescale_ag(), nl),
        "ar": time_collective(allreduce(limbs=51), nl),
    }
    assert {k: t.algorithm for k, t in picks.items()} == {
        "bcast": "switch_multicast",
        "agg": "ring",
        "rescale": "switch_multicast",
        "ar": "switch_reduce",
    }
    assert [round(picks[k].time_us, 1) for k in picks] == [58.5, 80.7, 34.6, 48.4]
    assert "nccl_like chose ring" in picks["agg"].notes[-1]
    # Under CC, NVLS is unavailable: nccl_like is ring-only.
    cc = NetConfig(allgather="nccl_like", security=SecurityConfig(cc_mode=True))
    assert time_collective(bcast_ag(), cc).algorithm == "ring"
    # A fabric without NVLS is ring-only too.
    no = NetConfig(allgather="nccl_like", fabric=fabric("b200x8", nvls=False))
    assert time_collective(bcast_ag(), no).algorithm == "ring"


def test_nvls_cta_limited():
    # nvls.cc:56-62,114: on Blackwell, fewer NVLS CTAs than channels scales AG/RS
    # bandwidth by ctas / channels, and a CTA-limited ReduceScatter adds 5 us.
    S = 8 * 14 * LIMB
    net = NetConfig(switch=SwitchFeatures(F2=True), nvls_ctas=12)
    t = time_collective(agg_rs(), net)
    bw = B200_BUS * 0.74 * 15 / 16 * 7 / 8 * 12 / 16
    assert t.latency_us == 30.0
    assert t.time_us == pytest.approx(30 + S / (1000 * bw))
    # Not triggered at the default (no CTA limit) or for AllReduce.
    ar = time_collective(allreduce(), net)
    assert ar.latency_us == 25.0


def test_unknown_algorithm_rejected():
    with pytest.raises(ValueError):
        NetConfig(allgather="tree")
