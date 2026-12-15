"""Reproduce switch sensitivity, packet checks, and CP-MM communication.
Run after experiments.critical_path. All times are simulated.
"""

import argparse
import csv
from dataclasses import asdict, replace

from experiments.common import RESULTS, out_dir, write_csv, with_scale
from experiments.critical_path import config
from simfhe import run
from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.events import Collective, CommEvent, Origin
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.analytic import NetConfig, SwitchFeatures, time_collective
from simfhe.netsim.budget import SwitchBudget
from simfhe.netsim.packet import SwitchHW, run_collective
from simfhe.netsim.scheduler import schedule
from simfhe.workloads import suite

MIB = 1 << 20
LINE = 721.8


def designs():
    ref = SwitchBudget()
    yield "reference", ref
    for lanes, banks, pk in (
        (32, 64, 1),
        (64, 128, 1),
        (128, 256, 2),
        (145, 296, 3),
        (160, 512, 3),
    ):
        yield "paired", replace(ref, lanes=lanes, banks=banks, packet_lanes=pk)
    for knob, vals in {
        "lanes": [16, 32, 64, 96, 128, 144, 145, 160, 192],
        "packet_lanes": [1, 2, 3, 4],
        "input_KiB": [64, 128, 256, 512, 768, 1024, 2048],
        "output_KiB": [64, 128, 256, 512, 768, 1024, 2048],
        "banks": [32, 64, 128, 256, 288, 296, 512, 1024],
        "skew_us": [0, 1, 2, 5, 10, 20],
        "payload": [128, 256, 512, 1024, 4096],
        "clock_GHz": [0.5, 0.75, 1, 1.25, 1.5],
    }.items():
        for value in vals:
            yield knob, replace(ref, **{knob: value})
    for banks in (256, 512, 1024, 2048, 4096):
        yield "narrow", replace(ref, bank_bits=32, banks=banks)
    for call in (3, 5, 10, 15, 20, 25):
        for lanes in (16, 32, 64, 96, 128, 160):
            yield "grid", replace(ref, call_us=call, lanes=lanes)


def budget_net(net, hw, policy):
    # The custom switch replaces NVLS. The programmable reduction engine
    # is optional. Multicast uses an independent replication data path.
    add = policy != "multicast"
    feats = SwitchFeatures(
        F1=True, F2=add, F4=True, policy="force" if policy == "force" else "available"
    )
    return replace(
        net,
        budget=hw,
        switch=feats,
        allgather="ring",
        reducescatter="ring",
        allreduce="ring",
    )


def budgets():
    with open(RESULTS / "critical_path/comparisons.csv") as f:
        bases = [
            r
            for r in csv.DictReader(f)
            if r["app"] == "bootstrap" and r["P"] == "8" and r["variant"] == "base"
        ]
    for b in bases:
        expanded = b["protocols"] == "expanded"
        cp, net, gpu, sched = run.build(
            with_scale(config(8, float(b["fixed_us"]), expanded), float(b["scale"]))
        )
        tr = Trace(cp)
        suite.build_app(tr, "bootstrap")
        base = schedule(tr, net, gpu, sched).makespan
        for knob, hw in designs():
            for policy in ("force", "fallback", "multicast"):
                if policy == "multicast" and knob not in ("reference", "grid"):
                    continue
                res = schedule(tr, budget_net(net, hw, policy), gpu, sched)
                n = sum(t.algorithm == "switch_reduce" for t in res.timings.values())
                rates = hw.rates(Collective.REDUCESCATTER, 8, LINE)
                # RS direction: seven input chunks per output chunk.
                rates["output"] *= 7
                yield dict(
                    protocols=b["protocols"],
                    knob=knob,
                    policy=policy,
                    **asdict(hw),
                    **hw.area(),
                    limit=min(rates, key=rates.get),
                    reduction_GBps=min(rates.values()),
                    time_us=res.makespan,
                    saving_pct=100 * (1 - res.makespan / base),
                    switch_reductions=n,
                )


def packets():
    # Isolate ingress with a reduction, egress with a multicast. No startup
    # or GPU staging. Compare to the independent streaming service formula.
    for alg, coll, mib in (
        ("switch_reduce", Collective.REDUCESCATTER, 24),
        ("switch_multicast", Collective.ALLGATHER, 14),
    ):
        red = alg == "switch_reduce"
        for knob, vals in (
            ("window", [128, 256, 512, 768, 1024, 2048]),
            ("lanes", [32, 64, 128, 160] if red else []),
            ("skew", [1, 2, 5, 10] if red else []),
        ):
            for val in vals:
                kib = val if knob == "window" else 1024
                skew = val if knob == "skew" else 0
                lanes = val if knob == "lanes" else 160
                hw = SwitchBudget(
                    lanes=lanes,
                    input_KiB=kib if red else 1024,
                    output_KiB=1024 if red else kib,
                )
                pkt = SwitchHW(
                    mtu_bytes=256 if red else 4096,
                    adder_GBps=4 * lanes,
                    input_buffer_bytes=hw.input_KiB * 1024,
                    port_buffer_bytes=hw.output_KiB * 1024,
                )
                r = run_collective(alg, 8, mib * MIB, pkt, start_us=[0] * 7 + [skew])
                chunk = mib * MIB // 8
                service, limit = hw.service(
                    coll, 8, LINE, chunk * (7 if red else 1), chunk * (1 if red else 7)
                )
                pred = service + hw.credit_us
                yield dict(
                    alg=alg,
                    knob=knob,
                    value=val,
                    limit=limit,
                    packet_us=r.time_us,
                    predicted_no_skew_us=pred,
                    delta_pct=100 * (r.time_us / pred - 1),
                    peak_reserved_KiB=r.max_input_reserved / 1024,
                    peak_output_KiB=r.max_queue_bytes / 1024,
                    peak_state_MiB=r.max_reduction_bytes / MIB,
                    packets=r.packets,
                )


def matrix_shape(tokens, split, n=65536, m=4096, k=4096):
    """Two 32-bit limbs. Token-sharded output, both components and limbs local.
    Split means two concurrent 4-GPU groups, each holding a separate prime.
    """
    if tokens <= 0 or tokens % 8 or k % 8 or n % m:
        raise ValueError("requires T,K divisible by eight and M dividing N")
    group = 4 if split else 8
    limbs = 1 if split else 2
    z = 4 * limbs * (n + m) * tokens
    return dict(
        group=group,
        buffer=z,
        rs_send=z * (group - 1) // group,
        exchange=z // (2 * group) if split else 0,
        weights=4 * limbs * (n + m) * k // group,
    )


def matrix():
    for tokens in (8, 16, 32, 64, 128, 256, 512, 1024):
        for split in (False, True):
            shape = matrix_shape(tokens, split)
            p = shape["group"]
            # One slot is a contiguous output shard, with both components
            # packed together. No padding. The ring model prices transport only.
            ev = CommEvent(
                0,
                tuple(range(p)),
                Collective.REDUCESCATTER,
                tuple((i,) for i in range(p)),
                shape["buffer"] // p,
                Origin.CROSS_PARTITION,
            )
            cp = CeriumParams(P=p, prime_bits=28)
            for mode in ("simple", "expanded"):
                net = NetConfig(
                    compare_ring_protocols=mode == "expanded", reducescatter="nccl_like"
                )
                for design in ("base", "32 lanes", "160 lanes"):
                    if design == "base":
                        cfg = net
                    else:
                        cfg = budget_net(
                            net, SwitchBudget(lanes=int(design.split()[0])), "fallback"
                        )
                    t = time_collective(ev, cfg, cp)
                    peer = (11.8 + shape["exchange"] / (1000 * LINE)) if split else 0
                    yield dict(
                        tokens=tokens,
                        layout="prime" if split else "flat",
                        protocols=mode,
                        design=design,
                        **shape,
                        fits_30bit=CeriumParams(prime_bits=30).int_add_fits(p),
                        algorithm=t.algorithm,
                        protocol=t.protocol,
                        startup_us=t.latency_us,
                        transfer_us=t.bandwidth_us,
                        exchange_us=peer,
                        total_us=t.time_us + peer,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    d = out_dir("switch_budget", parser.parse_args().out)
    for name, fn in (("matrix", matrix), ("budgets", budgets), ("packets", packets)):
        write_csv(d / (name + ".csv"), fn())
        print(name, flush=True)
