"""Matched communication interventions on the same CKKS event graphs.

Run from the repository root with python -m experiments.critical_path.
Two protocol sets are calibrated independently on the same two bootstrap times.
Only the network configuration varies after calibration. Each variant may
reselect algorithms. For a fixed graph, repricing the baseline critical path
with the *new* event costs gives an upper bound on the time saved.
"""

import argparse
import json
import math
from dataclasses import replace

from experiments.common import (
    RESULTS,
    baseline,
    fit_param,
    out_dir,
    with_gpu,
    with_scale,
    write_csv,
)
from experiments.e4_cerium_groundtruth import BOOTSTRAP_FN
from simfhe import run
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.scheduler import schedule
from simfhe.obs.metrics import critical_path, critical_path_composition, gpu_breakdown
from simfhe.workloads import suite


def config(p, fixed, expanded):
    cfg = baseline(
        system__gpus=p, system__gpu="b200", system__net__compare_ring_protocols=expanded
    )
    return with_gpu(cfg, kernel_fixed_us=fixed)


def variants(net):
    """The bus sweep keeps protocol caps. The transfer sweep halves all data times."""
    yield "base", net
    yield "startup/2", replace(net, latency_scale=0.5)
    yield "transfer/2", replace(net, transfer_scale=0.5)
    yield (
        "bandwidth*2",
        replace(
            net, fabric=replace(net.fabric, link_bw_GBps=2 * net.fabric.bus_bw_GBps)
        ),
    )
    yield "ring", replace(net, fabric=replace(net.fabric, nvls=False))
    yield (
        "reduced_bw",
        replace(net, security=replace(net.security, cc_mode=True, nvls_in_cc=True)),
    )
    yield "cc", replace(net, security=replace(net.security, cc_mode=True))
    yield "compact", replace(net, switch=replace(net.switch, F4=True))


def compare_rank_sequences(trace):
    """Check each rank's ordered (primitive, group size, chunk size) triples."""
    src = RESULTS / "e4_cerium_groundtruth" / "cerium_collectives.json"
    ext = json.loads(src.read_text())[BOOTSTRAP_FN]
    for g in range(trace.cp.P):
        actual = [
            (e.collective.value, e.P, e.chunk_limbs)
            for e in trace.comm_events
            if g in e.group
            for _ in range(e.count)
        ]
        expected = [
            (c["collective"], c["comm_size"], c["comm_num_limbs"]) for c in ext[str(g)]
        ]
        yield dict(
            rank=g,
            compiled=len(expected),
            simulated=len(actual),
            matches=sum(a == b for a, b in zip(expected, actual)),
            exact=actual == expected,
        )


def analyze(name, p, expanded, fixed, scale, mapping="cerium"):
    cp, net, gpu, sched = run.build(with_scale(config(p, fixed, expanded), scale))
    tr = Trace(cp)
    suite.build_app(tr, name, **({} if mapping == "cerium" else {"mapping": mapping}))
    repeat = suite.SUITE[name].repeat
    base = None
    for label, scenario in variants(net):
        res = schedule(tr, scenario, gpu, sched)
        if base is None:
            base = res
            path = critical_path(base)
            assert math.isclose(
                sum(critical_path_composition(base).values()),
                base.makespan,
                rel_tol=1e-9,
            )
        old_path = sum(res.end[i] - res.start[i] for i in path)
        if old_path > res.makespan + 1e-5:
            raise AssertionError("the baseline path must remain feasible")
        cp_costs = critical_path_composition(res)
        bd = gpu_breakdown(res)

        def count_if(predicate, r=res):
            return sum(r.event(i).count for i, t in r.timings.items() if predicate(t))

        yield dict(
            app=name,
            mapping=mapping,
            P=p,
            protocols="expanded" if expanded else "simple",
            variant=label,
            fixed_us=fixed,
            scale=scale,
            repeat=repeat,
            total_us=res.makespan * repeat,
            saving_pct=100 * (1 - res.makespan / base.makespan),
            bound_pct=100 * (1 - old_path / base.makespan),
            calls=count_if(lambda t: True) * repeat,
            cp_calls=sum(
                res.event(i).count for i in critical_path(res) if i in res.timings
            )
            * repeat,
            switch_calls=count_if(lambda t: t.algorithm != "ring") * repeat,
            ll=count_if(lambda t: t.protocol == "ll") * repeat,
            ll128=count_if(lambda t: t.protocol == "ll128") * repeat,
            startup_dominant=count_if(lambda t: t.bound == "latency") * repeat,
            changed_calls=sum(
                res.event(i).count
                for i, t in res.timings.items()
                if (t.algorithm, t.protocol)
                != (base.timings[i].algorithm, base.timings[i].protocol)
            )
            * repeat,
            payload_MiB=sum(e.buffer_bytes * e.count for e in tr.comm_events)
            * repeat
            / 2**20,
            sent_MiB=sum(
                t.wire_bytes * res.event(i).count for i, t in res.timings.items()
            )
            * repeat
            / 2**20,
            cp_startup_us=cp_costs.get("comm_latency", 0) * repeat,
            cp_transfer_us=cp_costs.get("comm_bandwidth", 0) * repeat,
            cp_staging_us=cp_costs.get("comm_staging", 0) * repeat,
            mean_exposed_us=sum(g["exposed_comm"] for g in bd.values())
            / len(bd)
            * repeat,
        )
        if p == 1:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    args = parser.parse_args()
    out = out_dir("critical_path", args.out)
    cp, *_ = run.build(baseline())
    tr = Trace(cp)
    suite.build_app(tr, "bootstrap")
    write_csv(out / "signatures.csv", compare_rank_sequences(tr))
    rows = []
    names = [
        a.name for a in suite.SUITE.values() if a.tier != "op" and a.kind != "non-FHE"
    ]
    for expanded in (False, True):
        fixed, scale = fit_param(
            lambda p, f, exp=expanded: config(p, f, exp), 0, 12, 8, iters=28
        )
        print("Expanded", expanded, "fixed", fixed, "scale", scale, flush=True)
        for name in ["bootstrap"] + [n for n in names if n != "bootstrap"]:
            for p in (1, 2, 4, 8) if name == "bootstrap" else (8,):
                rows.extend(analyze(name, p, expanded, fixed, scale))
            if name in ("bert", "llama_block", "resnet20"):
                for mapping in ("task_only", "limb_only"):
                    rows.extend(analyze(name, 8, expanded, fixed, scale, mapping))
            write_csv(out / "comparisons.csv", rows)
            print(name, len(rows), flush=True)


if __name__ == "__main__":
    main()
