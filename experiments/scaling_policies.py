"""Matched multi-GPU sweeps for the paper's scaling and phase comparisons.

The published block is the B200 part of Cerium Table 1 (arXiv:2512.11269).
Each simulation is relative to its own fixed one-rank reference. In particular,
matrix plans never use a Cerium application latency as their denominator.
"""

import argparse
import csv
from math import isclose

from experiments.common import RESULTS, out_dir, with_scale, write_csv
from experiments.critical_path import config
from experiments.gemm_system import GPUS, PRODUCTS, plans
from experiments.switch_budget import budget_net
from simfhe import run
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.budget import SwitchBudget
from simfhe.netsim.scheduler import schedule
from simfhe.workloads import suite


BUS_RATES = (48, 64, 80, 96, 128, 160, 256, 721.8)


def programs():
    with (RESULTS / "critical_path/comparisons.csv").open() as f:
        refs = {
            r["app"]: r
            for r in csv.DictReader(f)
            if r["P"] == "8"
            and r["mapping"] == "cerium"
            and r["protocols"] == "expanded"
            and r["variant"] == "base"
        }
    fixed, scale = [float(refs["bootstrap"][k]) for k in ("fixed_us", "scale")]
    for name, ref in refs.items():
        app = suite.SUITE[name]
        pub = app.published_ms
        for p in GPUS:
            cp, net, gpu, sched = run.build(with_scale(config(p, fixed, True), scale))
            trace = Trace(cp)
            suite.build_app(trace, name)

            fast = budget_net(net, SwitchBudget(), "fallback")
            base, candidate = (
                schedule(trace, fabric, gpu, sched).makespan * app.repeat / 1000
                for fabric in (net, fast)
            )
            if p == 1:
                one = base
                assert isclose(candidate, one)
            if p == 8:
                assert isclose(1000 * base, float(ref["total_us"]), rel_tol=1e-7)
            yield dict(
                app=name,
                gpus=p,
                measured_ms=pub[p] if pub else "",
                measured_speedup=pub[1] / pub[p] if pub else "",
                reference_ms=base,
                switch_ms=candidate,
                reference_speedup=one / base,
                switch_speedup=one / candidate,
                saving_pct=100 * (1 - candidate / base),
            )


def matrices():
    # Compare a fixed inner split with the best legal grid/restoration
    # order. Include both switch choices for both mappings to isolate them.
    for ct, t in PRODUCTS:
        for bw in BUS_RATES:
            for p in GPUS:
                for fabric in ("expanded", "fast"):
                    options = [
                        r
                        for r in plans(ct, t, p, net=fabric, bw=bw)
                        if r["layout"] == "coeff"
                    ]
                    if p == 1 and fabric == "expanded":
                        one = options[0]["total_ms"]
                    ref = next(
                        r
                        for r in options
                        if r["rows"] == 1
                        and (not ct or p == 1 or r["restore_mode"] == "local")
                    )
                    best = min(options, key=lambda r: r["total_ms"])
                    # Retain the losing restoration order. A selected-only
                    # curve would conceal regressions below the crossover.
                    distributed = next(
                        (
                            r["total_ms"]
                            for r in options
                            if r["restore_mode"] == "distributed"
                        ),
                        None,
                    )
                    for policy, r in (("fixed", ref), ("selected", best)):
                        assert r["total_ms"] <= ref["total_ms"] + 1e-8
                        if p == 1:
                            assert isclose(r["total_ms"], one)
                        yield dict(
                            **r,
                            policy=policy,
                            distributed_ms=distributed,
                            one_ms=one,
                            speedup=one / r["total_ms"],
                            placement_saving_pct=100
                            * (1 - r["total_ms"] / ref["total_ms"]),
                        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    path = out_dir("gemm_system", parser.parse_args().out)
    write_csv(path / "matrix_scaling.csv", matrices())
    write_csv(path / "program_scaling.csv", programs())
