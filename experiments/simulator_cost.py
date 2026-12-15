"""Wall time for the eight-GPU Expanded model, using one Python process.

Run `python -m experiments.simulator_cost` after experiments.critical_path.
Each trial builds a fresh event graph, schedules it with the original network,
then schedules the same graph with half the startup cost. Each pass includes
in-memory logging. Configuration, fit loading, checks, and CSV I/O are untimed.
For Llama only one representative block is built and scheduled; the predicted
inference time is scaled by the block count, never the measured wall time.
"""

import csv
import math
import platform
from dataclasses import replace
from statistics import median
from time import perf_counter

from experiments.common import RESULTS, with_scale, write_csv
from experiments.critical_path import config
from simfhe import run
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.scheduler import schedule
from simfhe.workloads import suite

APPS = ("bootstrap", "resnet20", "bert", "llama_block")
TRIALS = 5


def benchmark(name, refs):
    fit = refs[name, "base"]
    cp, net, gpu, sched = run.build(
        with_scale(config(8, float(fit["fixed_us"]), True), float(fit["scale"]))
    )
    faster = replace(net, latency_scale=0.5)
    repeat = suite.SUITE[name].repeat

    def trial():
        start = perf_counter()
        trace = Trace(cp)
        suite.build_app(trace, name)
        built = perf_counter()
        original = schedule(trace, net, gpu, sched)
        scheduled = perf_counter()
        repriced = schedule(trace, faster, gpu, sched)
        done = perf_counter()

        nodes = len(trace.events)
        events = sum(e.count for e in trace.events)
        calls = sum(e.count for e in trace.comm_events)
        for variant, res in (("base", original), ("startup/2", repriced)):
            ref = refs[name, variant]
            expected = float(ref["total_us"])
            if not math.isclose(res.makespan * repeat, expected, rel_tol=1e-9):
                raise AssertionError(f"{name} {variant} did not match {expected} us")
            if int(ref["repeat"]) != repeat or int(ref["calls"]) != calls * repeat:
                raise AssertionError(f"{name} multiplicities disagree with {variant}")
        return dict(
            nodes=nodes,
            events=events,
            calls=calls,
            full_model_us=original.makespan * repeat,
            half_startup_full_model_us=repriced.makespan * repeat,
        ), (built - start, scheduled - built, done - scheduled)

    counts, _ = trial()
    samples = []
    for _ in range(TRIALS):
        actual, times = trial()
        if actual != counts:
            raise AssertionError(f"{name} simulation changed between trials")
        samples.append(times)
    build, base, half = (1000 * median(column) for column in zip(*samples))
    return dict(
        app=name,
        P=8,
        protocols="expanded",
        repeat=repeat,
        **counts,
        warmups=1,
        trials=TRIALS,
        build_median_ms=round(build, 4),
        schedule_median_ms=round(base, 4),
        reprice_median_ms=round(half, 4),
        platform=f"{platform.system()} {platform.release()} {platform.machine()}",
        python=f"{platform.python_implementation()} {platform.python_version()}",
    )


def main():
    with (RESULTS / "critical_path/comparisons.csv").open() as f:
        refs = {
            (r["app"], r["variant"]): r
            for r in csv.DictReader(f)
            if r["P"] == "8"
            and r["protocols"] == "expanded"
            and r["mapping"] == "cerium"
        }
    rows = []
    for app in APPS:
        row = benchmark(app, refs)
        print(row, flush=True)
        rows.append(row)
    output = RESULTS / "gemm_placement"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "runtime.csv", rows)


if __name__ == "__main__":
    main()
