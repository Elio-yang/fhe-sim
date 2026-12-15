"""Separate switch service, startup and compaction on the same four GPU graphs.

Times are in microseconds. All comparisons use the Expanded eight-GPU fit.
The default output is results/switch_budget/controls.csv. The reference path
and the replacement both permit per-call ring fallback.
"""

import argparse
import csv
from dataclasses import replace
from math import isclose

from experiments.common import RESULTS, out_dir, with_scale, write_csv
from experiments.critical_path import config
from experiments.switch_budget import budget_net
from simfhe import run
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.budget import SwitchBudget
from simfhe.netsim.scheduler import schedule
from simfhe.workloads import suite

WORKLOADS = ("bootstrap", "resnet20", "bert", "llama_block")


def policies(base):
    yield "nvls", 25, base
    yield "nvls", 3, replace(base, nvls_startup_us=3.0)
    for startup in (25, 3):
        hardware = SwitchBudget(call_us=float(startup))
        fabric = budget_net(base, hardware, "fallback")
        yield "replacement", startup, fabric
        yield (
            "without_compaction",
            startup,
            replace(fabric, switch=replace(fabric.switch, F4=False)),
        )
        yield "multicast_only", startup, budget_net(base, hardware, "multicast")


def evaluate(app, reference):
    cfg = with_scale(
        config(8, float(reference["fixed_us"]), True), float(reference["scale"])
    )
    params, network, gpu, scheduling = run.build(cfg)
    trace = Trace(params)
    suite.build_app(trace, app)
    repeat = suite.SUITE[app].repeat
    original_us = float(reference["total_us"])
    for service, startup, policy in policies(network):
        result = schedule(trace, policy, gpu, scheduling)
        elapsed = result.makespan * repeat
        if service == "nvls" and startup == 25 and not isclose(elapsed, original_us):
            raise ValueError(f"Baseline mismatch for {app}")
        calls = {"ring": 0, "switch_multicast": 0, "switch_reduce": 0}
        for event, timing in result.timings.items():
            calls[timing.algorithm] += repeat * result.event(event).count
        yield dict(
            app=app,
            service=service,
            startup_us=startup,
            total_us=elapsed,
            baseline_us=original_us,
            saving_pct=100 * (1 - elapsed / original_us),
            **calls,
        )


def rows():
    with (RESULTS / "critical_path/comparisons.csv").open(newline="") as fp:
        reference = {
            r["app"]: r
            for r in csv.DictReader(fp)
            if r["variant"] == "base"
            and r["protocols"] == "expanded"
            and r["mapping"] == "cerium"
            and r["P"] == "8"
        }
    for app in WORKLOADS:
        yield from evaluate(app, reference[app])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", help="Directory for controls.csv")
    write_csv(out_dir("switch_budget", cli.parse_args().out) / "controls.csv", rows())
