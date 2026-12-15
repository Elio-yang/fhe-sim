"""Full-application phase decomposition for the Expanded eight-GPU baseline.

Run python -m experiments.app_phases after experiments.critical_path. The default
writes one row per top-level inventory scope to results/gemm_placement/phases.csv.
Use --check-chunks to write chunking.csv without rewriting phases.csv.

Times follow one binding predecessor chain through the entire application. Each
counterfactual is separately rescheduled, so a phase difference may include a
change in path. The sum of all phase differences equals the application saving.
Logical buffers and padding count all calls, including noncritical calls.
"""

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import replace

from experiments.common import RESULTS, out_dir, with_scale, write_csv
from experiments.critical_path import config
from experiments.switch_budget import budget_net
from simfhe import run
from simfhe.multigpu.events import CommEvent, ComputeEvent, HostCopyEvent
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.budget import SwitchBudget
from simfhe.netsim.scheduler import schedule
from simfhe.obs.metrics import critical_path
from simfhe.workloads import suite

APPS = ("llama_block", "bert", "resnet20")
COSTS = (
    "cp_compute_us",
    "cp_host_us",
    "cp_staging_us",
    "cp_startup_us",
    "cp_transfer_us",
)


def phase(app, scope):
    """Keep the original scope separately for alternative groupings."""
    if app == "resnet20":
        if scope.endswith("bootstrap"):
            return "Bootstrap"
        if scope.endswith("poly"):
            return "ReLU"
        if "conv" in scope:
            return "Convolution"
        return "Other"
    if scope in ("attention_softmax", "softmax"):
        return "Softmax"
    if "norm" in scope:
        return "Normalization"
    if scope.endswith("bootstrap"):
        return "Explicit bootstrap"
    if scope.startswith("ffn_") or scope == "gelu":
        return "Feed-forward"
    if scope.startswith("attention_") or scope in (
        "qkv_projection",
        "qk_transpose",
        "context_matmul",
        "o_projection",
    ):
        return "Attention products"
    return "Other"


def by_scope(res, repeat):
    out = defaultdict(float)
    for i in critical_path(res):
        scope = res.event(i).scope.split("/")[0]
        out[scope] += (res.end[i] - res.start[i]) * repeat
    assert math.isclose(sum(out.values()), repeat * res.makespan, rel_tol=1e-9)
    return out


def decompose(ref, chunks=8):
    app = ref["app"]
    repeat = suite.SUITE[app].repeat
    cfg = with_scale(config(8, float(ref["fixed_us"]), True), float(ref["scale"]))
    cp, net, gpu, sched = run.build(cfg)
    trace = Trace(cp)
    suite.build_app(trace, app, pipeline_chunks=chunks)
    res = schedule(trace, net, gpu, sched)
    path = set(critical_path(res))
    grouped = {}
    for e in trace.events:
        scope = e.scope.split("/")[0]
        if scope not in grouped:
            grouped[scope] = dict(
                app=app,
                phase=phase(app, scope),
                scope=scope,
                calls=0,
                cp_calls=0,
                payload_MiB=0.0,
                padding_MiB=0.0,
                sent_MiB=0.0,
                cp_payload_MiB=0.0,
                **dict.fromkeys(COSTS, 0.0),
            )
        row = grouped[scope]
        count = e.count * repeat
        if isinstance(e, CommEvent):
            t = res.timings[e.id]
            mb = count * e.buffer_bytes / 2**20
            row["calls"] += count
            row["payload_MiB"] += mb
            row["padding_MiB"] += mb * e.padding_fraction
            row["sent_MiB"] += count * t.wire_bytes / 2**20
            if e.id in path:
                row["cp_calls"] += count
                row["cp_payload_MiB"] += mb
                row["cp_staging_us"] += count * res.staging_us[e.id]
                row["cp_startup_us"] += count * t.latency_us
                row["cp_transfer_us"] += count * t.bandwidth_us
        elif e.id in path:
            assert isinstance(e, (ComputeEvent, HostCopyEvent))
            key = "cp_compute_us" if isinstance(e, ComputeEvent) else "cp_host_us"
            row[key] += (res.end[e.id] - res.start[e.id]) * repeat
    baseline = by_scope(res, repeat)
    for scope, row in grouped.items():
        row["total_us"] = sum(row[k] for k in COSTS)
        assert math.isclose(
            row["total_us"], baseline[scope], rel_tol=1e-9, abs_tol=1e-6
        )
    if chunks == 8:
        for field in (
            "total_us",
            "cp_staging_us",
            "cp_transfer_us",
            "cp_startup_us",
            "calls",
            "cp_calls",
            "payload_MiB",
            "sent_MiB",
        ):
            assert math.isclose(
                sum(row[field] for row in grouped.values()),
                float(ref[field]),
                rel_tol=1e-9,
            ), (app, field)
    alternatives = {"half_startup": replace(net, latency_scale=0.5)}
    alternatives["switch"] = budget_net(net, SwitchBudget(), "fallback")
    for variant, scenario in alternatives.items():
        after = by_scope(schedule(trace, scenario, gpu, sched), repeat)
        for scope, row in grouped.items():
            row[variant + "_saved_us"] = baseline[scope] - after[scope]
    return list(grouped.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-chunks", action="store_true")
    args = p.parse_args()
    with (RESULTS / "critical_path/comparisons.csv").open() as f:
        ref = {
            r["app"]: r
            for r in csv.DictReader(f)
            if r["mapping"] == "cerium"
            and r["protocols"] == "expanded"
            and r["P"] == "8"
            and r["variant"] == "base"
        }
    data = []
    for app in APPS:
        for chunks in (1, 4, 8, 16) if args.check_chunks else (8,):
            rows = decompose(ref[app], chunks)
            totals = {
                k: sum(r[k] for r in rows)
                for k in (
                    "calls",
                    "cp_calls",
                    "payload_MiB",
                    "sent_MiB",
                    "padding_MiB",
                    "total_us",
                    "half_startup_saved_us",
                    "switch_saved_us",
                )
            }
            for variant in ("half_startup", "switch"):
                totals[variant + "_saved_pct"] = (
                    100 * totals[variant + "_saved_us"] / totals["total_us"]
                )
            if args.check_chunks:
                data.append(dict(app=app, pipeline_chunks=chunks, **totals))
            else:
                data.extend(rows)
            print(
                app,
                chunks,
                totals,
                "half startup saving (%)",
                100 * totals["half_startup_saved_us"] / totals["total_us"],
                flush=True,
            )
    filename = "chunking.csv" if args.check_chunks else "phases.csv"
    write_csv(out_dir("gemm_placement") / filename, data)


if __name__ == "__main__":
    main()
