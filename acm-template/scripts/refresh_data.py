"""Refresh the portable plot inputs from a simulator checkout, with no source edits."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile
import sys

PAPER = Path(__file__).resolve().parents[1]
DEST = PAPER / "figures/data"
FILES = (
    "c_validation/validation",
    "critical_path/comparisons",
    "e2_bootstrap_traffic/phase_bytes",
    "gemm_placement/exchange",
    "gemm_placement/grid",
    "gemm_placement/overlap",
    "gemm_placement/phases",
    "gemm_system/best",
    "gemm_system/cluster",
    "gemm_system/matrix_scaling",
    "gemm_system/memory",
    "gemm_system/plans",
    "gemm_system/program_scaling",
    "gemm_system/slots",
    "switch_budget/budgets",
)


def intervals(row):
    from experiments.common import bootstrap_run, with_scale
    from experiments.critical_path import config
    from simfhe.obs.metrics import critical_path

    cfg = config(8, float(row["fixed_us"]), row["protocols"] == "expanded")
    res, tr = bootstrap_run(with_scale(cfg, float(row["scale"])))
    calls = tr.comm_events[:4]
    assert all(e.P == 8 and e.collective.value == "allgather" for e in calls)
    assert [e.buffer_bytes / 2**20 for e in calls] == [2, 4, 4, 14]
    path = critical_path(res)
    assert [i for i in path if i in res.timings][:4] == [e.id for e in calls]
    assert all(
        i in res.timings or hasattr(res.event(i), "mults")
        for i in path[: path.index(calls[-1].id)]
    )
    segments = []
    labels = []
    end = 0.0
    for e in calls:
        t = res.timings[e.id]
        begin = res.start[e.id]
        # Combine all contiguous GPU work, including the fixed launch terms.
        segments.append((end, begin - end, "GPU kernels"))
        # Follow the scheduler's display convention for the two staging copies.
        half = res.staging_us[e.id] / 2
        pos = begin
        for key, dur in (
            ("Staging", half),
            ("Startup", t.latency_us),
            ("Transfer", t.bandwidth_us),
            ("Staging", half),
        ):
            segments.append((pos, dur, key))
            pos += dur
        end = res.end[e.id]
        assert abs(pos - end) < 1e-6
        protocol = "NVLS" if t.algorithm == "switch_multicast" else t.protocol.upper()
        labels.append(((begin + end) / 2, protocol))
    return segments, labels, end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-root", type=Path, default=PAPER.parent)
    parser.add_argument(
        "--results", type=Path, help="Read a regenerated results directory"
    )
    parser.add_argument(
        "--dest", type=Path, default=DEST, help="Write an isolated set of plot inputs"
    )
    args = parser.parse_args()
    dest = args.dest.resolve()
    root = args.sim_root.resolve()
    results = (args.results or root / "results").resolve()
    inputs = [Path(s + ".csv") for s in FILES]
    for file in inputs:
        if not (results / file).is_file():
            parser.error(f"Missing experiment output {results / file}")
    sys.path.insert(0, str(root))
    with (results / "critical_path/comparisons.csv").open() as f:
        fits = {
            r["protocols"]: r
            for r in csv.DictReader(f)
            if r["app"] == "bootstrap"
            and r["P"] == "8"
            and r["variant"] == "base"
            and r["mapping"] == "cerium"
        }
    traces = {}
    for profile in ("simple", "expanded"):
        segments, labels, end = intervals(fits[profile])
        traces[profile] = {"segments": segments, "labels": labels, "end_us": end}
    for file in inputs:
        (dest / file).parent.mkdir(parents=True, exist_ok=True)
        copyfile(results / file, dest / file)
    (dest / "bootstrap_timeline.json").write_text(json.dumps(traces, indent=2) + "\n")
    print(f"Updated {len(inputs)} CSVs and both timeline traces in {dest}")


if __name__ == "__main__":
    main()
