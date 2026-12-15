"""Recompute and check the CS 6457 paper's simulation results on a CPU.

Run from any directory with python /path/to/scripts/reproduce.py [--full].
The bundled compiler extract is a fixed input. The supplied results are
read-only references, and a full run fits the protocol models from scratch.
"""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results"
if __name__ == "__main__":
    # An unpacked checkout works without an editable install.
    sys.path.insert(0, str(ROOT))
REL_TOL, ABS_TOL = 1e-8, 1e-7
EXTRACT = Path("e4_cerium_groundtruth/cerium_collectives.json")
# Each tuple identifies a module, output subdirectory and regenerated CSVs.
JOBS = [
    ("critical_path", "critical_path", "signatures comparisons"),
    ("protocol_probes", "critical_path", "probes channels"),
    ("server_capacity", "critical_path", "capacity"),
    ("switch_budget", "switch_budget", "matrix budgets packets"),
    ("gemm_placement", "gemm_placement", "exchange blocking"),
    ("gemm_overlap", "gemm_placement", "overlap"),
    ("matrix_grid", "gemm_placement", "grid"),
    ("gemm_system", "gemm_system", "plans best links sensitivity"),
    ("scaling_policies", "gemm_system", "matrix_scaling program_scaling"),
    ("matrix_capacity", "gemm_system", "memory cluster"),
    ("switch_service", "gemm_system", "service"),
    ("finite_slots", "gemm_system", "slots"),
    ("app_phases", "gemm_placement", "phases"),
    ("app_phases --check-chunks", "gemm_placement", "chunking"),
    ("simulator_cost", "gemm_placement", "runtime"),
    ("offload_controls", "switch_budget", "controls"),
]
HOST_FIELDS = {
    "platform",
    "python",
    "build_median_ms",
    "schedule_median_ms",
    "reprice_median_ms",
}


def compare(expected, actual, ignore=()):
    """Check schema, ordered rows, exact discrete fields and numeric tolerances."""
    with expected.open(newline="") as a, actual.open(newline="") as b:
        left, right = csv.DictReader(a), csv.DictReader(b)
        if not left.fieldnames or left.fieldnames != right.fieldnames:
            raise ValueError(f"{actual}: column names differ from {expected}")
        rows, refs = list(right), list(left)
    if not refs or len(rows) != len(refs):
        raise ValueError(f"{actual}: expected {len(refs)} rows, got {len(rows)}")
    for line, (ref, row) in enumerate(zip(refs, rows), 2):
        for key, value in row.items():
            if key is None or value is None or ref.get(key) is None:
                raise ValueError(f"{actual}:{line}: malformed row")
            if key in ignore:
                if not value or (
                    key.endswith("_ms") and not 0 < float(value) < math.inf
                ):
                    raise ValueError(f"{actual}:{line} invalid host measurement {key}")
                continue
            if value == ref[key]:
                continue
            # A one-count error is meaningful even in billion-word allocations.
            if value.lstrip("-").isdigit() and ref[key].lstrip("-").isdigit():
                raise ValueError(
                    f"{actual}:{line} {key}: expected {ref[key]}, got {value}"
                )
            try:
                if math.isclose(
                    float(value), float(ref[key]), rel_tol=REL_TOL, abs_tol=ABS_TOL
                ):
                    continue
            except ValueError:
                pass
            raise ValueError(f"{actual}:{line} {key}: expected {ref[key]}, got {value}")
    return len(rows)


def reference(path, **where):
    """Require one reference row, never an arbitrary first match."""
    with (REFERENCE / path).open(newline="") as f:
        matches = [
            row
            for row in csv.DictReader(f)
            if all(row[key] == str(value) for key, value in where.items())
        ]
    if len(matches) != 1:
        raise ValueError(f"{path}: expected one row for {where}, got {len(matches)}")
    return matches[0]


def smoke(out, summary):
    """Replay real cases with supplied model rates, no input fitting required."""
    from experiments.common import bootstrap_run, with_scale, write_csv
    from experiments.critical_path import compare_rank_sequences, config, variants
    from experiments.gemm_system import plans, winners
    from experiments.switch_budget import budget_net
    from simfhe.netsim.budget import SwitchBudget
    from simfhe.netsim.packet import SwitchHW, run_collective
    from simfhe.netsim.scheduler import schedule

    rows = []

    def check(name, actual, expected, unit):
        expected = float(expected)
        if not math.isclose(actual, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL):
            raise ValueError(f"{name}: expected {expected} {unit}, got {actual}")
        print(f"  {name}: {actual:.6g} {unit}")
        rows.append(dict(check=name, actual=actual, reference=expected, unit=unit))

    print("Replaying eight-GPU simulations on the CPU with saved calibration.")
    for protocol in ("simple", "expanded"):
        args = dict(app="bootstrap", mapping="cerium", P=8, protocols=protocol)
        fit = reference("critical_path/comparisons.csv", variant="base", **args)
        cfg = config(8, float(fit["fixed_us"]), protocol == "expanded")
        res, trace = bootstrap_run(with_scale(cfg, float(fit["scale"])))
        ring = schedule(trace, dict(variants(res.net))["ring"], res.gpu, res.config)
        ref = reference("critical_path/comparisons.csv", variant="ring", **args)
        check(f"{protocol.title()} bootstrap", res.makespan, fit["total_us"], "us")
        check(
            f"{protocol.title()} penalty without NVLS",
            100 * (ring.makespan / res.makespan - 1),
            -float(ref["saving_pct"]),
            "%",
        )
    # Reuse the Expanded graph for the replacement switch and compiler checks.
    sig = out / "signatures.csv"
    signatures = list(compare_rank_sequences(trace))
    if len(signatures) != 8 or not all(row["exact"] for row in signatures):
        raise ValueError("compiler call sequences differ from the model")
    write_csv(sig, signatures)
    summary["tables"]["signatures.csv"] = compare(
        REFERENCE / "critical_path/signatures.csv", sig
    )
    print(
        f"  Compiler match: {sum(r['matches'] for r in signatures)} descriptors across eight ranks"
    )
    sw = budget_net(res.net, SwitchBudget(), "fallback")
    replay = schedule(trace, sw, res.gpu, res.config)
    ref = reference(
        "switch_budget/budgets.csv",
        protocols="expanded",
        knob="reference",
        policy="fallback",
    )
    check("Modeled switch", replay.makespan, ref["time_us"], "us")
    check(
        "Bootstrap time saved",
        100 * (1 - replay.makespan / res.makespan),
        ref["saving_pct"],
        "%",
    )

    for width in (128, 8192):
        _, paired, coeff = winners(list(plans(False, width, 8)))
        for plan in (paired, coeff):
            ref = reference(
                "gemm_system/best.csv",
                layout=plan["layout"],
                product="ptct",
                tokens=width,
                gpus=8,
            )
            check(
                f"PT x CT {width} columns ({plan['layout']})",
                plan["total_ms"],
                ref["total_ms"],
                "ms",
            )
    cases = {
        p["restore_mode"]: p for p in plans(True, 8192, 8) if p["layout"] == "coeff"
    }
    for mode in ("local", "distributed"):
        plan = cases[mode]
        ref = reference(
            "gemm_system/plans.csv",
            product="ctct",
            tokens=8192,
            gpus=8,
            layout="coeff",
            restore_mode=mode,
        )
        check(f"CT x CT {mode} restoration", plan["total_ms"], ref["total_ms"], "ms")
        check(f"CT x CT {mode} traffic", plan["sent_MiB"], ref["sent_MiB"], "MiB/GPU")

    # Exercise the packet engine on the small multicast instead of the
    # much longer 688,128-frame reduction sweep.
    hw = SwitchHW(mtu_bytes=4096, input_buffer_bytes=2**20, port_buffer_bytes=2**20)
    replay = run_collective("switch_multicast", 8, 14 * 2**20, hw)
    ref = reference(
        "switch_budget/packets.csv", alg="switch_multicast", knob="window", value=1024
    )
    check("Multicast packets", replay.packets, ref["packets"], "frames")
    check("14 MiB multicast", replay.time_us, ref["packet_us"], "us")
    write_csv(out / "smoke.csv", rows)
    summary["tables"]["smoke.csv"] = len(rows)


def supporting_tables(out, summary):
    """Rebuild external validation and phase inputs without invoking a plotter."""
    from experiments import (
        c_validation,
        e2_bootstrap_traffic,
        e4_cerium_groundtruth as compiler,
    )
    from experiments.common import write_csv

    def verify(path, rows):
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        write_csv(target, rows)
        summary["tables"][path] = compare(REFERENCE / path, target)

    extract = json.loads((out / EXTRACT).read_text())
    boot, trace = compiler.bootstrap_rows(extract)
    verify("e4_cerium_groundtruth/bootstrap_by_type.csv", boot)
    verify(
        "e4_cerium_groundtruth/bootstrap_sequence.csv",
        compiler.sequence_rows(extract, trace),
    )
    verify("e4_cerium_groundtruth/llama_by_function.csv", compiler.llama_rows(extract))
    _, _, messages, _ = e2_bootstrap_traffic.collect()
    verify(
        "e2_bootstrap_traffic/phase_bytes.csv",
        e2_bootstrap_traffic.phase_rows(messages),
    )
    verify("c_validation/validation.csv", c_validation.validation_rows())


def full(out, workers, summary):
    (out / EXTRACT).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REFERENCE / EXTRACT, out / EXTRACT)
    (out / "logs").mkdir(exist_ok=True)
    env = dict(os.environ, SIMFHE_RESULTS_DIR=str(out), PYTHONHASHSEED="0")
    print(
        "Checking compiler inventories, phase traffic and application validation ...",
        flush=True,
    )
    start = time.perf_counter()
    supporting_tables(out, summary)
    summary["jobs"]["validation"] = round(time.perf_counter() - start, 3)
    for job, folder, tables in JOBS:
        start = time.perf_counter()
        module, *options = job.split()
        command = [sys.executable, "-m", f"experiments.{module}", *options]
        if job == "finite_slots":
            command += ["--workers", str(workers)]
        log = out / "logs" / (job.replace(" --", "-") + ".log")
        print(f"Running {job} ...", flush=True)
        with log.open("w") as f:
            run = subprocess.run(
                command, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT
            )
        if run.returncode:
            raise RuntimeError(f"{job} failed, see {log}")
        for stem in tables.split():
            path = f"{folder}/{stem}.csv"
            summary["tables"][path] = compare(
                REFERENCE / path, out / path, HOST_FIELDS if stem == "runtime" else ()
            )
        elapsed = time.perf_counter() - start
        summary["jobs"][job] = round(elapsed, 3)
        print(f"  matched {tables} ({elapsed:.2f}s)", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="rerun the complete simulation sweeps"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="workers for finite packet replay (default 2)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="write outputs here (default build/smoke or build/full)",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    mode = "full" if args.full else "smoke"
    out = (args.out or ROOT / "build" / mode).resolve()
    if out == REFERENCE or REFERENCE in out.parents or out in REFERENCE.parents:
        parser.error("select an output directory separate from results/")
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    summary = {"mode": mode, "tables": {}, "jobs": {}}
    # Mark incomplete runs immediately, including interruption before the first table.
    report = out / "summary.json"
    report.write_text(json.dumps({"mode": mode, "status": "running"}) + "\n")
    try:
        if args.full:
            full(out, args.workers, summary)
        else:
            smoke(out, summary)
        summary["status"] = "pass"
    except (
        ValueError,
        OSError,
        RuntimeError,
        AssertionError,
        KeyError,
        ImportError,
    ) as error:
        summary.update(status="fail", error=str(error))
        print(f"FAIL: {error}", file=sys.stderr)
    summary["elapsed_s"] = round(time.perf_counter() - start, 3)
    summary["checked_rows"] = sum(summary["tables"].values())
    if args.full:
        summary["workers"] = args.workers
        summary["host_dependent_fields"] = sorted(HOST_FIELDS)
        print(
            f"  {len(summary['tables'])} tables, {summary['checked_rows']} rows compared"
        )

    report.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{summary['status'].upper()} ({summary['elapsed_s']}s)  {report}")
    return int(summary["status"] != "pass")


if __name__ == "__main__":
    sys.exit(main())
