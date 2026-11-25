"""Shared helpers for the A7 experiments: baselines, calibration, outputs, plot style.

Calibration (E3, PLAN 4.4): one scale factor s multiplies both GpuModel.ops_eff and
GpuModel.hbm_bw_eff so that the 1-GPU B200 bootstrap under the "Cerium as
implemented" baseline takes 14.5 ms (Cerium Table 1). Everything at P > 1 is then a
prediction. Launch overhead is not scaled.
"""

import copy
import csv
import dataclasses
import json
import sys
from functools import lru_cache
from pathlib import Path

from simfhe import run
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.scheduler import schedule
from simfhe.obs.export import git_hash
from simfhe.workloads.bootstrap_cerium import bootstrap

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

CERIUM_B200_MS = {1: 14.5, 2: 9.9, 4: 8.2, 8: 7.5}  # Cerium Table 1
CERIUM_H100_MS = {1: 19.5, 2: 13.7, 4: 10.6, 8: 9.7}
CERIUM_A100_MS = {1: 34.2, 2: 22.5, 4: 17.9, 8: 16.5}

# Reference palette (dataviz skill, light mode), fixed order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
)
TEXT, TEXT2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
COLL_COLOR = {"allgather": BLUE, "reducescatter": ORANGE, "allreduce": AQUA}
COLL_LABEL = {
    "allgather": "AllGather",
    "reducescatter": "ReduceScatter",
    "allreduce": "AllReduce",
}


def baseline(name="cerium_as_implemented", **sets) -> dict:
    """A merged config for a named baseline, with dotted-key overrides."""
    cfg = run.deep_merge(run.load_config(None, []), run.load_baseline(name))
    for k, v in sets.items():
        run.set_dotted(cfg, k.replace("__", "."), v)
    return cfg


def with_scale(cfg: dict, s: float) -> dict:
    """Apply the calibration scale s to the config's GPU model."""
    cfg = copy.deepcopy(cfg)
    g = cfg["system"]["gpu"]
    g = {"preset": g} if isinstance(g, str) else dict(g)
    from simfhe.multigpu.gpu_model import gpu_model

    over = {k: v for k, v in g.items() if k != "preset"}
    base = gpu_model(g.get("preset", "b200"), **over)
    g["ops_eff"] = base.ops_eff * s
    g["hbm_bw_eff"] = base.hbm_bw_eff * s
    cfg["system"]["gpu"] = g
    return cfg


def bootstrap_run(cfg: dict, **workload):
    """Schedule one bootstrap for cfg; returns (ScheduleResult, trace)."""
    cp, net, gpu, sched = run.build(cfg)
    tr = Trace(cp)
    bootstrap(tr, **workload)
    return schedule(tr, net, gpu, sched), tr


@lru_cache(maxsize=None)
def calibration_scale(target_ms: float = CERIUM_B200_MS[1]) -> float:
    """s such that the 1-GPU bootstrap (Cerium as implemented, B200) = target."""
    cfg = baseline(**{"system.gpus": 1})

    def ms(s):
        return bootstrap_run(with_scale(cfg, s))[0].makespan / 1000

    lo, hi = 0.05, 20.0
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        if ms(mid) > target_ms:
            lo = mid
        else:
            hi = mid
    return (lo * hi) ** 0.5


def calibrated(cfg: dict) -> dict:
    return with_scale(cfg, calibration_scale())


# -- outputs ------------------------------------------------------------------------------


def out_dir(name: str, out=None) -> Path:
    d = Path(out) if out else RESULTS / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_csv(path, rows):
    rows = list(rows)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_meta(d: Path, name: str, config: dict, summary: dict, argv=None):
    """config.json (with git hash and calibration), summary.json, command.txt."""
    argv = sys.argv[1:] if argv is None else argv
    command = f"python -m experiments.{name} " + " ".join(argv)
    cfg = {
        "experiment": name,
        "git": git_hash(),
        "calibration_scale": calibration_scale(),
        "calibration_target_ms": CERIUM_B200_MS[1],
        "command": command.strip(),
        **config,
    }
    (d / "config.json").write_text(json.dumps(cfg, indent=2, default=_jsonable) + "\n")
    (d / "summary.json").write_text(
        json.dumps({"experiment": name, **summary}, indent=2, default=_jsonable) + "\n"
    )
    (d / "command.txt").write_text(command.strip() + "\n")


def _jsonable(o):
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o)
    return str(o)


# -- plot style -------------------------------------------------------------------------------


def plt_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.edgecolor": TEXT2,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "text.color": TEXT,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.5,
            "lines.markersize": 4.5,
            "legend.frameon": False,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "hatch.linewidth": 0.6,
        }
    )
    return plt
