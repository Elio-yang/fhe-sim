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

# Deep, print-oriented palette (user preference), fixed order. Validated with the
# dataviz skill's checker (light mode): lightness band, chroma floor, CVD separation
# (worst adjacent dE 9.3) and normal-vision floor all pass; ochre is below 3:1
# contrast, so it always comes with labels or the CSV table.
NAVY, BRICK, TEAL, OCHRE, PLUM = "#2e4fa3", "#b5413a", "#168e7d", "#dba235", "#7a3e8f"
# All text is pure black (user preference); grid lines stay light.
TEXT, TEXT2, GRID, SURFACE = "#000000", "#000000", "#e4e3df", "#ffffff"
# Arial first (user preference). The server has no Arial, so matplotlib falls back to
# Nimbus Sans / Liberation Sans (metric-compatible). Put arial.ttf in $SIMFHE_FONT_DIR
# to use the real Arial.
FONTS = ["Arial", "Liberation Sans", "Nimbus Sans", "Helvetica", "DejaVu Sans"]
# Bars: thin black outline (user preference).
BAR_EDGE, BAR_LW = "#000000", 0.6
BAR = {"edgecolor": BAR_EDGE, "linewidth": BAR_LW}

COLL_COLOR = {"allgather": NAVY, "reducescatter": BRICK, "allreduce": TEAL}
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
    import os

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    font_dir = os.environ.get("SIMFHE_FONT_DIR")
    if font_dir:
        for f in fm.findSystemFonts(fontpaths=[font_dir]):
            fm.fontManager.addfont(f)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": FONTS,
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.titlepad": 3,
            "axes.labelsize": 8,
            "axes.labelpad": 2,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "legend.fontsize": 6.5,
            "legend.borderpad": 0.2,
            "legend.labelspacing": 0.25,
            "legend.handlelength": 1.4,
            "legend.handletextpad": 0.4,
            "legend.borderaxespad": 0.3,
            "axes.edgecolor": TEXT,
            "axes.labelcolor": TEXT,
            "axes.titlecolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "xtick.labelcolor": TEXT,
            "ytick.labelcolor": TEXT,
            "text.color": TEXT,
            "legend.labelcolor": TEXT,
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
            "savefig.pad_inches": 0.01,
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "hatch.linewidth": 0.6,
        }
    )
    return plt


def save_fig(fig, path):
    """Compact layout, then a vector PDF only (no PNG)."""
    fig.tight_layout(pad=0.1, w_pad=0.6, h_pad=0.3)
    fig.savefig(str(path) if str(path).endswith(".pdf") else f"{path}.pdf")
