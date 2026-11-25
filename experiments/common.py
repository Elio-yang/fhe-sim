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


def gpu_dict(cfg: dict) -> dict:
    g = cfg["system"]["gpu"]
    return {"preset": g} if isinstance(g, str) else dict(g)


def with_gpu(cfg: dict, force: bool = False, **over) -> dict:
    """Copy of cfg with GPU-model fields set. Explicit keys already in cfg win,
    unless force=True (then the given fields win)."""
    cfg = copy.deepcopy(cfg)
    g = gpu_dict(cfg)
    cfg["system"]["gpu"] = {**g, **over} if force else {**over, **g}
    return cfg


def with_scale(cfg: dict, s: float) -> dict:
    """Apply the calibration scale s: ops_eff and hbm_bw_eff are multiplied by s, so
    every event's work term is divided by s exactly (the fixed term is not)."""
    cfg = copy.deepcopy(cfg)
    g = gpu_dict(cfg)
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


def scale_for(cfg1: dict, target_ms: float = CERIUM_B200_MS[1]) -> float:
    """Scale s so the 1-GPU bootstrap of cfg1 takes target_ms.

    At P = 1 every event runs back to back on one GPU, so T1(s) = F + W / s with F the
    fixed and W the work time at s = 1; solved in closed form from one run.
    """
    res, tr = bootstrap_run(cfg1)
    if len(res.gpus) != 1:
        raise ValueError("scale_for needs a 1-GPU config")
    gpu = res.gpu
    F = sum(gpu.fixed_us(e) for e in tr.compute_events) / 1000
    W = sum(gpu.work_us(e) for e in tr.compute_events) / 1000
    if abs(F + W - res.makespan / 1000) > 1e-6 * (F + W):
        raise AssertionError("P = 1 run is not a back-to-back chain")
    if target_ms <= F:
        raise ValueError(f"fixed time {F:.2f} ms exceeds the target {target_ms} ms")
    return W / (target_ms - F)


def predict(cfg_fn, Ps=(1, 2, 4, 8), target_ms=CERIUM_B200_MS[1], **workload):
    """Calibrate on P = 1, then predict. cfg_fn(P) gives the uncalibrated config.
    Returns ({P: ms}, s)."""
    s = scale_for(cfg_fn(1), target_ms)
    out = {}
    for P in Ps:
        out[P] = bootstrap_run(with_scale(cfg_fn(P), s), **workload)[0].makespan / 1000
    return out, s


def fit_param(cfg_fn, lo, hi, P_fit, target=CERIUM_B200_MS, iters=40):
    """theta in [lo, hi] such that, with s calibrated on P = 1, the prediction at
    P_fit equals the published time. cfg_fn(P, theta); prediction assumed to grow
    with theta (true for every mechanism we fit). Returns (theta, s)."""

    def err(theta):
        pred, s = predict(lambda P: cfg_fn(P, theta), (P_fit,), target[1])
        return pred[P_fit] - target[P_fit], s

    e_lo, _ = err(lo)
    e_hi, _ = err(hi)
    if e_lo > 0 or e_hi < 0:
        raise ValueError(f"no root in [{lo}, {hi}]: errors {e_lo:.3f}, {e_hi:.3f}")
    for _ in range(iters):
        mid = (lo + hi) / 2
        e, _ = err(mid)
        lo, hi = (mid, hi) if e < 0 else (lo, mid)
    theta = (lo + hi) / 2
    return theta, err(theta)[1]


# The C0 calibration lives in the GPU presets "<gpu>_cerium" (simfhe/multigpu/
# gpu_model.py: CERIUM_KERNEL_FIXED_US, CERIUM_SCALE), which every baseline config
# uses, so the CLI and the experiments share one source of truth.
from simfhe.multigpu.gpu_model import CERIUM_KERNEL_FIXED_US, CERIUM_SCALE  # noqa: E402


def calibration_scale() -> float:
    return CERIUM_SCALE


def calibrated(cfg: dict) -> dict:
    """cfg on a C0-calibrated GPU preset: a raw preset name ("b200") is mapped to its
    "_cerium" version; other GPU fields in cfg are kept."""
    cfg = copy.deepcopy(cfg)
    g = gpu_dict(cfg)
    preset = g.get("preset", "b200")
    if not preset.endswith("_cerium"):
        g["preset"] = preset + "_cerium"
    cfg["system"]["gpu"] = g
    return cfg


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
        "calibration": {
            "gpu_preset": "<gpu>_cerium",
            "kernel_fixed_us": CERIUM_KERNEL_FIXED_US,
            "scale": CERIUM_SCALE,
            "fit_on_ms": {1: CERIUM_B200_MS[1], 8: CERIUM_B200_MS[8]},
        },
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
            "legend.fontsize": 7,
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
    if os.environ.get("SIMFHE_TALK") == "1":
        _talk_mode(plt)
    return plt


# Slide mode (experiments/talk.py): SIMFHE_TALK=1 scales every font by TALK_FONT
# (the papers' 6.5-8 pt become 13-16 pt) and lines / markers by TALK_LINE, and
# save_fig makes the figure 16:9 at TALK_FONT times its width.
TALK_FONT = 2.2
TALK_LINE = 1.6


def _talk_mode(plt):
    import matplotlib.legend as mlegend
    import matplotlib.lines as mlines
    import matplotlib.patches as mpatches
    import matplotlib.text as mtext

    rc = plt.rcParams
    for k in ("font.size", "legend.fontsize"):
        rc[k] = rc[k] * TALK_FONT
    rc["hatch.linewidth"] = rc["hatch.linewidth"] * TALK_LINE
    rc["grid.linewidth"] = rc["grid.linewidth"] * TALK_LINE
    if getattr(mtext.Text, "_simfhe_talk", False):
        return

    def scaled(orig, k):
        def f(self, v, *a, **kw):
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                v = v * k
            return orig(self, v, *a, **kw)

        return f

    # explicit sizes (fontsize=7, rc-derived tick / axis label sizes) go through
    # set_fontsize; default-sized text uses the scaled rc font.size
    mtext.Text.set_fontsize = scaled(mtext.Text.set_fontsize, TALK_FONT)
    mlines.Line2D.set_linewidth = scaled(mlines.Line2D.set_linewidth, TALK_LINE)
    mlines.Line2D.set_markersize = scaled(mlines.Line2D.set_markersize, TALK_LINE)
    mpatches.Patch.set_linewidth = scaled(mpatches.Patch.set_linewidth, TALK_LINE)
    init = mlegend.Legend.__init__

    def legend_init(self, *a, **kw):
        fs = kw.get("fontsize")
        if isinstance(fs, (int, float)):
            kw["fontsize"] = fs * TALK_FONT
        return init(self, *a, **kw)

    mlegend.Legend.__init__ = legend_init
    mtext.Text._simfhe_talk = True


def save_fig(fig, path, rect=None):
    """Compact layout, then a vector PDF only (no PNG). ``rect`` reserves figure
    space (e.g. a figure-level legend row on top: rect=(0, 0, 1, 0.88))."""
    import os

    kw = {"rect": rect} if rect is not None else {}
    if os.environ.get("SIMFHE_TALK") == "1":  # a 16:9 slide figure
        w = fig.get_size_inches()[0] * TALK_FONT
        fig.set_size_inches(w, w * 9 / 16)
    fig.tight_layout(pad=0.1, w_pad=0.6, h_pad=0.3, **kw)
    fig.savefig(str(path) if str(path).endswith(".pdf") else f"{path}.pdf")


# -- single-column figures (default layout) ------------------------------------------------

COL_W = 3.33  # acmart column width, inches


def fig_col(height=1.8):
    """One single-column figure (3.33 in wide), one axes, no title."""
    plt = plt_style()
    fig, ax = plt.subplots(figsize=(COL_W, height))
    return plt, fig, ax


def legend_top(ax, ncol, handles=None, labels=None, **kw):
    """One legend row above the axes, spanning its width (never over the data)."""
    args = (handles, labels) if handles is not None else ()
    return ax.legend(
        *args,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01, 1.0, 0.1),
        mode="expand",
        ncol=ncol,
        borderaxespad=0.0,
        handlelength=1.5,
        columnspacing=0.8,
        **kw,
    )


def num(r, key, default=0.0):
    """Float from a row read back from CSV (strings) or built in memory."""
    v = r.get(key, default)
    if v in ("", None):
        return default
    return float(v)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))
