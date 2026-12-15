"""Plot the first four bootstrap gathers by replaying both fitted protocols."""

import csv
import json

from scripts.plots import OUT, RESULTS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

COLORS = {
    "GPU kernels": "#2b5590",
    "Staging": "#dce1e6",
    "Startup": "#e15a4f",
    "Transfer": "#2a9d8f",
}
INK = "#192834"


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
    with (RESULTS / "critical_path/comparisons.csv").open() as f:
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
    (OUT / "bootstrap_timeline.json").write_text(json.dumps(traces, indent=2) + "\n")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7.4,
            "pdf.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig, ax = plt.subplots(figsize=(3.30, 1.36))
    fig.subplots_adjust(left=0.167, right=0.982, top=0.78, bottom=0.295)
    for y, p in ((1, "simple"), (0, "expanded")):
        trace = traces[p]
        segments, labels, end = trace["segments"], trace["labels"], trace["end_us"]
        print(p, f"{end:.3f} us", labels)
        for start, width, key in segments:
            ax.barh(
                y,
                width,
                height=0.4,
                left=start,
                color=COLORS[key],
                edgecolor="black",
                linewidth=0.38,
                zorder=3,
            )
        for x, label in labels:
            ax.text(
                x,
                y + 0.265,
                label,
                ha="center",
                va="bottom",
                fontsize=7.1,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.15},
            )
    ax.set(
        yticks=[1, 0],
        yticklabels=["Simple", "Expanded"],
        ylim=(-0.49, 1.7),
        xlim=(0, 260),
        xticks=range(0, 251, 50),
        xlabel="Time from bootstrap start (µs)",
    )
    ax.xaxis.labelpad = 2.2
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", length=2.3, width=0.55, pad=2.2)
    ax.grid(axis="x", color="#ccd4db", linewidth=0.45, zorder=0)
    for key in ("top", "left", "right"):
        ax.spines[key].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.55)
    ax.spines["bottom"].set_color("black")
    fig.legend(
        handles=[
            Patch(facecolor=c, edgecolor="black", linewidth=0.38, label=k)
            for k, c in COLORS.items()
        ],
        loc="upper center",
        ncol=4,
        frameon=False,
        borderaxespad=0.15,
        columnspacing=1.06,
        handlelength=1.20,
        handletextpad=0.35,
    )
    fig.savefig(OUT / "trace.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
