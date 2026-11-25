"""Sweeps: many runs from one config, one row each in sweep.csv (PLAN 7.5).

``run.sweep`` maps dotted config keys to value lists. Modes (``run.sweep_mode``):
- "grid" (default): the cartesian product of all lists.
- "one_at_a_time": vary one key at a time around the config's own values (Fh).
- "ladder": cumulative on/off steps; each key's list is [off, on] and step k turns
  on the first k keys (Fg).
Each run gets its own directory under the sweep's output, and sweep.csv holds every
knob that was varied plus the headline metrics.
"""

import csv
import itertools
from pathlib import Path

from simfhe.obs import metrics


def _points(sweep: dict, mode: str, base: dict):
    from simfhe.run import get_dotted

    keys = list(sweep)
    if mode == "grid":
        for values in itertools.product(*(sweep[k] for k in keys)):
            yield dict(zip(keys, values))
    elif mode == "one_at_a_time":
        yield {}
        for k in keys:
            current = get_dotted(base, k) if _has(base, k) else None
            for v in sweep[k]:
                if v != current:
                    yield {k: v}
    elif mode == "ladder":
        for step in range(len(keys) + 1):
            yield {k: sweep[k][1 if i < step else 0] for i, k in enumerate(keys)}
    else:
        raise ValueError(f"unknown sweep mode {mode!r}")


def _has(cfg, key):
    node = cfg
    for p in key.split("."):
        if isinstance(node, str):
            node = {"preset": node}
        if not isinstance(node, dict) or p not in node:
            return False
        node = node[p]
    return True


def headline(res) -> dict:
    """The metrics a sweep row carries."""
    s = metrics.summary(res)
    b = s["breakdown_mean_us"]
    cp = s["critical_path_us"]
    return {
        "makespan_us": s["makespan_us"],
        "compute_us": b["compute"],
        "exposed_comm_us": b["exposed_comm"],
        "hidden_comm_us": b["hidden_comm"],
        "wait_us": b["wait"],
        "comm_hidden_fraction": s["comm_hidden_fraction"],
        "cp_compute_us": cp.get("compute", 0.0),
        "cp_comm_latency_us": cp.get("comm_latency", 0.0),
        "cp_comm_bandwidth_us": cp.get("comm_bandwidth", 0.0),
        "collectives": s["events"]["comm"],
        "latency_bound": s["collectives"]["latency_bound"],
        "wire_bytes": s["bytes"]["wire"],
        "real_bytes": s["bytes"]["real"],
        "padding_bytes": s["bytes"]["padding"],
        "switch_bytes_out": s["switch"].get("bytes_out", 0.0),
        "algorithms": " ".join(
            f"{k}:{v}" for k, v in sorted(s["collectives"]["by_algorithm"].items())
        ),
        "switch_policy": s["switch_policy"],
        "warnings": len(s["warnings"]),
    }


def run_sweep(cfg: dict, out=None) -> Path:
    from simfhe.run import deep_merge, run_config, set_dotted

    sweep = cfg["run"].get("sweep") or {}
    mode = cfg["run"].get("sweep_mode", "grid")
    out = Path(out or cfg["run"]["out"])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, point in enumerate(_points(sweep, mode, cfg)):
        run_cfg = deep_merge(cfg, {})
        run_cfg["run"] = dict(run_cfg["run"], sweep={})
        for k, v in point.items():
            set_dotted(run_cfg, k, v)
        label = "_".join(f"{k.split('.')[-1]}-{v}" for k, v in point.items()) or "base"
        run_dir = out / f"run_{i:03d}_{label}"
        res, _ = run_config(run_cfg, run_dir)
        rows.append(
            {
                "run": run_dir.name,
                **{k: point.get(k, "") for k in sweep},
                **headline(res),
            }
        )
    cols = list(rows[0]) if rows else []
    with open(out / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return out
