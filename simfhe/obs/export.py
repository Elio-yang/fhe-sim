"""Write one run directory (PLAN 7.3).

Files: config.json, summary.json, intervals.csv, kernels.csv, collectives.csv,
links.csv, traffic_matrix.csv, scopes.csv and timeline.json (Chrome trace format: open
it in ui.perfetto.dev). One track per GPU stream and per link.
"""

import csv
import dataclasses
import json
import subprocess
from pathlib import Path

from simfhe.obs import metrics


def git_hash() -> str:
    """Record the simulator's revision, even if run from an unrelated directory."""
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return "unknown"
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        # Output directories do not make the code dirty.
        dirty = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                ".",
                ":(exclude)results",
                ":(exclude)data",
            ],
            cwd=root,
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _write_rows(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    cols = list(rows[0])
    for r in rows[1:]:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def resolved_config(res, extra: dict = None) -> dict:
    """Every knob of the run after defaults are filled in, plus provenance."""
    cp = getattr(res.trace, "cp", None)
    cfg = {
        "cerium_params": dataclasses.asdict(cp) if cp is not None else None,
        "net": dataclasses.asdict(res.net),
        "gpu": dataclasses.asdict(res.gpu),
        "schedule": dataclasses.asdict(res.config),
        "git": git_hash(),
    }
    if extra:
        cfg.update(extra)
    return cfg


def timeline(res) -> dict:
    """Chrome / Perfetto trace: pid per GPU (tids compute, comm) and one for links."""
    events = []
    link_pid = 10_000
    link_tids = {}
    for g in res.gpus:
        events.append(
            {"name": "process_name", "ph": "M", "pid": g, "args": {"name": f"GPU {g}"}}
        )
        for tid, name in ((0, "compute"), (1, "comm"), (2, "host")):
            events.append(
                {
                    "name": "thread_name",
                    "ph": "M",
                    "pid": g,
                    "tid": tid,
                    "args": {"name": name},
                }
            )
    events.append(
        {"name": "process_name", "ph": "M", "pid": link_pid, "args": {"name": "links"}}
    )
    events.append(
        {
            "name": "process_name",
            "ph": "M",
            "pid": link_pid + 1,
            "args": {"name": "switch compute (F5)"},
        }
    )
    for i in res.log.intervals:
        args = {"event_id": i.event_id, "scope": i.scope, **i.args}
        if i.bytes:
            args.update(bytes=i.bytes, real_bytes=i.real_bytes)
        if i.kind == "link":
            name = i.resource.split(":", 1)[1]
            if name not in link_tids:
                link_tids[name] = len(link_tids)
                events.append(
                    {
                        "name": "thread_name",
                        "ph": "M",
                        "pid": link_pid,
                        "tid": link_tids[name],
                        "args": {"name": name},
                    }
                )
            pid, tid = link_pid, link_tids[name]
        elif i.kind == "switch_compute":
            pid, tid = link_pid + 1, int(i.resource.rsplit("lane", 1)[1])
        else:
            gpu, stream = i.resource.split(".")
            pid, tid = int(gpu[3:]), {"compute": 0, "comm": 1}.get(stream, 2)
        events.append(
            {
                "name": i.label,
                "cat": i.kind,
                "ph": "X",
                "ts": i.start,
                "dur": i.duration,
                "pid": pid,
                "tid": tid,
                "args": args,
            }
        )
    return {"traceEvents": events, "displayTimeUnit": "ns"}


def write_run(res, out_dir, extra_config: dict = None) -> Path:
    """Write the run directory and return its path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(
        json.dumps(resolved_config(res, extra_config), indent=2) + "\n"
    )
    summ = metrics.summary(res)
    summ["breakdown_per_gpu_us"] = {
        str(g): b for g, b in metrics.gpu_breakdown(res).items()
    }
    (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    res.log.write_csv(out / "intervals.csv")
    _write_rows(out / "kernels.csv", metrics.kernel_rows(res))
    _write_rows(out / "collectives.csv", metrics.collective_rows(res))
    _write_rows(out / "links.csv", metrics.link_rows(res))
    _write_rows(out / "scopes.csv", metrics.scope_rows(res))
    tm = metrics.traffic_matrix(res)
    _write_rows(
        out / "traffic_matrix.csv",
        [{"src": s, "dst": d, "bytes": b} for (s, d), b in sorted(tm.items())],
    )
    (out / "timeline.json").write_text(json.dumps(timeline(res)) + "\n")
    return out
