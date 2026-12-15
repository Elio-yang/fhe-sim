"""Identify benchmark shapes that distinguish the bootstrap's protocol models."""

from collections import Counter
from dataclasses import replace

from experiments.common import RESULTS, bootstrap_run, fit_param, with_scale, write_csv
from experiments.critical_path import config
from simfhe.netsim.scheduler import schedule
from simfhe.obs.metrics import critical_path


def model(p, c, expanded, channels):
    cfg = config(p, c, expanded)
    cfg["system"]["net"]["nccl_channels"] = channels
    return cfg


def inspect(expanded, channels):
    c, s = fit_param(lambda p, f: model(p, f, expanded, channels), 0, 12, 8, iters=28)
    runs = {
        p: bootstrap_run(with_scale(model(p, c, expanded, channels), s))[0]
        for p in [2, 4, 8]
    }
    base = runs[8]
    ring = schedule(
        base.trace,
        replace(base.net, fabric=replace(base.net.fabric, nvls=False)),
        base.gpu,
        base.config,
    )
    path = set(critical_path(base))
    groups = Counter()
    data = {}
    for i, t in base.timings.items():
        key = t.collective, t.P, t.buffer_bytes
        groups[key] += int(i in path)
        data[key] = dict(
            kind=t.collective,
            ranks=t.P,
            MiB=t.buffer_bytes / 2**20,
            count_uint32=t.chunk_limbs * 65536,
            algorithm=t.algorithm,
            protocol=t.protocol,
            us=t.time_us,
            ring_us=ring.timings[i].time_us,
        )
    for key, a in data.items():
        a.update(
            path_calls=groups[key], penalty_us=groups[key] * (a["ring_us"] - a["us"])
        )
    if (
        abs(
            sum(v["penalty_us"] for v in data.values())
            - (ring.makespan - base.makespan)
        )
        > 1e-5
    ):
        raise AssertionError("Path changed: cannot apply an additive decomposition")
    return dict(
        ring_channels=channels,
        fixed_us=c,
        scale=s,
        two_ms=runs[2].makespan / 1e3,
        four_ms=runs[4].makespan / 1e3,
        remove_nvls_pct=100 * (ring.makespan / base.makespan - 1),
        switch_count=sum(t.algorithm != "ring" for t in base.timings.values()),
    ), data


def probes():
    a = inspect(False, 16)[1]
    b = inspect(True, 16)[1]
    assert a.keys() == b.keys()
    rows = []
    for k, r in a.items():
        assert r["path_calls"] == b[k]["path_calls"]
        common = {
            s: r[s] for s in ("kind", "ranks", "MiB", "count_uint32", "path_calls")
        }
        rows.append(
            dict(
                **common,
                **{
                    prefix + "_" + s: v[s]
                    for prefix, v in [("simple", r), ("expanded", b[k])]
                    for s in v
                    if s not in common
                },
                gap_us=r["penalty_us"] - b[k]["penalty_us"],
            )
        )
    return sorted(rows, key=lambda r: -r["gap_us"])


if __name__ == "__main__":
    out = RESULTS / "critical_path"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "probes.csv", probes())
    write_csv(
        out / "channels.csv", [inspect(True, ch)[0] for ch in (8, 12, 16, 24, 32)]
    )
