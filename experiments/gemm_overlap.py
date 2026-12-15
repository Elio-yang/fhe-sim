"""Sensitivity to output readiness and double buffering in the shared scheduler."""

import argparse
from dataclasses import replace
from math import isclose

from experiments.common import out_dir, write_csv
from experiments.gemm_placement import MIB, N, plan, exchange
from experiments.switch_budget import budget_net
from simfhe.netsim.analytic import NetConfig
from simfhe.netsim.budget import SwitchBudget
from simfhe.netsim.scheduler import schedule
from simfhe.obs.metrics import critical_path_composition
from simfhe.workloads.matrix_pipeline import build_tiles


def replay(row, cap, producer_us, buffers, mode):
    tr = build_tiles(row, cap * MIB, producer_us, buffers)
    net = NetConfig(reducescatter="nccl_like", compare_ring_protocols=True)
    if mode == "switch":
        net = budget_net(net, SwitchBudget(), "fallback")
    elif mode != "expanded":
        raise ValueError(mode)
    r = schedule(tr, net)
    c = critical_path_composition(r)
    assert isclose(r.makespan, sum(c.values()), abs_tol=1e-5)
    service = sum(v.time_us for v in r.timings.values())
    assert isclose(service, exchange(row, cap * MIB, mode)["total_us"])
    if buffers == 1:
        assert isclose(producer_us + service, r.makespan)
    if (
        row["strips"]
        % min(row["strips"], cap * MIB // (row["buffer_bytes"] // row["strips"]))
        == 0
        and buffers == 2
    ):
        assert isclose(
            r.makespan,
            max(producer_us, service) + min(producer_us, service) / len(r.timings),
        )
    data = dict(
        layout=row["layout"],
        product=row["product"],
        tokens=row["tokens"],
        profile=mode,
        cap_MiB=cap,
        buffers=buffers,
        calls=len(r.timings),
        producer_us=producer_us,
        workspace_MiB=sum(
            sorted((e.buffer_bytes for e in tr.comm_events), reverse=True)[:buffers]
        )
        / MIB,
        service_us=service,
        total_us=r.makespan,
        cp_compute_us=c.get("compute", 0),
        cp_startup_us=c.get("comm_latency", 0),
        cp_transfer_us=c.get("comm_bandwidth", 0),
    )
    for change, kw in (
        ("startup", {"latency_scale": 0.5}),
        ("transfer", {"transfer_scale": 0.5}),
    ):
        v = schedule(tr, replace(net, **kw))
        data[f"half_{change}_pct"] = 100 * (1 - v.makespan / r.makespan)
    return data


def sweep():
    for name in ("slots", "paired", "coefficient"):
        for enc in (False, True):
            row = plan(name, enc, N)
            for us in (1000, 3000, 10000):
                for mode in ("expanded", "switch"):
                    for cap in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
                        if cap * MIB > row["buffer_bytes"]:
                            continue
                        for buffers in (1, 2):
                            yield replay(row, cap, us, buffers, mode)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out")
    write_csv(out_dir("gemm_placement", args.parse_args().out) / "overlap.csv", sweep())
