"""An eight-GPU capacity projection, without queueing or cross-group interference.
One request at a time per disjoint group. Also sweep faster useful GPU work.
"""

import argparse
import csv
from dataclasses import dataclass, replace
from experiments.critical_path import config
from experiments.common import RESULTS, out_dir, with_scale, write_csv
from simfhe import run
from simfhe.multigpu.gpu_model import GpuModel
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.scheduler import schedule
from simfhe.obs.metrics import critical_path_composition
from simfhe.workloads import suite


@dataclass(frozen=True)
class WorkOnly(GpuModel):
    """Speed up the roofline term alone. Staging still uses the base HBM rate."""

    speed: int = 1

    def work_us(self, ev):
        return super().work_us(ev) / self.speed


def rows():
    with open(RESULTS / "critical_path/comparisons.csv") as f:
        fits = [
            r
            for r in csv.DictReader(f)
            if r["app"] == "bootstrap" and r["variant"] == "base" and r["P"] == "8"
        ]
    for b in fits:
        for name in ["bootstrap", "bert", "llama_block"]:
            for p in (1, 2, 4, 8):
                cfg = with_scale(
                    config(p, float(b["fixed_us"]), b["protocols"] == "expanded"),
                    float(b["scale"]),
                )
                cp, net, gpu, sched = run.build(cfg)
                tr = Trace(cp)
                app = suite.SUITE[name]
                suite.build_app(tr, name)
                for speed in (1, 2, 4) if p == 8 else (1,):
                    g = WorkOnly(**vars(gpu), speed=speed)
                    base = schedule(tr, net, g, sched)
                    path = critical_path_composition(base)
                    t = base.makespan * app.repeat / 1e6
                    half = (
                        schedule(tr, replace(net, latency_scale=0.5), g, sched)
                        if p == 8
                        else None
                    )
                    yield dict(
                        app=name,
                        protocols=b["protocols"],
                        P=p,
                        work_speed=speed,
                        latency_s=t,
                        groups=8 // p,
                        requests_per_s=(8 // p) / t,
                        gpu_seconds=p * t,
                        published_s=app.published_ms[p] / 1000,
                        cp_network_pct=100
                        * sum(
                            path.get(k, 0) for k in ("comm_latency", "comm_bandwidth")
                        )
                        / base.makespan,
                        half_startup_pct=100 * (1 - half.makespan / base.makespan)
                        if half
                        else "",
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    write_csv(
        out_dir("critical_path", parser.parse_args().out) / "capacity.csv", rows()
    )
