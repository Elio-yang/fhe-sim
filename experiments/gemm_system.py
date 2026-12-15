"""Compare equivalent encrypted products across GPU counts and fabrics.

python -m experiments.gemm_system
The paired baseline is provisioned with paired inputs and real weights.
Costs are projections before rescaling. No CKKS parameter search or GPU run.
"""

import argparse
from dataclasses import asdict, replace
from itertools import product
from experiments.common import out_dir, write_csv
from experiments.switch_budget import budget_net
from simfhe.netsim.analytic import NetConfig
from simfhe.netsim.budget import SwitchBudget
from simfhe.netsim.topology import Fabric
from simfhe.workloads.gemm_system import N, Rates, evaluate

GPUS = (1, 2, 4, 8)
D = (128, 256, 512, 1024)
DEFAULT = Rates(mac_reuse=4, cache_keys=True)
PRODUCTS = [(False, t) for t in (128, 256, 512, 1024, 2048, 4096, 8192)] + [(True, N)]


def model(net="expanded", bw=721.8):
    base = NetConfig(
        fabric=Fabric(link_bw_GBps=bw),
        compare_ring_protocols=net != "simple",
        allgather="nccl_like",
        reducescatter="nccl_like",
    )
    if net in ("simple", "expanded"):
        return base
    if net == "ring":
        return replace(base, fabric=replace(base.fabric, nvls=False))
    if net not in ("fast", "small", "slow"):
        raise ValueError(net)
    budget = {
        "fast": SwitchBudget(),
        "small": SwitchBudget(lanes=32, banks=64, packet_lanes=1),
        "slow": SwitchBudget(call_us=25),
    }[net]
    return budget_net(base, budget, "fallback")


def plans(ct, t, p, rate=DEFAULT, net="expanded", bw=721.8, all_grids=True):
    config = model(net, bw)
    for name in ("slots", "paired", "coeff"):
        for r in [1] if ct or not all_grids else [r for r in GPUS if r <= p]:
            for d in D if name != "coeff" else [None]:
                for dist in (
                    [False, True] if name == "coeff" and ct and p > 1 else [True]
                ):
                    row = evaluate(
                        name,
                        ct,
                        t,
                        p,
                        rows=r,
                        distributed=dist,
                        rates=rate,
                        d=d,
                        net=config,
                    )
                    yield dict(**row, **asdict(rate), fabric=net, bus_GBps=bw)


def winners(candidates):
    for name in ("slots", "paired", "coeff"):
        yield min(
            (r for r in candidates if r["layout"] == name), key=lambda a: a["total_ms"]
        )


def rate_sweep():
    for (enc, t), fp, mod, hbm, (reuse, cache), conversion in product(
        [(False, 128), (False, 2048), (False, N), (True, N)],
        (4, 8, 16, 32),
        (2, 4, 8),
        (4.14, 8),
        ((1, False), (4, True), (16, True)),
        (0.5, 1, 2),
    ):
        if not enc and conversion != 1:
            continue
        rates = Rates(
            fp64=fp,
            modular=mod,
            hbm=hbm,
            mac_reuse=reuse,
            cache_keys=cache,
            conversion_scale=conversion,
        )
        chosen = list(winners(list(plans(enc, t, 8, rates))))
        slot, paired, coeff = chosen
        yield dict(
            product=slot["product"],
            tokens=t,
            **asdict(rates),
            slot_ms=slot["total_ms"],
            paired_ms=paired["total_ms"],
            coeff_ms=coeff["total_ms"],
            paired_d=paired["d"],
            coeff_grid=coeff["rows"],
            coeff_restore=coeff["restore_mode"],
            ratio=paired["total_ms"] / coeff["total_ms"],
        )


def links():
    for net in ("expanded", "ring", "simple", "fast", "small", "slow"):
        for bw in (16, 32, 48, 64, 96, 128, 256, 512, 721.8):
            for enc, t in [(False, 128), (False, 2048), (False, N), (True, N)]:
                rows = list(plans(enc, t, 8, net=net, bw=bw))
                # Keep every coefficient placement and the fastest paired control.
                yield from (r for r in rows if r["layout"] == "coeff")
                yield min(
                    (r for r in rows if r["layout"] == "paired"),
                    key=lambda r: r["total_ms"],
                )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out")
    out = out_dir("gemm_system", cli.parse_args().out)
    rows = [r for ct, t in PRODUCTS for p in GPUS for r in plans(ct, t, p)]
    write_csv(out / "plans.csv", rows)
    best = [
        r
        for ct, t in PRODUCTS
        for p in GPUS
        for r in winners(
            [
                a
                for a in rows
                if a["tokens"] == t
                and a["gpus"] == p
                and a["product"] == ("ctct" if ct else "ptct")
            ]
        )
    ]
    for r in best:
        one = next(
            a
            for a in best
            if a["tokens"] == r["tokens"]
            and a["layout"] == r["layout"]
            and a["product"] == r["product"]
            and a["gpus"] == 1
        )
        r["speedup"] = one["total_ms"] / r["total_ms"]
    write_csv(out / "best.csv", best)
    write_csv(out / "links.csv", links())
    write_csv(out / "sensitivity.csv", rate_sweep())


if __name__ == "__main__":
    main()
