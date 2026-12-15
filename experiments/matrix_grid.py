"""Grid mapping for a clear W times a row-packed encrypted X.

Each rank initially owns a disjoint k/P input band and finishes with a
disjoint m/P output band. W is preplaced with one equal tile per rank.
Groups with the same grid column first gather X; groups with the same
grid row then reduce-scatter outputs. The stages do not overlap. All groups
within one stage run on disjoint logical ports. One message per group.
"""

import argparse
from math import gcd
from simfhe.workloads.slot_gemm import slot_gemm
from experiments.common import out_dir, write_csv
from experiments.switch_budget import budget_net
from simfhe.multigpu.events import Collective, Origin, CommEvent, ComputeEvent
from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.scheduler import schedule
from simfhe.netsim.analytic import NetConfig
from simfhe.netsim.budget import SwitchBudget


def storage(m, k, t, r, n, p, layout):
    if layout == "coefficient":
        return 8 * (n + t), 8 * m * k // p
    if layout != "slots":
        raise ValueError("unknown matrix layout")
    # The same D for all grids keeps shard boundaries aligned. Count resident
    # diagonals once per GPU. Disjoint K-bands can be concatenated directly.
    d = gcd(gcd(m // p, k // p), n // 2)
    data = slot_gemm(
        m // r, k, t, n=n, p=p // r, token_sharded=False, tile=d, row_blocks=1
    )
    row_bytes = data["buffer_bytes"] // (m // r)
    assert data["right_ct"] * 2 * n * 8 == row_bytes * (k // (p // r))
    return row_bytes, data["left_pt"] * n * 8


def grid(m, k, t, r, n=8192, p=8, bits=28, layout="coefficient"):
    if min(m, k, t, r, n, p) < 1 or m % p or k % p or p % r or n % t or n & (n - 1):
        raise ValueError("incompatible dimensions or grid")
    c = p // r
    tr = Trace(CeriumParams(logN=n.bit_length() - 1, P=p, prime_bits=bits))
    if not tr.cp.int_add_fits(c):
        raise ValueError("partial sum does not fit")
    row_bytes, _ = storage(m, k, t, r, n, p, layout)
    ready = {}
    if r > 1:
        for j in range(c):
            group = tuple(i * c + j for i in range(r))
            ag = CommEvent(
                tr.new_id(),
                group,
                Collective.ALLGATHER,
                tuple((i,) for i in group),
                row_bytes * (k // p),
                Origin.CROSS_PARTITION,
                scope="inputs",
            )
            tr.events.append(ag)
            ready.update({g: (ag.id,) for g in group})
    # Zero-cost compute events preserve tile dependencies and explicitly
    # exclude local arithmetic. W uses the same ordering of K bands as AG.
    local = []
    for g in range(p):
        ev = ComputeEvent(
            tr.new_id(), g, "tile", 2, deps=ready.get(g, ()), meta={"duration_us": 0}
        )
        tr.events.append(ev)
        local.append(ev.id)
    if c > 1:
        for i in range(r):
            group = tuple(i * c + j for j in range(c))
            tr.events.append(
                CommEvent(
                    tr.new_id(),
                    group,
                    Collective.REDUCESCATTER,
                    tuple((g,) for g in group),
                    row_bytes * (m // p),
                    Origin.CROSS_PARTITION,
                    scope="outputs",
                    deps=tuple(local[g] for g in group),
                )
            )
    return tr


def run_grid(m, k, t, r, mode="expanded", layout="coefficient"):
    n, p = 8192, 8
    tr = grid(m, k, t, r, n, p, layout=layout)
    net = NetConfig(
        compare_ring_protocols=True, allgather="nccl_like", reducescatter="nccl_like"
    )
    if mode == "switch":
        net = budget_net(net, SwitchBudget(), "fallback")
    elif mode != "expanded":
        raise ValueError(mode)
    res = schedule(tr, net)
    c = p // r
    row_bytes, weight = storage(m, k, t, r, n, p, layout)
    result = dict(
        m=m,
        k=k,
        t=t,
        rows=r,
        cols=c,
        profile=mode,
        layout=layout,
        weight_MiB=weight / 2**20,
        live_input_MiB=row_bytes * k / c / 2**20,
        partial_output_MiB=row_bytes * m / r / 2**20,
    )
    for stage in ("inputs", "outputs"):
        a = [res.timings[e.id] for e in tr.comm_events if e.scope == stage]
        result[stage + "_us"] = max((v.time_us for v in a), default=0.0)
        result[stage + "_MiB"] = sum(v.wire_bytes for v in a) / p / 2**20
        result[stage + "_path"] = a[0].algorithm + "/" + a[0].protocol if a else "local"
    assert abs(result["inputs_us"] + result["outputs_us"] - res.makespan) < 1e-6
    result.update(
        total_us=res.makespan, sent_MiB=result["inputs_MiB"] + result["outputs_MiB"]
    )
    return result


def sweep():
    for m, k in ((8192, 8192), (14336, 4096), (4096, 14336), (4096, 4096)):
        for t in (8, 128, 1024, 8192):
            for r in (1, 2, 4, 8):
                for mode in ("expanded", "switch"):
                    for layout in ("slots", "coefficient"):
                        yield run_grid(m, k, t, r, mode, layout)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    write_csv(out_dir("gemm_placement", parser.parse_args().out) / "grid.csv", sweep())
