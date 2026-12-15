"""Capacity and synchronous multi-server model, all ranks own K bands.

Run python -m experiments.matrix_capacity. Timings are kept at a fixed
8192-square problem. Larger degrees are capacity-only experiments.
"""

import argparse
from math import log2

from experiments.common import out_dir, write_csv
from experiments.gemm_system import DEFAULT, model
from simfhe.multigpu.events import Collective, CommEvent, Origin
from simfhe.netsim.analytic import time_collective
from simfhe.workloads.coeff_memory import coeff_memory
from simfhe.workloads.gemm_system import N, L, WORD, _Graph, producer
from simfhe.workloads.slot_memory import slot_memory
from simfhe.workloads.transpose_plan import transpose_plan

GIB = 2**30
GPUS = (8, 16, 32, 64)


def allocation(n, p, encrypted, layout, limbs=2):
    if layout in ("distributed", "local"):
        q = coeff_memory(n, p, limbs, encrypted, layout == "distributed")
        left = (1 + int(encrypted)) * n * n * 4 * limbs // p
        right = q["operands"] - left
        partial = q["partial"]
        keys = q["keys"]
        peak = (
            left
            + right
            + partial
            + keys
            + max(
                q["fp64_scratch"],
                q["restore_scratch"]
                - q["receive"]
                + (partial // (16 if encrypted and layout == "local" else 8)),
            )
        )
        d = 0
    else:
        d = 128 if layout == "paired128" else n // p
        v = slot_memory(
            n,
            n // p,
            n,
            n,
            limbs,
            d,
            paired=True,
            encrypted=encrypted,
            panel=4,
            parallel_ks=128,
        )
        left, right, keys, partial = [
            v[k] for k in ("left_bytes", "right_bytes", "key_bytes", "partial_bytes")
        ]
        # One receive buffer for the local reduce-scatter. Reuse after the producer.
        peak = v["floor_bytes"] + max(v["workspace_bytes"], partial // 8)
    return dict(
        n=n,
        p=p,
        limbs=limbs,
        product="ctct" if encrypted else "ptct",
        layout=layout,
        d=d,
        weights_GiB=left / GIB,
        activation_GiB=right / GIB,
        key_GiB=keys / GIB,
        partial_GiB=partial / GIB,
        workspace_GiB=(peak - left - right - keys - partial) / GIB,
        peak_GiB=peak / GIB,
        fits_160GiB=peak <= 160 * GIB,
        flat_uint32_safe=p <= 16,
    )


def timing(p, encrypted, layout, bw=50):
    if p not in GPUS or bw <= 0:
        raise ValueError("invalid server count or rail rate")
    # 8 dedicated NICs/server, each connecting local peers with the same
    # rank index. No simultaneous jobs. 14 us per inter-server step.
    hosts = p // 8
    coeff = layout in ("distributed", "local")
    dist = layout == "distributed"
    stages, c = producer(
        "coeff" if coeff else "paired", N, N // p, N, encrypted, DEFAULT, 128
    )
    work = sum(x[1] for x in stages)
    restore = 0
    send = c["partial"] // (2 if encrypted and layout == "local" else 1)
    if coeff and encrypted:
        t = _Graph(p, DEFAULT)
        t.restore(dist)
        restore = sum(e.meta["duration_us"] for e in t.tr.compute_events if e.gpu == 0)
    ev = CommEvent(
        0,
        tuple(range(8)),
        Collective.REDUCESCATTER,
        tuple((i,) for i in range(8)),
        send // 8,
        Origin.CROSS_PARTITION,
    )
    local = time_collective(ev, model()).time_us
    # Re-reduce after stage 1. This pass reads and writes the whole stage-1
    # result once. The final correction is common and fused with output use.
    correction = DEFAULT.time(send // 8 // WORD, 2 * send // 8) if hosts > 1 else 0
    remote_bytes = send // 8 * (hosts - 1) // hosts
    remote = 8.4 + 14 * (hosts - 1) + remote_bytes / (1000 * bw) if hosts > 1 else 0
    cmt_local = cmt_remote = 0
    peer_bytes = [0] * p
    if dist and encrypted:
        stages = transpose_plan(N, p, L)
        for i, peers in enumerate(stages["partners"]):
            nbytes = stages["first_bytes" if i < int(log2(p)) else "second_bytes"]
            # Cost the slowest pair in a synchronous round. Dedicated NICs
            # reach all remote endpoints via a nonblocking network.
            remote_peers = [r for r, d in enumerate(peers) if r // 8 != d // 8]
            if remote_peers:
                cmt_remote += 8.4 + 14 + nbytes / (1000 * bw)
                for r in remote_peers:
                    peer_bytes[r] += nbytes
            else:
                ev = CommEvent(
                    i,
                    tuple(range(2)),
                    Collective.ALLGATHER,
                    ((0,), (1,)),
                    nbytes,
                    Origin.CROSS_PARTITION,
                )
                cmt_local += time_collective(ev, model()).time_us
    times = dict(
        producer=work,
        restore=restore,
        local=local,
        correction=correction,
        rail=remote,
        peer_local=cmt_local,
        peer_remote=cmt_remote,
    )
    return dict(
        p=p,
        servers=hosts,
        link_GBps=bw,
        layout=layout,
        product="ctct" if encrypted else "ptct",
        **{k + "_ms": v / 1000 for k, v in times.items()},
        total_ms=sum(times.values()) / 1000,
        remote_MiB_max=(remote_bytes + max(peer_bytes)) / 2**20,
    )


def allocations():
    for degree in (8192, 16384, 32768, 65536):
        for p in GPUS:
            for l in [2, 4]:
                for ct in (False, True):
                    for layout in ("paired128", "pairedwide", "distributed", "local"):
                        if not ct and layout == "local":
                            continue
                        yield allocation(degree, p, ct, layout, l)


def cluster():
    for p in GPUS:
        for ct in (False, True):
            for name in ("paired128", "distributed", "local"):
                if name == "local" and not ct:
                    continue
                for bw in (25, 50, 100):
                    yield timing(p, ct, name, bw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    path = out_dir("gemm_system", parser.parse_args().out)
    write_csv(path / "memory.csv", allocations())
    write_csv(path / "cluster.csv", cluster())
