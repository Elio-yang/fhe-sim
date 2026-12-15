"""Backpressure from a finite pool of ReduceScatter partial sums.

Regenerate with python -m experiments.finite_slots --workers 3 from the repo root.
A 24 MiB *logical* buffer gives 3 MiB per destination. Each sender transmits
the seven remote chunks. The local contribution is combined on its GPU.
All ranks start at zero except the last. Time includes last packet delivery
and excludes application startup, staging and the GPU's final modular add.
The pool limits payload storage only. Credits and metadata are idealized.
"""

import argparse
from dataclasses import replace
from multiprocessing import Pool

from experiments.common import RESULTS, write_csv
from simfhe.netsim.packet import SwitchHW, run_collective

MIB = 1 << 20
P = 8
BUFFER = 24 * MIB
LANES = 160
HW = SwitchHW(
    link_GBps=721.8,
    link_latency_us=0.5,
    switch_latency_us=0.3,
    mtu_bytes=256,
    header_bytes=64,
    port_buffer_bytes=MIB,
    input_buffer_bytes=MIB,
    adder_GBps=LANES * 4,
)
POOLS = (None, 0.5, 1, 2, 4, 8)
SKEWS = (0, 2, 5, 10)


def simulate(case):
    skew, pool = case
    cap = None if pool is None else int(pool * MIB)
    hw = replace(HW, reduction_pool_bytes=cap)
    result = run_collective(
        "switch_reduce", P, BUFFER, hw, start_us=[0.0] * (P - 1) + [skew]
    )
    packets = BUFFER // hw.mtu_bytes
    size = hw.mtu_bytes + hw.header_bytes
    assert result.packets == packets * (P - 1)
    assert result.wire_bytes == packets * (P - 1) * size
    assert result.down_bytes == packets * size
    assert result.max_input_reserved <= hw.input_buffer_bytes
    assert result.max_queue_bytes <= hw.port_buffer_bytes
    if cap is not None:
        assert result.max_reduction_bytes <= result.max_slot_reserved <= cap
    return dict(
        skew_us=skew,
        pool_MiB="unbounded" if cap is None else pool,
        per_destination_slots="" if cap is None else cap // (P * hw.mtu_bytes),
        packet_us=result.time_us,
        max_sender_stall_us=max(result.slot_wait_us),
        late_sender_stall_us=result.slot_wait_us[-1],
        peak_live_MiB=result.max_reduction_bytes / MIB,
        peak_reserved_MiB=result.max_slot_reserved / MIB if cap is not None else "",
        input_packets=result.packets,
        output_packets=packets,
        payload_GBps_per_rank=(P - 1) * BUFFER / P / (1000 * result.time_us),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cases = [(skew, pool) for skew in SKEWS for pool in POOLS]
    if args.workers == 1:
        rows = list(map(simulate, cases))
    else:
        with Pool(args.workers) as workers:
            rows = workers.map(simulate, cases, chunksize=1)
    ref = {r["skew_us"]: r["packet_us"] for r in rows if r["pool_MiB"] == "unbounded"}
    for r in rows:
        delta = r["packet_us"] - ref[r["skew_us"]]
        r["extra_us"] = delta
        r["slowdown_pct"] = 100 * delta / ref[r["skew_us"]]
        # The largest pool should accommodate every tested offset lead.
        if r["pool_MiB"] == 8:
            assert abs(delta) < 1e-6 and r["max_sender_stall_us"] == 0
        print(
            r["pool_MiB"],
            r["skew_us"],
            round(r["packet_us"], 4),
            round(r["max_sender_stall_us"], 4),
        )
    dest = RESULTS / "gemm_system"
    dest.mkdir(exist_ok=True, parents=True)
    write_csv(dest / "slots.csv", rows)


if __name__ == "__main__":
    main()
