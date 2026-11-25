"""Table 2: collective message sizes of one key switch and one rescale (PLAN 2.4).

Builds each operation with the multi-GPU lowering (simfhe/multigpu/lowering.py), takes
its one collective, and reports the chunk size m at each GPU count plus per-GPU ring
and switch traffic at the detail GPU count (netsim/collectives.py).

Usage (from the repository root):

    python -m experiments.table2_sizes                       # writes results/table2_sizes/
    python -m experiments.table2_sizes --out data/t2 --gpus 2,4,8,16 --detail-p 8
"""

import argparse
import csv
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.lowering import Trace, agg_ks, bcast_ks, rescale
from simfhe.netsim.collectives import volume

MiB = 1 << 20

# (key, description, builder, switch algorithm, eliminate padding, feature label)
OPERATIONS = [
    (
        "bcast_ks",
        "Broadcast key switch (1 polynomial)",
        lambda tr, ct: bcast_ks(tr, ct),
        "switch_multicast",
        False,
        "F1 multicast",
    ),
    (
        "agg_ks",
        "Aggregation key switch (ct0 + ct1)",
        lambda tr, ct: agg_ks(tr, ct),
        "switch_reduce",
        False,
        "F2 in-switch reduce",
    ),
    (
        "rescale",
        "Rescale (last limb of ct0 + ct1)",
        lambda tr, ct: rescale(tr, ct),
        "switch_multicast",
        True,
        "F1 multicast + F4 padding elimination",
    ),
]

COLUMNS = [
    "op",
    "description",
    "collective",
    "origin",
    "L",
    "detail_P",
    "switch_feature",
    "ring_send_limbs_per_gpu",
    "ring_send_MiB_per_gpu",
    "ring_recv_limbs_per_gpu",
    "ring_recv_MiB_per_gpu",
    "ring_steps",
    "ring_zero_fraction",
    "switch_send_limbs_max_gpu",
    "switch_send_MiB_max_gpu",
    "switch_senders",
    "switch_recv_limbs_max_gpu",
    "switch_recv_MiB_max_gpu",
    "switch_steps",
    "switch_zero_fraction",
]


def the_collective(build, P, L):
    tr = Trace(CeriumParams(P=P, L=L))
    build(tr, tr.ciphertext(L))
    (ev,) = tr.comm_events
    return ev


def table(gpus, detail_p, L):
    rows = []
    for key, desc, build, alg, f4, feature in OPERATIONS:
        row = {"op": key, "description": desc, "L": L, "detail_P": detail_p}
        for P in gpus:
            row[f"m_P{P}"] = the_collective(build, P, L).chunk_limbs
        ev = the_collective(build, detail_p, L)
        lb = ev.limb_bytes
        ring = volume(ev, "ring")
        sw = volume(ev, alg, eliminate_padding=f4)
        row.update(
            collective=ev.collective.value,
            origin=ev.origin.value,
            switch_feature=feature,
            ring_send_limbs_per_gpu=max(ring.send) // lb,
            ring_send_MiB_per_gpu=max(ring.send) / MiB,
            ring_recv_limbs_per_gpu=max(ring.recv) // lb,
            ring_recv_MiB_per_gpu=max(ring.recv) / MiB,
            ring_steps=ring.steps,
            ring_zero_fraction=round(ring.zero_fraction, 6),
            switch_send_limbs_max_gpu=max(sw.send) // lb,
            switch_send_MiB_max_gpu=max(sw.send) / MiB,
            switch_senders=sum(1 for s in sw.send if s),
            switch_recv_limbs_max_gpu=max(sw.recv) // lb,
            switch_recv_MiB_max_gpu=max(sw.recv) / MiB,
            switch_steps=sw.steps,
            switch_zero_fraction=round(sw.zero_fraction, 6),
        )
        rows.append(row)
    return rows


def git_hash():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/table2_sizes")
    ap.add_argument("--gpus", default="2,4,8", help="GPU counts for the m columns")
    ap.add_argument("--detail-p", type=int, default=8, help="GPU count for traffic")
    ap.add_argument("--L", type=int, default=CeriumParams().L, help="limbs (level)")
    args = ap.parse_args(argv)
    gpus = [int(x) for x in args.gpus.split(",")]

    rows = table(gpus, args.detail_p, args.L)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    columns = COLUMNS[:5] + [f"m_P{P}" for P in gpus] + COLUMNS[5:]
    with open(out / "table2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    command = "python -m experiments.table2_sizes " + " ".join(
        argv if argv is not None else sys.argv[1:]
    )
    config = {
        "experiment": "table2_sizes",
        "gpus": gpus,
        "detail_P": args.detail_p,
        "cerium_params": dataclasses.asdict(CeriumParams(L=args.L)),
        "git": git_hash(),
        "command": command.strip(),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    summary = {
        "experiment": "table2_sizes",
        "source": "PLAN Section 2.4 worked sizes, computed by the simulator",
        "units": {"limb_bytes": CeriumParams(L=args.L).limb_bytes, "MiB": MiB},
        "rows": rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "command.txt").write_text(command.strip() + "\n")
    for row in rows:
        print(
            f"{row['op']:9s} m={[row[f'm_P{P}'] for P in gpus]} "
            f"ring send {row['ring_send_MiB_per_gpu']:.2f} MiB "
            f"({row['ring_steps']} steps, {row['ring_zero_fraction']:.1%} zeros); "
            f"{row['switch_feature']}: send {row['switch_send_MiB_max_gpu']:.2f} MiB, "
            f"recv {row['switch_recv_MiB_max_gpu']:.2f} MiB ({row['switch_steps']} step)"
        )
    print(f"wrote {out}/table2.csv, summary.json, config.json, command.txt")


if __name__ == "__main__":
    main()
