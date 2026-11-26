"""E12: scale-out (branch simai-scale): encrypted and plaintext LLMs on a cluster.

Machinery: the GPU memory model (S1, simfhe/obs/memory.py), the scale-out network
(S2: rail-optimized cluster, NCCL ring / hierarchical flows, max-min contention;
simfhe/netsim/{cluster,flowsim,nccl_flows,cosim}.py) and the workloads (S3:
simfhe/workloads/big_llm.py, simai_import.py).

Parts and what each number rests on (column ``basis`` in the CSVs):
1. enc_llm.csv: encrypted Llama-3 prefill (128 tokens) on 8-GPU B200 servers.
   - 8B: Cerium's block as read from its source (inventory) and as compiled
     (memory model validated on the compiled per-partition inputs, S1).
   - 70B and 405B: WHAT-IF; op counts scaled from the 8B block (big_llm.py).
   - Per-GPU memory with every layer's weights resident on S pipeline stages:
     keys + plaintext constants + live peak + weights x layers per stage, vs
     GpuModel.hbm_usable_GiB (B200 in a DGX/HGX B200: 180 GB = 167.6 GiB, minus a
     4 GiB runtime reserve: 163.6 GiB). Weights at our plaintext packing
     (pt_limb_fraction 1/119) and at the packing Cerium's compiled program uses
     (inputs_remapable period 256: 1/256 limb per weight; ground truth).
   - Latency and throughput of pipeline parallelism over S servers (stage = layers
     / S blocks; a request's hand-off between stages over the rail network, flow
     model); checked against a simulated pipeline (meta: pipeline_check).
2. fhe_tp.csv: one bootstrap (Cerium's lowering, compiled ground truth) limb-split
   over P = 16 GPUs: one NVLink domain (what-if); two servers in the L1 analytic
   model (nccl_like, the default: single-channel flat rings, so one NIC per step;
   hierarchical; best) and in the flow model (auto = the faster of 8-channel
   rail-aligned rings and hierarchical, at 200 / 400 / 800 Gb/s per GPU, and rings
   only at 400 Gb/s); four servers of four GPUs; next to P = 8 on one server.
3. plain_llm.csv: AICB's Megatron training workloads (files copied in
   simfhe/workloads/simai/, AICB commit 23eec3c; A100 compute times from the files)
   at data parallelism 1 .. 128 on an A100-class rail-optimized cluster (NVLink 240
   GB/s per GPU, NIC 25 or 50 GB/s, leaf-spine 1:1 or 4:1 with 16 servers per leaf).
   One representative replica; DP rings above 64 ranks use the symmetric fast path
   (no contention between rings; rails are disjoint in this topology anyway).
4. mixed.csv: mixed tenancy. An FHE job (bootstraps, P = 16 over servers 0 and 2)
   and an AICB GPT-13B job (tp 8, dp 2, servers 1 and 3) on four B200 servers, two
   per leaf, two spines, oversubscription 1 / 2 / 4, so both jobs cross the spine.
   The FHE job arrives when the GPT job's gradient traffic starts. Time of each job
   alone and shared (contention co-simulation).

Assumptions are named knobs: Cluster fields (nic_GBps, nic_lat_us, ...), NCCL step
latencies (NCCL 2.32.7 tuning constants), NcclFlowConfig.channels (8),
big_llm.step_scale, the inventory's pt_limb_fraction, GpuModel.hbm_GB /
hbm_reserved_GiB.

Caveats:
- Contention (cosim) treats an event repeated ``count`` times as one call.
- AICB's files under SimAI's semantics put some large collectives on the TP group
  (NVLink): e.g. GPT-13B's grad_norm forward AllGather and layernorm
  input-gradient AllReduce (3.25 GB each). Megatron's distributed optimizer would
  run them on the DP group. We keep SimAI's semantics; plain_llm.csv lists every TP
  collective of 1 GB or more (large_tp_collectives) and its share of the iteration
  (large_tp_share).
- plain_llm: contention between concurrent DP rings is not simulated (isolated
  collective times); in the rail topology each TP rank's ring stays on its own rail
  and crosses the spine on 2 of its hops, so 4:1 oversubscription equals 1:1 here.

summary.json's min_servers / min_servers_cerium_packing search the drawn stage counts
(powers of two); min_servers_exact* search every integer S (exact_min_servers, from
enc_llm.csv, also refreshed by --plot-only).

    python -m experiments.e12_scale_out [--out DIR] [--plot-only] [--quick]
"""

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

from experiments.common import (
    BAR,
    BRICK,
    GRID,
    NAVY,
    OCHRE,
    PLUM,
    TEAL,
    TEXT,
    baseline,
    calibrated,
    fig_col,
    legend_top,
    num,
    out_dir,
    read_csv,
    save_fig,
    write_csv,
    write_meta,
)
from simfhe import run
from simfhe.multigpu.events import Collective, CommEvent, ComputeEvent, Origin
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.cluster import Cluster
from simfhe.netsim.cosim import merge_traces, schedule_on_cluster
from simfhe.netsim.nccl_flows import NcclFlowConfig, collective_time
from simfhe.netsim.scheduler import schedule
from simfhe.obs.memory import memory_rows
from simfhe.workloads import big_llm, bootstrap_cerium, simai_import
from simfhe.workloads.inventory import PT_LIMB_FRACTION

SIMAI_DIR = Path(simai_import.__file__).resolve().parent / "simai"
AICB_COMMIT = "23eec3c48ca2d2d93dd888a4c7b22ab4421e782f"
SIMAI_COMMIT = "a57d765c5478f319c5f5ab6fdc53f9cc7f461743"
NCCL_VERSION = "v2.32.7-1 (src/tuning/cost_model.cc)"
AICB_FILES = {
    "GPT-13B": "G13B-M1-C01_GPT13B_megatron_tp8_pp1_mbs1_A100.txt",
    "GPT-175B": "G175B-M1-C03_GPT175B_megatron_tp8_pp1_mbs1_A100.txt",
    "Llama-65B": "L65B-M1-C05_Llama65B_megatron_tp8_pp1_mbs1_A100.txt",
    "Llama-7B (tp 2)": "L7B-M1-C04_Llama7B_megatron_tp2_pp1_mbs1_A100.txt",
}
CERIUM_WEIGHT_FRACTION = 1 / 256  # compiled inputs_remapable period (S1 finding)
STAGES = (1, 2, 4, 8, 16, 32, 64)
DPS = (1, 2, 8, 32, 128)
MODEL_LABEL = {
    "llama3_8b": "Llama-3 8B",
    "llama3_70b": "Llama-3 70B",
    "llama3_405b": "Llama-3 405B",
}
MODEL_COLOR = {"llama3_8b": NAVY, "llama3_70b": BRICK, "llama3_405b": TEAL}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# -- 1. encrypted LLMs ---------------------------------------------------------------


def _handoff_us(m, cp):
    """One stage-to-stage hand-off: every GPU sends its share of the block output to
    the same local rank of the next server (flow model, rail-aligned)."""
    limbs = max(1, round(round(16 * m.a) * 2 * 2 / 8))
    (ev,) = CommEvent.from_rank_limbs(
        0,
        (0, 8),
        Collective.ALLGATHER,
        [[list(range(limbs)), []]],
        cp.limb_bytes,
        Origin.CROSS_PARTITION,
        fusion=True,
    )
    ev.one_way = True
    return collective_time(ev, Cluster(servers=2))[0], limbs * cp.limb_bytes


def enc_rows(models=tuple(big_llm.MODELS)):
    cp, net, gpu, sched = run.build(calibrated(baseline()))
    rows = []
    for name in models:
        m = big_llm.MODELS[name]
        tr = Trace(cp)
        st = big_llm.block(tr, name, 1)
        res = schedule(tr, net, gpu, sched)
        mem = memory_rows(res)
        T = res.makespan
        keys = max(r["keys_GiB"] for r in mem)
        pts = max(r["plaintexts_GiB"] for r in mem)
        live = max(r["live_peak_GiB"] for r in mem)
        w = max(r["weights_GiB"] for r in mem)
        w_c = w * CERIUM_WEIGHT_FRACTION / PT_LIMB_FRACTION
        coll_bytes = sum(e.buffer_bytes * e.count for e in tr.comm_events)
        hand_us, hand_bytes = _handoff_us(m, cp)
        cap = gpu.hbm_usable_GiB
        basis = (
            "Cerium inventory + compiled memory"
            if name == "llama3_8b"
            else ("WHAT-IF scaled from the 8B block")
        )
        for S in STAGES:
            if S > m.layers:
                continue
            per = math.ceil(m.layers / S)
            resident = keys + pts + live
            rows.append(
                {
                    "model": name,
                    "basis": basis,
                    "servers": S,
                    "layers": m.layers,
                    "layers_per_stage": per,
                    "block_ms": T / 1e3,
                    "keys_GiB": keys,
                    "plaintexts_GiB": pts,
                    "live_peak_GiB": live,
                    "weights_per_layer_GiB": w,
                    "gpu_GiB_weights_resident": resident + w * per,
                    "gpu_GiB_weights_resident_cerium_packing": resident + w_c * per,
                    "capacity_GiB": cap,
                    "fits": resident + w * per <= cap,
                    "fits_cerium_packing": resident + w_c * per <= cap,
                    "latency_s": (m.layers * T + (S - 1) * hand_us) / 1e6,
                    "prefills_per_hour": 3600.0 / (per * T / 1e6),
                    "handoff_us": hand_us,
                    "handoff_MiB_per_gpu": hand_bytes / 2**20,
                    "network_MiB_per_prefill": (S - 1) * 8 * hand_bytes / 2**20,
                    "nvlink_collective_GiB_per_layer": coll_bytes / 2**30,
                    "bootstraps_per_layer": st.get("bootstraps", 0),
                }
            )
        print(f"enc {name}: block {T / 1e3:.0f} ms, weights {w:.1f} GiB/GPU/layer")
    return rows


def pipeline_check():
    """Simulated pipeline (8B, 2 servers, 3 requests, 2 blocks per stage) vs the
    analytic (requests + servers - 1) x stage time."""
    cp, net, gpu, sched = run.build(calibrated(baseline()))
    t = Trace(cp)
    big_llm.block(t, "llama3_8b", 2)
    T = schedule(t, net, gpu, sched).makespan
    tr, _ = big_llm.pipeline(cp, "llama3_8b", servers=2, requests=3, layers=4)
    res, _ = schedule_on_cluster(tr, net, gpu, sched, Cluster(servers=2))
    return {
        "stage_ms": T / 1e3,
        "simulated_ms": res.makespan / 1e3,
        "analytic_ms": 4 * T / 1e3,
        "ratio": res.makespan / (4 * T),
    }


# -- 2. FHE tensor parallelism across servers -------------------------------------------


def _boot_trace(cp):
    tr = Trace(cp)
    bootstrap_cerium.bootstrap(tr)
    return tr


def fhe_rows():
    rows = []

    def build(P, topo, alg=None):
        sets = {"system.gpus": P, "system.topology": topo}
        if alg:
            sets["system.collective_algorithm"] = {
                c: alg for c in ("allgather", "reducescatter", "allreduce")
            }
        return run.build(calibrated(baseline(**sets)))

    cp, net, gpu, sched = build(8, "b200x8")
    t8 = schedule(_boot_trace(cp), net, gpu, sched).makespan
    rows.append(
        _fhe_row("1 server x 8 (NVLink)", 8, 1, None, "L1 analytic", t8, t8, 0, 0)
    )
    cp, net, gpu, sched = build(16, "nvl16")
    t = schedule(_boot_trace(cp), net, gpu, sched).makespan
    rows.append(
        _fhe_row(
            "one NVLink domain x 16 (what-if)", 16, 1, None, "L1 analytic", t, t8, 0, 0
        )
    )
    cp, net, gpu, sched = build(16, "b200x16")
    tr = _boot_trace(cp)
    t = schedule(tr, net, gpu, sched).makespan
    rows.append(_fhe_row("2 servers x 8", 16, 2, 50.0, "L1 nccl_like", t, t8, 0, 0))
    for alg in ("hierarchical", "best"):
        cpa, neta, gpua, scheda = build(16, "b200x16", alg)
        ta = schedule(_boot_trace(cpa), neta, gpua, scheda).makespan
        rows.append(_fhe_row("2 servers x 8", 16, 2, 50.0, f"L1 {alg}", ta, t8, 0, 0))
    runs = [(2, 8, 25.0, "auto"), (2, 8, 50.0, "auto"), (2, 8, 100.0, "auto")]
    runs += [(2, 8, 50.0, "ring"), (4, 4, 50.0, "auto")]
    for servers, per, nic, alg in runs:
        c = Cluster(servers=servers, gpus_per_server=per, nic_GBps=nic)
        fc = NcclFlowConfig(algorithm=alg)
        res, info = schedule_on_cluster(tr, net, gpu, sched, c, cfg=fc, contention=True)
        n = len(info["algorithms"])
        b = sum(e.buffer_bytes for e in tr.comm_events if e.id in info["algorithms"])
        picked = sorted(set(info["algorithms"].values()))
        rows.append(
            _fhe_row(
                f"{servers} servers x {per}",
                16,
                servers,
                nic,
                f"flow {alg}",
                res.makespan,
                t8,
                n,
                b,
                "/".join(picked),
            )
        )
    return rows


def _fhe_row(label, P, servers, nic, model, t, t8, n, b, picked=""):
    return {
        "config": label,
        "P": P,
        "servers": servers,
        "nic_GBps": "" if nic is None else nic,
        "network_model": model,
        "flow_algorithms_picked": picked,
        "basis": "Cerium compiled bootstrap lowering; cluster knobs assumed",
        "bootstrap_ms": t / 1e3,
        "vs_1_server_x8": t / t8,
        "cross_server_collectives": n,
        "cross_server_buffer_MiB": b / 2**20,
    }


# -- 3. plaintext LLM training (AICB) ---------------------------------------------------

PLAIN_FABRICS = {
    "rail 1:1, 200G": {"nic_GBps": 25.0},
    "rail 1:1, 400G": {"nic_GBps": 50.0},
    "rail 4:1, 200G": {
        "nic_GBps": 25.0,
        "servers_per_leaf": 16,
        "oversubscription": 4.0,
    },
}
A100_CLUSTER = {"nvlink_GBps": 12 * 20.0}  # NCCL's A100 number (topology a100x8)


def plain_rows(dps=DPS, fabrics=tuple(PLAIN_FABRICS)):
    cp, net, gpu, sched = run.build(
        calibrated(baseline(**{"system.topology": "a100x8"}))
    )
    sched = replace(sched, serialize_collectives=False)  # NCCL: one stream per comm
    rows = []
    for label, fname in AICB_FILES.items():
        path = SIMAI_DIR / fname
        for fab in fabrics:
            for dp in dps:
                tr = Trace(cp)
                st = simai_import.build(
                    tr, path, dp=dp, passes=2, skip_unsupported=True
                )
                servers = max(1, math.ceil(dp * st["tp"] / 8))
                c = Cluster(servers=servers, **A100_CLUSTER, **PLAIN_FABRICS[fab])
                res, info = schedule_on_cluster(
                    tr, net, gpu, sched, c, contention=False
                )
                comp = (
                    sum(
                        e.meta["duration_us"] * e.count
                        for e in tr.events
                        if isinstance(e, ComputeEvent) and e.gpu == 0
                    )
                    / 2
                )
                it = res.makespan / 2
                big = [
                    e
                    for e in tr.comm_events
                    if ("/fwd/" in e.scope or "/ig/" in e.scope)
                    and e.buffer_bytes >= 1e9
                ]
                big_us = sum(res.end[e.id] - res.start[e.id] for e in big) / 2
                names = sorted(
                    {
                        f"{e.scope.split('/', 1)[1]} {e.collective.value} "
                        f"{e.buffer_bytes / 1e9:.2f} GB"
                        for e in big
                    }
                )
                rows.append(
                    {
                        "model": label,
                        "file": fname,
                        "basis": f"AICB {AICB_COMMIT[:7]} file; SimAI semantics; cluster assumed",
                        "fabric": fab,
                        "tp": st["tp"],
                        "dp": dp,
                        "gpus": dp * st["tp"],
                        "servers": servers,
                        "iteration_ms": it / 1e3,
                        "compute_ms": comp / 1e3,
                        "exposed_comm_ms": (it - comp) / 1e3,
                        "vs_compute": it / comp,
                        "collectives_per_iteration": st["collectives"] / 2,
                        "large_tp_collectives": "; ".join(names),
                        "large_tp_ms": big_us / 1e3,
                        "large_tp_share": big_us / it,
                        "skipped": ";".join(
                            f"{k}={v}" for k, v in st.items() if k.startswith("skipped")
                        ),
                    }
                )
                print(
                    f"plain {label:16s} {fab:15s} dp {dp:4d}: {it / 1e3:7.1f} ms",
                    flush=True,
                )
    return rows


# -- 4. mixed tenancy -------------------------------------------------------------------


def _delayed(tr, t0_us, gpus):
    """A copy of tr whose work waits for an idle event of t0_us on each GPU."""
    out = Trace(tr.cp)
    idle = {}
    for g in gpus:
        ev = ComputeEvent(
            id=out.new_id(),
            gpu=g,
            kind="arrival",
            limbs=0,
            deps=(),
            scope="arrival",
            meta={"duration_us": float(t0_us)},
        )
        out.events.append(ev)
        idle[g] = ev.id
    remap = {}
    for e in tr.events:
        ne = replace(e, id=out.new_id())
        remap[e.id] = ne.id
        deps = tuple(remap[d] for d in e.deps if d in remap)
        if not e.deps:
            on = (e.gpu,) if hasattr(e, "gpu") else tuple(getattr(e, "group", ()))
            deps += tuple(idle[g] for g in on if g in idle)
        ne.deps = deps
        out.events.append(ne)
    return out


def _span(res, gpus, t0=0.0):
    end = max(
        (
            res.end[e.id]
            for e in res.trace.events
            if e.id in res.end
            and (
                (hasattr(e, "gpu") and e.gpu in gpus)
                or (not hasattr(e, "gpu") and set(getattr(e, "group", ())) & gpus)
            )
        ),
        default=0.0,
    )
    return end - t0


def mixed_rows(oversubs=(1.0, 2.0, 4.0), boots=8):
    cp, net, gpu, sched = run.build(
        calibrated(baseline(**{"system.gpus": 16, "system.topology": "b200x16"}))
    )
    sched = replace(sched, serialize_collectives=False)
    fhe_map = {g: (g // 8) * 16 + g % 8 for g in range(16)}  # servers 0, 2
    gpt_map = {g: (1 + 2 * (g // 8)) * 8 + g % 8 for g in range(16)}  # servers 1, 3
    gpt = Trace(cp)
    simai_import.build(
        gpt, SIMAI_DIR / AICB_FILES["GPT-13B"], dp=2, passes=1, skip_unsupported=True
    )
    fhe = Trace(cp)
    for _ in range(boots):
        bootstrap_cerium.bootstrap(fhe)
    fhe_gpus = set(fhe_map.values())
    gpt_gpus = {gpt_map[g] for g in range(16)}
    rows = []
    for o in oversubs:
        c = Cluster(servers=4, servers_per_leaf=2, spines=2, oversubscription=o)
        g_alone, _ = schedule_on_cluster(
            merge_traces([(gpt, gpt_map)], cp), net, gpu, sched, c
        )
        dp_start = min(
            g_alone.start[e.id]
            for e in g_alone.trace.comm_events
            if "/dp/" in e.scope and e.id in g_alone.start
        )
        fhe_d = _delayed(merge_traces([(fhe, fhe_map)], cp), dp_start, fhe_gpus)
        f_alone, _ = schedule_on_cluster(fhe_d, net, gpu, sched, c)
        both = merge_traces([(fhe_d, 0), (merge_traces([(gpt, gpt_map)], cp), 0)], cp)
        shared, info = schedule_on_cluster(both, net, gpu, sched, c)
        fa, fs = _span(f_alone, fhe_gpus, dp_start), _span(shared, fhe_gpus, dp_start)
        ga, gs = _span(g_alone, gpt_gpus), _span(shared, gpt_gpus)
        for job, a, s in (
            ("FHE bootstraps (P = 16)", fa, fs),
            ("GPT-13B training", ga, gs),
        ):
            rows.append(
                {
                    "job": job,
                    "oversubscription": o,
                    "basis": "Cerium bootstrap lowering + AICB file; placement assumed",
                    "bootstraps": boots if job.startswith("FHE") else "",
                    "alone_ms": a / 1e3,
                    "shared_ms": s / 1e3,
                    "slowdown": s / a,
                    "passes": info["passes"],
                }
            )
        print(f"mixed {o}:1  FHE {fs / fa:.3f}x  GPT {gs / ga:.3f}x", flush=True)
    return rows


# -- plots ------------------------------------------------------------------------------


def plot_enc(out, rows):
    cap = num(rows[0], "capacity_GiB")
    plt, fig, ax = fig_col(2.2)
    for name in MODEL_LABEL:
        rs = [r for r in rows if r["model"] == name]
        if not rs:
            continue
        xs = [num(r, "servers") for r in rs]
        ax.plot(
            xs,
            [num(r, "gpu_GiB_weights_resident") for r in rs],
            "-o",
            color=MODEL_COLOR[name],
            markersize=3,
            lw=1.2,
            label=MODEL_LABEL[name],
        )
        ax.plot(
            xs,
            [num(r, "gpu_GiB_weights_resident_cerium_packing") for r in rs],
            ":",
            color=MODEL_COLOR[name],
            lw=1.2,
        )
    ax.axhline(cap, color=TEXT, lw=0.8, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    xs = sorted({int(num(r, "servers")) for r in rows})
    ax.set_xticks(xs, [str(s) for s in xs])
    top = max(num(r, "gpu_GiB_weights_resident") for r in rows)
    yt = [
        t
        for t in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)
        if t <= top * 1.5
    ]
    ax.set_yticks(yt, [f"{t:,}" for t in yt])
    ax.minorticks_off()
    ax.text(
        xs[0],
        cap * 1.1,
        f"B200 HBM, {cap:.0f} GiB usable",
        fontsize=6.5,
        color=TEXT,
        va="bottom",
        ha="left",
    )
    ax.set_xlabel("Pipeline stages (8-GPU B200 servers)", loc="right")
    ax.set_ylabel("GiB per GPU")
    ax.grid(True, which="major", color=GRID, lw=0.5)
    h, lab = ax.get_legend_handles_labels()
    h.append(ax.plot([], [], ":", color=TEXT, lw=1.2)[0])
    lab.append("Cerium packing")
    legend_top(ax, 2, h, lab, fontsize=6.5)
    save_fig(fig, out / "fig_e12_enc_memory.pdf")
    plt.close(fig)


def plot_fhe(out, rows):
    n = len(rows)
    h = 0.55 + 0.17 * n
    plt, fig, ax = fig_col(h)

    def label(r):
        m = r["network_model"]
        if m.startswith("flow"):
            tail = f", {num(r, 'nic_GBps') * 8:.0f}G"
            return r["config"] + tail + (", rings only" if m == "flow ring" else "")
        if m == "L1 analytic":
            return r["config"]
        return (
            r["config"]
            + ", "
            + {
                "L1 nccl_like": "L1 1-channel rings",
                "L1 hierarchical": "L1 hierarchical",
                "L1 best": "L1 best",
            }.get(m, m)
        )

    labels = [label(r) for r in rows]
    colors = [NAVY if r["network_model"].startswith("L1") else BRICK for r in rows]
    ys = range(n)
    ax.barh(ys, [num(r, "bootstrap_ms") for r in rows], color=colors, height=0.6, **BAR)
    for y, r in zip(ys, rows):
        ax.text(
            num(r, "bootstrap_ms") + 0.1,
            y,
            f"{num(r, 'bootstrap_ms'):.2f}",
            va="center",
            fontsize=6.5,
            color=TEXT,
        )
    ax.set_yticks(list(ys), labels)
    ax.set_ylim(n - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Bootstrap time (ms)", loc="right")
    ax.set_xlim(0, max(num(r, "bootstrap_ms") for r in rows) * 1.18)
    ax.grid(axis="y", visible=False)
    hs = [
        plt.Rectangle((0, 0), 1, 1, color=NAVY, **BAR),
        plt.Rectangle((0, 0), 1, 1, color=BRICK, **BAR),
    ]
    legend_top(ax, 2, hs, ["L1 analytic", "flow model"], fontsize=6.5)
    save_fig(fig, out / "fig_e12_fhe_tp.pdf")
    plt.close(fig)


def plot_plain(out, rows):
    plt, fig, ax = fig_col(2.0)
    colors = (NAVY, BRICK, TEAL, PLUM)
    # 4:1 is not drawn: it equals 1:1 here (a rail-aligned DP ring crosses the spine
    # on 2 of its hops, each channel at NIC / channels); see plain_llm.csv
    styles = {"rail 1:1, 200G": "-", "rail 1:1, 400G": "--"}
    for (label, _), col in zip(AICB_FILES.items(), colors):
        for fab, ls in styles.items():
            rs = sorted(
                (r for r in rows if r["model"] == label and r["fabric"] == fab),
                key=lambda r: num(r, "gpus"),
            )
            if rs:
                ax.plot(
                    [num(r, "gpus") for r in rs],
                    [num(r, "vs_compute") for r in rs],
                    ls,
                    marker="o",
                    markersize=3,
                    color=col,
                    lw=1.2,
                    label=label if ls == "-" else None,
                )
    ax.set_xscale("log", base=2)
    gs = sorted({int(num(r, "gpus")) for r in rows})
    ax.set_xticks(gs, [str(g) for g in gs])
    ax.minorticks_off()
    ax.set_xlabel("GPUs (A100-class, data parallel x tp)", loc="right")
    ax.set_ylabel("Iteration / compute")
    ax.grid(True, color=GRID, lw=0.5)
    h, lab = ax.get_legend_handles_labels()
    h.append(ax.plot([], [], "--", color=TEXT, lw=1.2)[0])
    lab.append("400G NICs")
    legend_top(ax, 3, h, lab, fontsize=6.5)
    save_fig(fig, out / "fig_e12_plain_llm.pdf")
    plt.close(fig)


def plot_mixed(out, rows):
    plt, fig, ax = fig_col(1.6)
    jobs = list(dict.fromkeys(r["job"] for r in rows))
    os_ = sorted({num(r, "oversubscription") for r in rows})
    w = 0.38
    for j, (job, col) in enumerate(zip(jobs, (BRICK, OCHRE))):
        xs = [i + (j - 0.5) * w for i in range(len(os_))]
        vals = [
            num(
                next(
                    r
                    for r in rows
                    if r["job"] == job and num(r, "oversubscription") == o
                ),
                "slowdown",
            )
            for o in os_
        ]
        # bars rise from 1.0 (no slowdown), so a 1.00x job has no bar, only its label
        ax.bar(
            xs,
            [v - 1.0 for v in vals],
            bottom=1.0,
            width=w,
            color=col,
            label=job,
            **BAR,
        )
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.002, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.axhline(1.0, color=TEXT, lw=0.8)
    ax.set_xticks(range(len(os_)), [f"{o:.0f}:1" for o in os_])
    ax.set_xlabel("Leaf-spine oversubscription", loc="right")
    ax.set_ylabel("Shared / alone")
    ax.set_ylim(1.0, 1.0 + (max(num(r, "slowdown") for r in rows) - 1.0) * 1.25 + 0.005)
    ax.grid(axis="x", visible=False)
    legend_top(ax, 2, fontsize=6.5)
    save_fig(fig, out / "fig_e12_mixed.pdf")
    plt.close(fig)


def exact_min_servers(rows, cerium_packing=False):
    """Smallest S (any integer, not only STAGES) with keys + plaintexts + live peak
    + weights x ceil(layers / S) <= capacity, from enc_llm.csv's columns."""
    out = {}
    for name in dict.fromkeys(r["model"] for r in rows):
        r = next(x for x in rows if x["model"] == name)
        L, cap = int(num(r, "layers")), num(r, "capacity_GiB")
        res = num(r, "keys_GiB") + num(r, "plaintexts_GiB") + num(r, "live_peak_GiB")
        w = num(r, "weights_per_layer_GiB")
        if cerium_packing:
            w *= CERIUM_WEIGHT_FRACTION / PT_LIMB_FRACTION
        out[name] = next(
            (S for S in range(1, L + 1) if res + w * math.ceil(L / S) <= cap), None
        )
    return out


def add_exact_min_servers(out):
    """Add min_servers_exact* to summary.json from enc_llm.csv (no simulation)."""
    path = out / "summary.json"
    enc = out / "enc_llm.csv"
    if not (path.exists() and enc.exists()):
        return
    rows = read_csv(enc)
    summary = json.loads(path.read_text())
    summary["min_servers_exact"] = exact_min_servers(rows)
    summary["min_servers_exact_cerium_packing"] = exact_min_servers(rows, True)
    path.write_text(json.dumps(summary, indent=2) + "\n")


def plot_all(out):
    for name, fn in (
        ("enc_llm", plot_enc),
        ("fhe_tp", plot_fhe),
        ("plain_llm", plot_plain),
        ("mixed", plot_mixed),
    ):
        p = out / f"{name}.csv"
        if p.exists():
            fn(out, read_csv(p))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--quick", action="store_true", help="small sweeps (smoke test)")
    args = ap.parse_args(argv)
    out = out_dir("e12_scale_out", args.out)
    if args.plot_only:
        add_exact_min_servers(out)
        plot_all(out)
        return
    q = args.quick
    enc = enc_rows(("llama3_8b",) if q else tuple(big_llm.MODELS))
    write_csv(out / "enc_llm.csv", enc)
    check = {} if q else pipeline_check()
    print("pipeline check", check, flush=True)
    fhe = fhe_rows()
    write_csv(out / "fhe_tp.csv", fhe)
    plain = plain_rows(
        (1, 8) if q else DPS, ("rail 1:1, 200G",) if q else tuple(PLAIN_FABRICS)
    )
    write_csv(out / "plain_llm.csv", plain)
    mixed = mixed_rows((4.0,) if q else (1.0, 2.0, 4.0), 2 if q else 8)
    write_csv(out / "mixed.csv", mixed)
    write_meta(
        out,
        "e12_scale_out",
        {
            "capacity_GiB": run.build(calibrated(baseline()))[2].hbm_usable_GiB,
            "pt_limb_fraction": PT_LIMB_FRACTION,
            "cerium_weight_fraction": CERIUM_WEIGHT_FRACTION,
            "nccl_flow_config": NcclFlowConfig().__dict__,
            "aicb_commit": AICB_COMMIT,
            "simai_commit": SIMAI_COMMIT,
            "nccl_constants": NCCL_VERSION,
            "aicb_files_sha256": {
                k: _sha(SIMAI_DIR / f) for k, f in AICB_FILES.items()
            },
            "plain_fabrics": PLAIN_FABRICS,
            "a100_cluster": A100_CLUSTER,
            "quick": q,
        },
        {
            "pipeline_check": check,
            "min_servers": {
                name: min(
                    (
                        int(num(r, "servers"))
                        for r in enc
                        if r["model"] == name and r["fits"]
                    ),
                    default=None,
                )
                for name in {r["model"] for r in enc}
            },
            "min_servers_cerium_packing": {
                name: min(
                    (
                        int(num(r, "servers"))
                        for r in enc
                        if r["model"] == name and r["fits_cerium_packing"]
                    ),
                    default=None,
                )
                for name in {r["model"] for r in enc}
            },
            "fhe_tp": {
                f"{r['config']}, {r['network_model']}, nic {r['nic_GBps']}": r[
                    "bootstrap_ms"
                ]
                for r in fhe
            },
            "mixed": {
                f"{r['job']} {r['oversubscription']}": r["slowdown"] for r in mixed
            },
        },
        argv,
    )
    add_exact_min_servers(out)
    plot_all(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
