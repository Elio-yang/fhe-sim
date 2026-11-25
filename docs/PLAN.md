# Plan: a multi-GPU, network-focused FHE simulator

Goal: extend SimFHE so it shows what an encrypted workload puts on a 4- or 8-GPU fabric:
which collectives, how many bytes and packets, on which links, when, and how much is
hidden behind compute. Then ask what a computable switch could do with that traffic.
The reference system is Cerium (SOSP '26), the current best multi-GPU CKKS framework.

This supports the CS 6457 project "What Can the Switch See?" in direction: the FHE
part of T1 (how secure workloads use the fabric) and the FHE-partial-sums design in T3
(can an untrusted switch aggregate). T2 (cost of confidential computing) appears as a
knob in the network model.

**TL;DR**

- Cerium splits every ciphertext **by RNS limb, round-robin across GPUs**, and
  communicates with exactly three NCCL collectives on `uint32`: AllGather, ReduceScatter
  (sum) and AllReduce (sum). Reductions are **plain integer adds with a lazy mod fix-up
  on the GPU afterwards**. That is exactly the operation an untrusted switch can do on
  ciphertext limbs.
- SimFHE already costs every CKKS operation on one device. What's missing is a per-GPU
  limb split, communication events, a time model, and a network model. The plan adds
  these as new packages and leaves the current single-GPU model unchanged.
- Build in two levels of network detail: an **analytic $\alpha$-$\beta$ (latency-bandwidth) model** first (good enough for
  the Dec 3 presentation), then a **packet-level discrete-event model** of one NVSwitch
  with optional in-switch multicast and reduction.
- LLM workloads (BERT-Base, Llama3-8B) follow Cerium's implementations. Its per-block
  bootstrap counts (83 and 184) give exact ground truth, and published systems (NEXUS,
  THOR, MOAI, Sylph and others) give more targets (Section 6).
- Sanity-check against Cerium's published numbers. Example: bootstrapping on B200 takes
  14.5 / 9.9 / 8.2 / 7.5 ms on 1 / 2 / 4 / 8 GPUs. That poor scaling is itself the
  motivation: the network is the bottleneck.
- **Hardware limits are relaxed.** The simulated switch can do whatever an experiment
  needs. Real products only supply default values.

## 0. Scope and ground rules

This is a course project and research prototype. The aim is to explore and understand,
not to reproduce a product exactly.

- **Mechanisms and trends over exact numbers.** A result like "in-switch reduction cuts
  per-GPU receive traffic by a factor of $P-1$ and removes most exposed communication in phase X" is
  the goal. Matching a measurement to the microsecond is not.
- **The hardware does what we configure.** The switch can multicast and reduce at any
  integer width, mod-aware if we want, at line rate. Buffer size, ALU throughput, latency
  and MTU are knobs. Product limits don't bind us:
  - which data types NVLS supports;
  - which algorithm NCCL picks;
  - whether confidential-computing mode allows in-switch reduction;
  - how many switch chips a DGX has.
- **Real systems only seed defaults.** B200/H100 link speeds and NCCL behavior give
  ballpark starting values and sanity checks.
- **Cerium is a reference, not a spec.** We copy its traffic patterns (limb split, the
  three collectives, size and padding rules) and simplify freely elsewhere: one logical
  switch, idealized collectives, no staging-buffer detail unless an experiment needs it.
  Cerium's own limits, such as serialized collectives and padding, are knobs we can
  switch off to see what they cost.
- **Calibration is a sanity check, not a fit.** The right order of magnitude and the
  right trend across GPU counts is enough.
- **Every assumption is a named config knob,** so each result states what it assumed.

---

## 1. Questions the simulator should answer

1. **Traffic shape.** For one key switch, one bootstrap, and (later) one transformer
   layer: how many collectives of each type, what message sizes, how many bytes per
   link, and how much of it is zero padding?
2. **Latency vs bandwidth.** Which phases are latency-bound (many small collectives,
   e.g. in EvalMod) and which are bandwidth-bound (few large reductions, e.g. in
   CoeffToSlot and SlotToCoeff)?
3. **Exposure.** How much communication is hidden behind compute, and how much stays on
   the critical path? Cerium reports that 58% of GPU-to-GPU communication is hidden for
   a Llama block on 4 B200 GPUs, so 42% is not.
4. **Computable switch.** What do in-switch multicast and reduction save in bytes per
   link, collective steps, exposed time, and GPU SM time? What switch buffer and ALU
   resources do they need?
5. **Sensitivity.** How do the answers change with link bandwidth and latency, packet
   size, topology (NVSwitch vs direct NVLink vs PCIe), GPU count, and link encryption
   (confidential-computing mode)?
6. **What the switch sees.** For each packet: header metadata, and whether the payload is
   ciphertext residues, zero padding, or plaintext.

---

## 2. What Cerium does (the facts this plan builds on)

Sources:
- **Paper:** <https://www.cs.cmu.edu/~dskarlat/publications/cerium_sosp26.pdf>
- **Code:** <https://github.com/CMU-CAOS/Cerium>

Code references below are paths in the Cerium repo. I checked the ones marked (verified) by
reading the source myself; the rest come from a read-only code survey.

### 2.1 Setup and parameters

| Item | Value | Source |
|---|---|---|
| Ring dimension | N = 2^16 (32K complex slots) | paper Section 6.1; `runtime/context.h:30` |
| RNS primes | at most 64 primes, each under 28 bits, stored in **32-bit words** | paper Section 6.1; `benchmarks/*/primes.py` |
| One limb | $N \times 4$ B = **256 KiB** | derived |
| Bootstrap | ModRaise to level 51 (= 18 + 33); CoeffToSlot in 4 BSGS stages; EvalMod = degree-30 Chebyshev + 3 double-angle steps; SlotToCoeff in 3 stages | (verified) `benchmarks/bootstrap_32K/bootstrap.py:366-420` |
| GPU counts | only 1, 2, 4 or 8 | (verified) `runtime/cuda/nccl_ops.cu:202-205` |
| Hardware | DGX A100 / H100 / B200 (SXM, NVSwitch); 1.1-2.0 TB host memory | paper Section 6.1 |

### 2.2 How work is split across GPUs

- **By limb.** Limb *i* of every polynomial lives on GPU `i % P`
  (`compiler_partition.cc:449-452`). Special-prime (P) limbs are either copied on every
  GPU (`Ext`) or split round-robin (`Ext_Split`) (`compiler/backend/terms.h:631-795`).
- **By task, on top of that.** The DSL runs independent work on aligned subgroups of
  GPUs (`CeriumStream`, `Partition`). For example, bootstrapping runs EvalMod as
  **2 streams of P/2 GPUs** (verified: `bootstrap.py:185-189`). ResNet puts each block of output
  channels on one GPU, and Llama splits the QKV weight columns.
  - Moving a value between subgroups becomes an AllGather.
  - A sum across subgroups becomes a ReduceScatter (`compiler_partition.cc:63-95,157-264`).

### 2.3 The three collectives and what triggers them

(verified) All NCCL calls are in `runtime/cuda/nccl_ops.cu:245-341` and all use `ncclUint32`.

| IR op | NCCL call | Triggered by |
|---|---|---|
| `drm` | AllGather | **Broadcast key switching** (rotation, relinearization, conjugation, hoisted baby steps): an INTT, then the input polynomial is all-gathered, then everything else is local. Also **Rescale / DoubleRescale** (the last 1-2 limbs of ct0 and ct1), and **bootstrap ModRaise** (all of ct0 and ct1). |
| `ags` | ReduceScatter(sum) + mod fix-up kernel | **Aggregation key switching** (giant steps of `BsgsMulAcc`, `RotAcc`, and others): each GPU computes a partial result from its own limbs, accumulates over every giant-step rotation, then one ReduceScatter of ct0 and ct1. |
| `ard` | AllReduce(sum) + mod fix-up kernel | Produced only by a compiler rewrite that replaces "ReduceScatter, then an optional INTT, then AllGather" with one AllReduce (paper Fig. 8, Section 4.7.1; `compiler_fusion.cc:439-620`). (verified) It is off by default (`CERIUM_CROSS_CHIP_OPTIMIZE=0`) and turned on only by the bootstrap and ResNet benchmarks. |

**The reduction arithmetic.** (verified) `runtime/execution/device_utils.cu`:
`_copy_from_nccl_buffer_with_mod_` takes the uint32 sum NCCL produced and applies up to
9 conditional subtractions of q. So the network only ever performs **integer addition**
on residues. With 28-bit primes, $P \cdot q < 2^{32}$ holds up to P = 16, so the sum never
overflows. This is the basis for an untrusted switch doing FHE aggregation.

### 2.4 Message-size rules

These come from the code (verified in `compiler/backend/cuda_kernel.cc:715-722,815-821`
and in the `device_utils.cu` padding code).

- Every rank sends **$N \cdot m$ uint32 words**.
  - For AllGather and ReduceScatter, m is the **largest** number of limbs any single
    rank holds.
  - For AllReduce, m is the destination's full limb count.
- **Ranks with fewer limbs send zeros.** In a rescale, the dropped limb lives on one
  GPU, yet every rank sends a full chunk, so $(P-1)/P$ of the AllGather is padding.
- (verified) The staging buffer holds **64 limbs per rank** (N * 64 * P words,
  `runtime/execution/evaluator.cpp:49-53`), and debug builds assert
  `size < NCCL_BUFFER_MAX_LIMBS` (64): on the P * m gathered slots for AllGather
  (`:1186,1213`), on the m output slots for ReduceScatter and AllReduce (`:1293,1408`).
  Cerium never splits a collective; release builds (the default) compile the asserts
  out. The simulator's knob `max_limbs_per_collective` defaults to 63 limbs per rank,
  and splitting a larger call (`cap_policy = split`) is our assumption.
- Independent collectives with the same opcode are merged into one call by horizontal
  fusion (`kernel_instruction.h:2358-2372`).

**Worked sizes** (derived from the rules above, for L = 51 and N = 2^16; the simulator
must reproduce these):

| Operation | Collective | Chunk m at P = 2 / 4 / 8 | Ring traffic per GPU at P = 8 | With a switch feature at P = 8 |
|---|---|---|---|---|
| Broadcast key switch (1 polynomial) | AllGather | 26 / 13 / 7 limbs | sends 49 limbs = 12.25 MiB | multicast: sends 7 limbs = 1.75 MiB |
| Aggregation key switch (ct0 + ct1) | ReduceScatter | 52 / 26 / 14 limbs | sends 98 and receives 98 limbs (24.5 MiB each way), 7 steps | in-switch reduce: same send, receives 14 limbs = 3.5 MiB, 1 step |
| Rescale (last limb of ct0 + ct1) | AllGather | 2 limbs | sends 14 limbs = 3.5 MiB, on average **87.5% zeros** | multicast from the owning GPU: only the owner sends, 2 limbs |

For scale: B200 NVLink gives about 900 GB/s per direction per GPU. At that rate,
12.25 MiB takes about 14 us and 24.5 MiB about 29 us. The paper notes that each
collective also costs several us of synchronization on top (Section 4.7).

### 2.5 Scheduling and overlap, as implemented

- **CUDA-graph mode.** Each collective becomes three graph nodes: copy into the staging
  buffer, the NCCL call, and copy out. Graph edges follow data dependencies only, so
  compute can overlap with communication.
- (verified) **Collectives on one GPU still run one after another.** They are chained through
  false dependencies on the shared staging buffer (`prev_nccl`,
  `function_execution.cpp:703,892-943`), so two collectives never overlap each other.
- (verified) **NCCL settings never take effect.** The code builds an NCCL config
  (`blocking=0, collnetEnable=1, minCTAs=32`) but the communicator constructor passes
  `nullptr` instead (`nccl_ops.cuh:52-54`). So NCCL defaults apply, and **CollNet
  (in-network reduction) is not enabled**.
- (verified in NCCL 2.32) **NVLS might still be used.** NCCL's NVLS path accepts
  `uint32` and `int32` Sum (`ncclNvlsSupported`, `src/include/device.h`), and
  `NCCL_NVLS_ENABLE` defaults to auto. So on H100/B200 servers, Cerium's AllReduce and
  ReduceScatter calls could already be reduced inside the NVSwitch whenever NCCL's
  tuner predicts that is faster. Only a real run (`NCCL_DEBUG=INFO`) would show it; the
  simulator treats it as a knob.
- **Communication uses GPU cores.** NCCL kernels occupy SMs that FHE kernels could
  otherwise use. An in-switch reduction would free that capacity.

### 2.6 Keys and host traffic

- **Broadcast keys:** the Q part is split by limb across GPUs; the special part is copied
  on every GPU.
- **Aggregation keys:** split by digit, so each GPU stores the keys for its own digits.
  - Number of digits (verified, `keyswitch_digits.cc`, which returns
    (dnum_glo, dnum_loc); K = ceil(ceil(L / dnum_loc) / dnum_glo) special limbs,
    `compiler_keyswitch.cc:69-99,199-227`). At L = 51:
    - broadcast: (1, 4), so dnum = 4 and K = 13, for every P and sub-group size;
    - aggregation: (8, 1) on 8 GPUs, so 8 global digits and K = 7 (only at P = 8);
      (4, 1) at P = 4 and (2, 2) at P = 2, both K = 13; (16, 1) at P = 16, K = 4.
    The full tables are in `simfhe/multigpu/_cerium_digit_tables.py`.
  - Keys are loaded once at setup (`function_io.cpp:778-821`) and never streamed during a
    run.
- **Host-to-GPU traffic during a run:** only Llama's plaintext weights. They are 982 GB
  after Cerium's 119x compression and are prefetched on a separate stream, with 99% of
  the transfer hidden (paper Sections 6.5.4 to 6.5.6).

### 2.7 Published numbers for sanity checks

| Target | Value | Source |
|---|---|---|
| Bootstrap, B200, 1/2/4/8 GPUs | 14.5 / 9.9 / 8.2 / 7.5 ms | Table 1 |
| Bootstrap, H100 | 19.5 / 13.7 / 10.6 / 9.7 ms | Table 1 |
| Bootstrap, A100 | 34.2 / 22.5 / 17.9 / 16.5 ms | Table 1 |
| Multi-GPU optimization steps (B200 bootstrap) | Cinnamon-style single stream: **1.2x slower** than 1 GPU; with Cerium scheduling: 1.45x faster than 1 GPU; with communication-reduction passes: a further 1.18x and **44% fewer bytes** | Section 6.5.6, Fig. 13a |
| BERT-Base, B200, 1/2/4/8 GPUs | 28.3 / 19.6 / 10.8 / 8.8 s (997 bootstraps) | Table 1, Section 6.1 |
| Llama3-8B prefill, B200 | 241 / 147 / 71 / 43 s (5,890 bootstraps) | Table 1, Section 6.1 |
| Llama block on 4 B200 GPUs | 99% of host-to-GPU traffic hidden; 58% of GPU-to-GPU traffic hidden | Section 6.5.6 |
| Kernels per bootstrap | 472 (Cerium) vs 1,490 (Cheddar) | Section 6.5.2 |
| Confidential-computing cost (cited in the proposal) | NCCL all-reduce on 4 B200 GPUs drops from 185 to 156 GB/s; NVLS unavailable | asad2026blackwell |

---

## 3. SimFHE today vs what's needed

| Capability | SimFHE now | Needed |
|---|---|---|
| Per-operation cost | Yes: modular ops + DRAM bytes, for one device | keep; reuse as the per-GPU compute cost |
| Parameters | 50-bit limbs; `size_in_bytes = N*limbs*logq/8` | Cerium preset: N = 2^16, 28-bit primes stored in **4-byte words**, L = 51, separate CoeffToSlot and SlotToCoeff stage counts |
| Time | No: counts and cycle estimates only (cycle totals now sum correctly) | rough roofline time per kernel, sanity-checked against Cerium |
| Multi-GPU | No | limb ownership `i % P`, task subgroups, communication events |
| Network | No | topology, collective algorithms, analytic and packet-level models, switch features |
| Scale | one tree node per call (~7.6K per bootstrap) | event traces with repeat counts (BERT/Llama come later) |
| Output | text tables | event trace (JSON/CSV), per-link statistics, Perfetto timeline |

---

## 4. Design

### 4.1 Pipeline

1. **Workload builder** (Cerium-style), e.g. `bootstrap_cerium(P=8)`. It uses SimFHE's
   per-operation costs for compute.
2. **Per-GPU event trace:** `ComputeEvent(gpu, stream, kind, limbs, ops, dram_bytes, deps)`
   and `CommEvent(group, collective, m_limbs, real_limbs, prime_ids, deps)`.
3. **Collective expansion:** each collective becomes point-to-point transfers
   `(src, dst, bytes, step)` for the chosen algorithm (`ring`, `direct`,
   `switch_multicast` or `switch_reduce`).
4. **Network model:** L1 analytic $\alpha$-$\beta$ model (fast), or L2 packet-level
   discrete-event simulation (packets, queues, switch).
5. **Executor / scheduler:** a compute stream and a comm stream per GPU, dependencies and
   overlap, plus optional "as implemented" rules (serialized collectives, staging copies).
6. **Outputs:** one interval log plus a per-run directory (config, summary,
   per-collective, per-link, switch, timeline). Figures and sweeps are built from it
   (Section 7).

### 4.2 Event and packet formats

**`CommEvent`** fields:
- `id`, `gpu_group` (e.g. `[0..7]` or `[0..3]`), and `collective`
  (`allgather | reducescatter | allreduce`)
- `chunk_limbs` (m) and `real_limbs` per rank (padding = `chunk_limbs - real_limbs`)
- `prime_ids` per limb, which an FHE-aware switch needs
- `origin` (`bcast_ks | agg_ks | rescale | modraise | cross_partition`)
- `deps`

**`Packet`** fields, for the packet-level model:
- `src`, `dst` (unicast) or `mcast_group`; `flow` / `collective_id`; `chunk`; `offset`
- `payload_bytes`; `prime_id`
- `kind` (`ciphertext | zero_pad | plaintext | key | weight`)
- `encrypted_on_link` (for the confidential-computing knob)

The `kind` field directly answers "what can the switch see?" for each packet.

### 4.3 Turning operations into events (mirroring Cerium)

| Operation | Compute on each GPU | Communication |
|---|---|---|
| Broadcast key switch at level L | INTT of the local $\lceil L/P \rceil$ limbs; ModUp to the local limbs plus all K special limbs (repeated on every GPU); key multiply; ModDown | 1 AllGather of one polynomial ($m = \lceil L/P \rceil$) |
| Hoisted baby steps | as above, with one ModUp shared by all baby-step rotations | 1 AllGather shared by the group |
| Aggregation key switch over g giant steps | local ModUp from own limbs; multiply-accumulate over g rotations on the full basis; local ModDown | 1 ReduceScatter of ct0 + ct1 |
| Rescale / DoubleRescale | INTT of the dropped limb(s), then local subtract and scale | 1 AllGather; only the owner has real data |
| ModRaise | local | AllGather of ct0 + ct1 |
| ReduceScatter then AllGather | none | optionally 1 AllReduce (Cerium's Fig. 8 rewrite) |

The bootstrap builder follows `bootstrap_32K/bootstrap.py`, using its exact baby/giant
step lists for each stage, with EvalMod in 2 streams of P/2 GPUs. Compute cost per event
comes from the existing SimFHE functions (`simfhe/evaluator.py`), evaluated at the local
limb count.

### 4.4 Compute-time model

- Time per kernel = max(DRAM bytes / effective bandwidth, ops / effective throughput).
- Add a fixed per-kernel launch/graph cost (configurable; Cerium's bootstrap uses 472
  kernels).
- Set a single scale factor so the 1-GPU B200 bootstrap takes about 14.5 ms, then check
  that the 2/4/8-GPU predictions follow the same trend as 9.9/8.2/7.5 ms. The right
  order of magnitude and shape is enough.
- Optional knob: SMs taken by NCCL during a collective, which slows compute that overlaps
  with it.

### 4.5 Network models

Three levels of detail, all writing the same output tables (Section 5.3 gives the
formulas and constants):

- **L1 analytic (Milestone A).** For each collective and algorithm, compute the bytes on
  each link and the number of steps.
  - Time = steps $\cdot \alpha$ + (bytes on the busiest link) / $\beta$, plus per-collective synchronization.
  - This is fast enough for sweeps.
- **L1.5 chunk-level, congestion-aware.** Collectives are expanded into chunks that walk
  a route; each link is a first-in-first-out queue and every hop costs
  latency + size / bandwidth (as in ASTRA-sim's congestion-aware backend). This captures
  contention between collectives that run at the same time, such as EvalMod's two
  streams, without packet-level cost.
- **L2 packet-level (Milestone B).**
  - A discrete-event simulator built on `heapq`, with no extra dependency.
  - Messages are split into packets (MTU is a knob). Each port has an output queue with
    credit-based flow control, and the switch has a crossbar.
  - Records per-link and per-port time series, queue occupancy, packet latency, and a
    packet log (CSV).

### 4.6 Topologies

See Section 5: building blocks, presets for 2 to 16+ GPUs, collective algorithms and
their knobs.

### 4.7 The computable switch

All features below are **assumed to be buildable**. The simulator reports what each one
would cost the switch, not whether today's products support it.

| Feature | What it does | Saves | Resources reported |
|---|---|---|---|
| F1 multicast | one packet in, $P-1$ out (AllGather, rescale broadcast, ModRaise) | up to $P-1$ times less sending per GPU; 1 step instead of $P-1$ | replication; group table |
| F2 integer-add reduction | sums packets for the same chunk from P GPUs (ReduceScatter / AllReduce); **the result is the same as Cerium's**, since the GPU still does the mod fix-up | $P-1$ times less receiving per GPU for ReduceScatter; fewer steps; no NCCL reduction kernels on SMs | uint32 adders at line rate; a buffer for partial sums (sized by arrival skew) |
| F3 mod-aware reduction | as F2, but the switch reduces mod q using a prime table indexed by the packet's `prime_id` | removes the $P \cdot q < 2^{32}$ limit (more GPUs, wider primes) and the fix-up kernel | 64-entry prime table; compare and subtract |
| F4 padding elimination | forwards only real limbs (e.g. rescale) | up to $(P-1)/P$ of rescale bytes | knows which chunks are real; a software ncclBroadcast could also do this |
| F5 (exploratory) in-switch basis conversion | multiply-accumulate by constants, so part of ModUp/ModDown happens in the switch | to be measured | multipliers; constant tables |

Every feature can be turned on or off. Switch-side cost estimates (buffer bytes, adds per
second) are reported for each run. Buffer occupancy as a function of arrival skew needs
L2.

### 4.8 Security knobs: what the switch sees

- **Confidential-computing mode:** per-link encryption adds latency plus a throughput cap
  from the crypto engine, and NVLS is turned off. Use the 185 to 156 GB/s
  all-reduce numbers as the default cost.
- **What-if:** "FHE flows exempt from link encryption." Ciphertexts are already
  encrypted, so in-switch reduction could stay on in confidential-computing mode. The
  simulator simply allows it.
- **Untrusted switch:** it sees headers plus RNS residues of ciphertexts, or zeros. FHE
  traffic is **data-oblivious**: sizes and timing depend only on the program, which
  Cerium's threat model treats as public. The switch could still **corrupt** sums.
  Integrity is out of scope, as it is in Cerium.

### 4.9 Code layout

New packages go under `simfhe/`, next to the existing single-GPU model, which stays
unchanged and keeps supplying per-operation costs.

```
simfhe/
  multigpu/
    cerium_params.py   # N=2^16, 28-bit primes / 4-byte words, L=51, dnum and K tables, P in {1,2,4,8,16}
    limbs.py           # ownership i % P, chunk size m, padding, prime ids
    events.py          # ComputeEvent, CommEvent, Packet; JSON/CSV writers
    lowering.py        # bcast_ks, agg_ks, rescale, double_rescale, modraise, AllReduce merge
    gpu_model.py       # roofline time per ComputeEvent (Section 4.4), GPU presets
  netsim/
    topology.py        # building blocks and presets (Section 5.1)
    collectives.py     # algorithms (Section 5.2); produces transfers and steps
    analytic.py        # L1 timing per collective: NCCL model or alpha-beta, nccl_like choice
    scheduler.py       # list scheduler (compute stream, comm stream per GPU)
    chunked.py         # L1.5 congestion-aware chunk model
    packet.py          # L2 discrete-event packet model (Milestone B)
    switch.py          # forward, multicast, reduce (int add / mod-aware), buffer accounting
    security.py        # link encryption cost, NVLS availability, payload classification
  obs/
    log.py             # the interval log: every busy interval and counter sample
    metrics.py         # all metrics in Section 7.2, computed from the log after the run
    export.py          # run directory: config.json, summary.json, *.csv, timeline.json (Perfetto)
    plots.py           # the standard figures in Section 7.4 (matplotlib)
    sweep.py           # config grid, many runs, one sweep.csv; one-at-a-time, 2-D grids, tornado
  workloads/
    keyswitch_mg.py, bootstrap_cerium.py   # multi-GPU builders (Milestone A)
    transformer.py                         # BERT / Llama builders (Section 6)
configs/baseline_*.json         # named baselines (e.g. 8-GPU B200-like, bootstrap, as-implemented)
experiments/e1_*.py to e8_*.py
tests/test_multigpu_sizes.py    # checks the worked-sizes table in Section 2.4
tests/test_obs_invariants.py    # conservation checks (Section 7.6)
```

### 4.10 Workload inputs and configuration

Three ways to describe a workload, all converted into one internal event graph (per-GPU
compute and collectives with dependencies), so the network, switch and observability
layers never depend on where a workload came from:

| Entry point | Level | Use | Format |
|---|---|---|---|
| Builder API | CKKS ops | FHE workloads in Python (key switch, bootstrap, BERT/Llama, new models) | Python functions |
| Op trace | CKKS ops | replay or edit a workload without code; import from other FHE tools | JSON Lines, one op per line |
| Collective trace | collectives | non-FHE workloads (CC LLM training, MPC openings); Cerium's real logs | JSON Lines, or Chakra ET |

Op traces and builders go through the FHE lowering; collective traces skip it.

```json
{"id": 12, "op": "rotate", "limbs": 34, "ks": "broadcast", "count": 15, "group": "all", "deps": [11], "scope": "CTS.2"}
{"id": 7, "coll": "allgather", "bytes_per_rank": 1835008, "real_bytes": 262144, "group": [0,1,2,3,4,5,6,7], "deps": [6]}
```

Configuration is split as in ASTRA-sim into what runs, on what machine, and how:

```yaml
workload: {type: transformer, model: llama3_8b, seq_len: 128, mapping: cerium}
system:
  gpus: 8
  topology: b200x8
  collective_algorithm: {allgather: ring, reducescatter: switch}
  switch: {F1: true, F2: true, F3: false, F4: false}
  security: {cc_mode: false, fhe_flows_exempt: false}
run:
  fidelity: L1
  out: results/llama_p8
  sweep: {system.gpus: [2, 4, 8], system.switch.F2: [false, true]}
```

Run with `python -m simfhe.run <config.yaml>`. Input is YAML (adds PyYAML); every run
writes its fully resolved config as JSON next to its results.

---

## 5. Topologies and collective algorithms

Goal: run the same FHE trace on 2, 4, 8, 16 or more GPUs with different fabrics and
collective algorithms, to see how topology changes what the collectives cost and what a
computable switch is worth.

Sources read in this session (Section 11): NCCL 2.32 (tuning model and topology code),
nccl-tests (bandwidth definitions), ASTRA-sim (collective algorithms, analytical network
backend) and SimAI (NVLS model). "(verified)" means checked in the source.

### 5.1 Building blocks and presets

As in ASTRA-sim, a topology is a list of dimensions. Each dimension is one building block
with its own size, link bandwidth and latency, so two 8-GPU servers form
`[Switch(8), Switch(2)]`.

| Block | Hops between two GPUs | Typical system | Notes |
|---|---|---|---|
| Switch | 2: GPU, switch, GPU (verified, ASTRA-sim) | NVSwitch in DGX/HGX H100 and B200 | the only block where switch features F1-F5 apply |
| FullyConnected | 1 (verified) | direct NVLink mesh, e.g. 4 GPUs | each GPU's bandwidth is split over its $P-1$ peers |
| Ring | the shorter way around, $\min(d, P-d)$ (verified) | NVLink rings; a 2-D torus is `[Ring, Ring]` | many hops, no switch |
| PCIe tree | 2 to 4, through PCIe switches and the host bridge | PCIe-only servers | low-bandwidth baseline; also the host link |

Presets (every value is a knob; bandwidth is per GPU per direction):

| Preset | Shape | Link bandwidth | Notes |
|---|---|---|---|
| `b200x8` | Switch(8) | 900 GB/s nominal (18 NVLink 5 links); NCCL assumes 40.1 GB/s per link, about 720 GB/s | default |
| `h100x8` | Switch(8) | 450 GB/s nominal (18 NVLink 4 links); NCCL assumes 20.6 GB/s per link, about 370 GB/s | |
| `mesh4` | FullyConnected(4) | each pair gets a share of the GPU's NVLink bandwidth | no switch |
| `ring8` | Ring(8) | one link to each neighbor | worst case for hop count |
| `pcie8` | PCIe tree | about 64 GB/s nominal for Gen5 x16; NCCL derives 48 GB/s | low-bandwidth baseline |
| `b200x16` | `[Switch(8), Switch(2)]` | NVLink inside a server; about 50 GB/s per GPU NIC (400 Gb/s) between servers | scale-out, context only |
| `nvl16`, `nvl32`, `nvl64` | Switch(16/32/64) | as `b200x8` | what-if: one larger NVLink domain |

GPU sub-groups (Cerium's `CeriumStream` and `Partition`) are aligned contiguous blocks of
$P/2, P/4, \ldots$ GPUs (verified, `nccl_ops.cu`). A `group_placement` knob also allows
strided groups, which matters once a group spans servers or ring segments.

### 5.2 Collective algorithms

$P$ is the number of GPUs in the group. $S$ is the collective's full buffer, as
nccl-tests defines it: the gathered output for AllGather, the full input for
ReduceScatter, and the buffer for AllReduce. "Send" and "recv" are bytes per GPU.

| Algorithm | AllGather | ReduceScatter | AllReduce | Needs |
|---|---|---|---|---|
| Ring | $P-1$ steps; send = recv = $(P-1)S/P$ | as AllGather | $2(P-1)$ steps; send = recv = $2(P-1)S/P$ | any topology |
| Direct (one shot) | 1 step: $P-1$ concurrent sends of $S/P$ | as AllGather | ReduceScatter then AllGather: 2 steps | Switch or FullyConnected |
| Halving-doubling | $\log_2 P$ steps; $(P-1)S/P$ | $\log_2 P$ steps; $(P-1)S/P$ | $2 \log_2 P$ steps; $2(P-1)S/P$ | $P$ a power of two |
| Double binary tree | none | none | about $2 \log_2 P$ steps; each GPU sends about $S$, pipelined | AllReduce only |
| Switch multicast (F1, like NVLS) | 1 step; send $S/P$, recv $(P-1)S/P$ | none | used together with F2 | Switch |
| Switch reduce (F2/F3, like NVLS) | none | 1 step; send $(P-1)S/P$, recv $S/P$ | 2 steps (reduce, then multicast); send = recv = $S$ | Switch |
| Hierarchical (ASTRA-sim `localBWAware`) | per dimension, in reverse order | per dimension | ReduceScatter inside servers, AllReduce across, AllGather inside | multi-dimensional topologies |

Step counts follow NCCL's model (AllReduce $2(P-1)$, AllGather and ReduceScatter $P-1$;
NVLS 2 and 1 steps) and ASTRA-sim's implementations of Ring, Direct, HalvingDoubling and
DoubleBinaryTree (verified, `astraccl/native_collectives/collective_algorithm/`).
AllToAll, not used by Cerium but common in LLM tensor layouts, is $P-1$ concurrent sends
of $S/P$ with Direct, and relayed around the ring otherwise.

Example: on an 8-GPU switch, switch reduce cuts each GPU's AllReduce traffic from $1.75S$
to $S$ in each direction, and the step count from 14 to 2.

### 5.3 Cost models and default constants

The three levels of Section 4.5. The analytic level reuses NCCL's own tuning model, so
its defaults trace back to a real library.

- **NCCL time model** (verified, `src/tuning/tuning_general.cc`): time in us is
  lat + $S$ / (1000 $\cdot$ algBW), where for Ring lat = baseLat + steps $\cdot$ hwLat
  and algBW = busBW $\cdot P$ / steps, with busBW = per-channel bandwidth $\cdot$
  channels.
- **NVLS:** latency 25 us on NVLink; bandwidth = link bandwidth $\cdot$ efficiency
  (Hopper 0.85, Blackwell 0.74), doubled for AllReduce (verified, `src/tuning/nvls.cc`,
  `model.h`).
- **Protocols** trade latency for bandwidth: LL gets 0.5 of the bandwidth, LL128 120/128,
  Simple all of it (verified, `model.h`).
- **Per message** (ASTRA-sim, congestion-unaware, verified): hops $\cdot$ latency +
  size / bandwidth.
- **Per chunk** (ASTRA-sim, congestion-aware, verified): links are first-in-first-out
  queues; each hop costs latency + size / bandwidth.

Default latencies in us (NCCL 2.32 `src/tuning/cost_model.cc`, verified), as
LL / LL128 / Simple:

| Algorithm | baseLat | hwLat, NVLink | hwLat, PCIe |
|---|---|---|---|
| Ring | 6.6 / 14.0 / 8.4 | 0.6 / 1.9 / 3.4 | 1.0 / 2.5 / 5.7 |
| Tree | 6.8 / 14.0 / 8.4 | 0.6 / 1.25 / 4.0 | 1.0 / 1.9 / 4.0 |
| NVLS | 0 | 25 (Simple only) | not available |

Why this matters for FHE: an 8-GPU ring AllReduce with the Simple protocol has a fixed
latency of 8.4 + 14 $\cdot$ 3.4 = 56 us, while the key-switching AllGather of Section 2.4
moves 12.25 MiB, about 14 us at 900 GB/s. For FHE-sized messages the step count matters as
much as the bandwidth, and that is exactly what switch features change.

Bandwidth is reported both ways (verified, nccl-tests `doc/PERFORMANCE.md`):
algBW = $S$ / time, and busBW = algBW $\cdot$ factor, where the factor is $2(P-1)/P$ for
AllReduce, $(P-1)/P$ for AllGather, ReduceScatter and AllToAll, and 1 for Broadcast.

Algorithm choice is a knob: `fixed` (one algorithm per collective type) or `nccl_like`
(pick the lowest predicted time among the enabled algorithms and protocols, as NCCL's
tuner does in `src/tuning/tuning.cc`).

### 5.4 Topology and collective knobs

These join the knob tables in Section 7.5.

| Knob | Default | Range | Tests |
|---|---|---|---|
| `P` | 8 | 2, 4, 8, 16, 32, 64 | scaling; limb parallelism runs out near $P = L$ (51 limbs) |
| `topology` | `b200x8` | presets above, or a custom list of dimensions | fabric shape |
| `dims` | `[Switch(8)]` | list of (block, size, bandwidth, latency) | custom and hierarchical fabrics |
| `link_bw_GBps`, `link_efficiency` | 900, 0.8 | 50-1800, 0.5-1 | bandwidth |
| `links_per_gpu`, `switch_planes` | 18, 1 | 1-18, 1-4 | how NVLinks spread over several switch chips |
| `hop_latency_us`, `switch_latency_ns` | NCCL constants above | 0.1-10 us, 100-1000 ns | latency |
| `collective_algorithm` (per collective type) | ring | ring, direct, halving_doubling, tree, switch, hierarchical, nccl_like | algorithm choice |
| `protocol` | simple | ll, ll128, simple | latency vs bandwidth |
| `channels` | NCCL-like | 1-32 | parallelism inside one collective |
| `chunk_bytes` | 512 KiB (one NCCL Simple step) | 4 KiB-4 MiB | pipelining granularity (L1.5, L2) |
| `group_placement` | contiguous (Cerium) | contiguous, strided | whether sub-groups share links or servers |
| `multi_dim_schedule` | baseline | baseline, local_bw_aware | hierarchical collectives |
| `concurrent_collectives` | 1 per GPU (Cerium as implemented) | 1-8 | overlap between collectives |

### 5.5 Questions for the topology study (experiment E4)

- **E4a, bandwidth curves:** AllGather, ReduceScatter and AllReduce bandwidth vs message
  size for each preset and algorithm at $P$ = 2 to 16, in nccl-tests style. Sanity check
  against the NCCL model and published numbers such as the 185 GB/s 4-GPU B200 all-reduce.
- **E4b, crossover maps:** the fastest algorithm for each ($P$, message size, topology),
  with the message sizes of real FHE traces (E2) overlaid. Shows whether FHE traffic is
  latency-bound or bandwidth-bound on each fabric.
- **E4c, workload vs fabric:** bootstrap and transformer-block time and exposed
  communication for each topology at equal total bandwidth (switch, mesh, ring, PCIe), and
  as $P$ grows.
- **E4d, switch vs bandwidth:** is a computable switch (F1-F3) worth more than extra link
  bandwidth?
- **E4e, scaling limit:** how far limb-level parallelism scales ($P$ up to about $L$)
  before ciphertext-level parallelism is needed, and what that does to traffic.

---

## 6. Transformer and LLM workloads

Goal: simulate encrypted inference of BERT-Base and Llama3-8B prefill (and other models,
by changing shapes), and produce the same compute and traffic traces as for
bootstrapping, at the scale of thousands of bootstraps. The builders follow Cerium, the
only open-source multi-GPU implementation with end-to-end numbers. Layout and
approximation choices are knobs, so other published designs can be approximated too.

### 6.1 How Cerium encrypts a transformer block

Sources: `benchmarks/llama/llama_cerium.py` and `benchmarks/bert_base/bert_cerium.py`
in the Cerium repo, read in this session. The block order, the packing, the softmax-max
rounds and the reciprocal loop were checked in the source; the per-call counts are from
the code survey.

**Common settings.**
- N = 2^16 (32,768 slots) and 28-bit primes.
- Most multiplications use a double rescale (2 primes).
- Before bootstrapping, a ciphertext is mod-switched down to level 2. Modulus raising
  goes to level 52 ("b33", refreshes up to level 21) or 49 ("b35", up to level 16).
- Two real ciphertexts packed as $a + i b$ share one bootstrap ("paired" bootstraps).

**Packing.**
- Activations are row-major, 256 columns per ciphertext, with token $i$ at slots $256i$
  to $256i+255$ (verified, `model_packed.py`).
  - A 128 x 4096 Llama activation is 16 ciphertexts; a 128 x 768 BERT activation is 3.
  - Each Q, K or V ciphertext holds 2 heads.
- Weights: each 128 x 256 block becomes 256 periodic plaintexts (period 256), i.e.
  compressed diagonals. Linear layers use baby-step giant-step with 16 baby and 16 giant
  steps.

**One Llama3-8B block, 128 tokens** (block order verified, `llama_cerium.py:1760-1790`):

| Step | Work | Bootstraps |
|---|---|---|
| RMSNorm (attention) | 16 ciphertexts; $x^2$, rotations to sum, inverse square root (exp-based seed, then 10 Newton steps) | 14 |
| Q, K, V projections | 16 ciphertexts in; 16 Q, 4 K and 4 V out; 8,192 plaintext multiplications per output ciphertext | 0 |
| $QK^T$ | 8 calls of 2 heads each; about 2,083 rotations and 256 ciphertext multiplications per call | 0 |
| Softmax | 8 calls of 2 ciphertexts. Max: 7 tournament rounds of a sign function (4 composed degree-7 polynomials). Exp: $(1 + x/128)^{128}$. Row sum: rotations. Reciprocal: 6 Newton steps | 128 (16 per call) |
| Attention x V | 4 calls; about 1,109 rotations and 512 ciphertext multiplications per call | 0 |
| O projection and residual | 16 to 16 ciphertexts | 0 |
| RMSNorm (FFN) | as above | 14 |
| FFN up and gate | 16 to 56 + 56 ciphertexts | 0 |
| SiLU | 28 calls of 2 ciphertexts; piecewise, with breakpoints at -8, -4 and 4 chosen by sign evaluations, plus degree-2 and degree-6 pieces | 28 |
| FFN down and residual | 56 to 16 ciphertexts | 0 |
| **Total** | | **184 per block; 32 blocks give 5,888 (paper: 5,890)** |

**One BERT-Base layer:** 83 bootstraps (6 on the attention scores, 48 in softmax, 3 + 4
around the first LayerNorm, 12 + 3 around the FFN, 4 + 3 for the second LayerNorm).
12 layers plus the pooler give 997, matching the paper.

**What this means for the network.**
1. **Most bootstraps sit in the nonlinear functions.** Softmax alone accounts for 128 of
   the 184 per Llama block, and each one is a full bootstrap trace from Milestone A.
2. **The matmuls do a lot of rotations but no bootstrapping.** $QK^T$ and attention x V
   alone take about 8 x 2,083 + 4 x 1,109, or about 21,000, rotations per block. Every
   rotation is a key switch: a collective when the work is split by limb, local work when
   it is split by task.
3. **Cerium splits LLM functions mostly by task, not by limb.** For example, $QK^T$ and
   softmax run as 8 streams of 1 GPU (head pairs); projections are split by output
   ciphertext across all GPUs; FFN up and gate use at most 7 GPUs. Traffic is therefore a
   mix of:
   - limb-level collectives inside bootstraps on GPU sub-groups;
   - moving ciphertexts between phases (e.g. every GPU needs all 56 FFN ciphertexts for
     the down projection);
   - streaming weights from host memory.
4. **Weights are large even compressed.** From the packing above (my derivation):
   - About 29 GB per Llama block, or about 940 GB for 32 blocks; the paper reports 982 GB.
     Uncompressed it would be 120 TB (paper: 112 TB).
   - Split over 8 GPUs, each GPU streams about 3.7 GB per block. That takes about 57 ms at
     64 GB/s (PCIe 5). Cerium reports 99% of host-to-GPU transfer hidden.

### 6.2 Other published designs (variants and calibration)

From a literature survey in this session. "(verified)" means checked in the paper text;
Sylph's numbers were reported by the survey but not re-checked.

| System | Venue | Model, tokens | Hardware | Runtime | Bootstraps | What differs |
|---|---|---|---|---|---|---|
| NEXUS | NDSS '25 | BERT-base, 128; Llama-3-8B, 8 | 4x A100 | BERT 37.3 s (amortized over a batch of 32) | at 4 points per layer | ciphertext compression; slot-folding sum and max; sign-based GELU |
| THOR | CCS '25 | BERT-base, 128 | 1x A100 | about 602 s | not found | diagonal-major encoding; ciphertext matmul with BSGS |
| Powerformer | ACL '25 | BERT-base, 128 | 1x A100 | 344.5 s | not found | power function instead of softmax, batch LayerNorm (needs distillation) |
| Rho et al. | ICLR '25 | 2-layer BERT-style model, 128 | RTX 4090 | 26.5 s | not found | LoRA; Gaussian kernel instead of softmax |
| Cinnamon | ASPLOS '25 | BERT-Base, 128 | simulated ASICs, 4/8/12 chips | 3.83 / 2.07 / 1.67 s | about 1,400 (verified) | limb- and program-level parallelism; ring or switch with built-in broadcast and aggregation |
| Cerium | SOSP '26 | BERT-Base and Llama3-8B, 128 | 1-8x B200 | 8.8 s and 43 s on 8x B200 | 997 and 5,890 | Section 6.1 |
| MOAI | ICLR '26 | BERT-base, 128; Llama-3-8B, 8 | H200, A100 | 141 s amortized; 284 s on A100 | 4 per layer + 1 in softmax | column and diagonal packing; softmax and LayerNorm with no rotations |
| THEMIS | arXiv '26 | Llama-3-8B, 128 | 1x H100 | 366.4 s (verified) | not found | feature-major layout; minimax approximations |
| Sylph | arXiv '26 | Llama-3-8B, 128 | 8x RTX PRO 6000; 4x B200 | 20 s; 26 s | not found | different ring degree per operator; weights split across GPUs, with reduce-scatter |

**Ground truth for calibration:**
- **Key switches per BERT layer** (MOAI Table 8, verified): NEXUS more than 18,444;
  THOR 1,874; Powerformer 1,407; MOAI 834.
- **Bootstrap totals:** Cerium 997 and 5,890; Cinnamon about 1,400 for BERT.
- **Per-operator time breakdowns:** NEXUS Table IV (verified bootstrap rows), MOAI
  Tables 4 and 10, THEMIS, Sylph Table 6.

**Contrast with hybrid HE+MPC.** For BERT-base with 128 tokens, BOLT moves 59.6 GB and
BumbleBee 6.4 GB between client and server (BumbleBee Table V), against about 164 MB for
NEXUS. Pure FHE moves the traffic off the WAN and onto the server's GPU fabric.

**Model shapes** (Hugging Face config files):

| Model | Layers | Hidden | Heads | KV heads | FFN | Activation | Norm |
|---|---|---|---|---|---|---|---|
| Llama-3-8B | 32 | 4096 | 32 | 8 | 14336 | SiLU | RMSNorm |
| Llama-2-7B | 32 | 4096 | 32 | 32 | 11008 | SiLU | RMSNorm |
| BERT-base | 12 | 768 | 12 | 12 | 3072 | GELU | LayerNorm |
| GPT-2 small | 12 | 768 | 12 | 12 | 3072 (library default) | GELU | LayerNorm |

### 6.3 Workload builders (`simfhe/workloads/transformer.py`)

- **Configuration:**
  - `ModelConfig`: layers, hidden size, heads, KV heads, FFN size, activation, norm,
    sequence length. Presets for the four models above.
  - `PackingConfig`: columns per ciphertext (256), heads per ciphertext, paired
    bootstraps, weight period, BSGS splits (16, 16).
  - `ApproxConfig`:
    - sign function: four composed degree-7 polynomials;
    - exp: $N$ = 7 for Llama, 6 for BERT;
    - Newton steps: 6 for the reciprocal, 10 for RMSNorm, 6 for LayerNorm;
    - activation breakpoints and piece degrees.
- **Kernels** with closed-form counts taken from Cerium's code: `ct_pt_matmul`,
  `ct_ct_matmul_t` ($QK^T$), `ct_ct_matmul` (attention x V), `softmax`, `norm`,
  `activation`, `bootstrap(kind, paired)`. Each kernel emits CKKS operations at known
  levels. Their compute cost comes from SimFHE, and their communication events from the
  lowering in Section 4.3.
- **Level manager:** bootstraps go where Cerium puts them (default), or automatically
  where a ciphertext runs out of levels (as in DaCapo).
- **Scale:**
  - One block is built once.
  - Identical calls are costed once and carry a repeat count.
  - 32 blocks are 32 copies of one block's trace.
- **Multi-GPU mapping:**
  - `cerium`: the per-function stream table from Cerium's code.
  - `limb_only`: every function split by limb over all P GPUs.
  - `task_only`: whole ciphertexts per GPU.
  - `hybrid`.

  Moving data between phases becomes collectives on the topology of Section 5.
- **Host link:**
  - Weights per block = the sum over matrices of plaintexts x level x $2T$ x 4 bytes.
  - They are streamed over a per-GPU host-link resource, prefetched one block ahead (a
    knob), and overlap compute.

### 6.4 Knobs

These join the tables in Section 7.5.

| Knob | Default | Range | Tests |
|---|---|---|---|
| `model` | `bert_base` | `bert_base`, `llama3_8b`, `llama2_7b`, `gpt2_small`, custom | model size |
| `seq_len` | 128 | 32-512 | attention grows with the square of sequence length |
| `layers_simulated` | 1 (repeated) | 1 to all | simulator runtime |
| `cols_per_ct` | 256 | 128-1024 | packing |
| `bsgs` | (16, 16) | other splits | rotations vs plaintext multiplications |
| `approx` | Cerium | Cerium, NEXUS-like, MOAI-like | cost of nonlinear functions |
| `bootstrap_kind`, `paired` | b33/b35, paired | b33, b35; paired or single | bootstrap cost |
| `placement` | cerium | cerium, auto | bootstrap count |
| `mapping` | cerium | cerium, limb_only, task_only, hybrid | parallelization and traffic mix |
| `weights` | host-streamed for Llama, on GPU for BERT | gpu, host_streamed | host-link traffic |
| `plaintext_compression` | on | on, off | about 100x weight footprint |
| `phase` | prefill | prefill, decode (what-if) | encrypted KV cache, listed as future work in Cerium |

### 6.5 Validation targets

- **Exact:** bootstrap counts (184 per Llama block, 83 per BERT layer, so 5,888 and
  997); plaintext counts per weight matrix.
- **Order of magnitude:**
  - weight footprint (982 GB and 16.6 GB);
  - runtime trend against Cerium Table 1 (BERT 28.3 / 19.6 / 10.8 / 8.8 s; Llama
    241 / 147 / 71 / 43 s on 1/2/4/8 B200);
  - key switches per BERT layer within the 834 to 1,874 range of the systems that MOAI
    compares.

### 6.6 Experiments (E8)

- **E8a:** per-block breakdown by function (ops, key switches, bootstraps, bytes per
  link) for a BERT layer and a Llama block, at P = 1 to 8.
- **E8b:** traffic mix (limb-level collectives in bootstraps, moving ciphertexts between
  phases, host weight streaming) and which link saturates first.
- **E8c:** scaling with sequence length (64 to 512) and model (BERT, GPT-2, Llama-2-7B,
  Llama-3-8B).
- **E8d:** the computable switch (F1-F4) on an LLM block vs on a bootstrap; mappings
  compared (cerium, limb_only, task_only) at P = 4, 8 and 16.
- **E8e (what-if):** one decode step with an encrypted KV cache.

---

## 7. Observability: metrics, outputs, figures, knobs

The simulator exists to be looked at. Every run should be able to answer "where did the
time go, and where did the bytes go" at any level of detail, and every knob should be
sweepable without code changes.

### 7.1 Principles

- **One raw log, everything derived.** The scheduler and network write a single
  *interval log*:
  - busy intervals: `(resource, start, end, label, kind, bytes, ...)`, where resource is
    e.g. `gpu3.compute`, `gpu3.comm`, `link:gpu3_to_sw`, `sw.alu`;
  - counter samples: e.g. `sw.buffer_bytes`, `port5.queue`.

  All metrics, tables and figures are computed from it afterwards, so a new metric never
  needs new instrumentation.
- **Hierarchical labels on everything.** Each event carries a scope path:
  workload, then phase (`ModRaise`, `CTS`, `EvalMod`, `STC`), then stage (`CTS.2`), then
  operation (`agg_ks`, `rescale`), then kernel or collective. Any metric can be grouped at
  any level, which is how breakdown figures are made. This reuses the idea behind
  SimFHE's profiler call tree: a `scope("CTS.2")` context manager pushes labels.
- **Self-describing runs.** Each run writes a directory with the full resolved config,
  the git hash and the random seed, so any figure can be traced back to the run that
  made it.
- **Same schema at both levels.** The analytic model (L1) and the packet model (L2) write
  the same tables, so plots work with either; L2 just fills in more columns.
- **Cheap sweeps.** A sweep is a list of config overrides. It produces `sweep.csv` with one
  row per run: all knobs plus the headline metrics.

### 7.2 Metrics catalog

**A. End to end (one value per run; `summary.json`)**

| Metric | Definition | Why |
|---|---|---|
| makespan | total simulated time | headline |
| per-phase time | ModRaise / CTS / EvalMod / STC (or per layer) | where time goes |
| speedup, efficiency | $T_1/T_P$ and $T_1/(P \cdot T_P)$ | scaling story; compare with Cerium Table 1 |
| breakdown | per-GPU time split into compute, exposed comm, dependency wait, load imbalance, idle (sums to makespan) | the main stacked-bar figure |
| comm hidden fraction | hidden comm time / total comm time | compare with Cerium's 58% |
| critical-path composition | share of the critical path that is compute, comm, sync | what to optimize first |
| total bytes | wire bytes, real (payload) bytes, padding bytes | headline traffic numbers |

**B. Per GPU**
- Busy time and utilization per stream (compute, comm).
- Stall time by cause.
- SM share taken by communication (when that knob is on).
- Bytes sent and received, split into real and padding.
- HBM bytes and modular ops (from SimFHE's counters).
- Static memory per GPU: key bytes, plaintext bytes, peak ciphertext working set.

**C. Per collective (one row each; `collectives.csv`)**
- **Identity:** id, type, origin (`bcast_ks`, `agg_ks`, `rescale`, and so on), scope path, GPU
  group, algorithm.
- **Size:** real bytes, wire bytes, padding fraction, chunk m, number of steps.
- **Timing:**
  - start, end, duration;
  - **latency part** (steps $\cdot \alpha$ + sync) vs **bandwidth part** (bytes / $\beta$), which classifies
    each collective as latency- or bandwidth-bound;
  - exposed time (the part on the critical path).
- **Achieved bandwidth:** algBW = size/time, and busBW using NCCL's convention, so
  results compare directly with nccl-tests numbers such as 185 to 156 GB/s.

**D. Per link, per direction (`links.csv`; time series in `links_ts.csv`)**
- Bytes in total and split by payload kind, collective type and phase.
- Utilization over time (bin size is a knob, default 1 us): average, peak, and time
  spent above 90%.
- **L2 only:** queue depth over time (max, p99), credit stalls, packet latency
  (p50/p99), head-of-line blocking time.

**E. Switch (`switch.csv`)**
- Bytes in and out, and multicast fan-out (bytes out divided by bytes in).
- Reduction:
  - number of adds (and mod operations for F3), and ALU utilization;
  - partial-sum buffer occupancy over time (max, p99);
  - **arrival skew** between the GPUs contributing to the same chunk.
- **What the switch saw:** bytes by payload kind (ciphertext, padding, plaintext, key,
  weight). For pure FHE traffic, plaintext should be 0.

**F. Security**
- Encrypted bytes per link.
- Crypto-engine busy time and utilization.
- Latency added per message.
- Collective algorithm actually used (e.g. "NVLS off, so ring").

**G. Traffic characterization (T1-style)**
- Message-size histogram and CDF per collective type.
- Gaps between collectives (how bursty the traffic is).
- Communication-to-compute ratio per phase.
- Collective counts per phase and operation.
- **Traffic matrix:** bytes between each pair of GPUs, plus GPU-to-switch.

### 7.3 Output files (one directory per run)

| File | Contents | Main use |
|---|---|---|
| `config.json` | every knob after defaults are filled in, git hash, seed | reproducibility |
| `summary.json` | metrics A, plus top-level B/E/F totals | sweeps, tables |
| `intervals.parquet` (CSV fallback) | the raw interval log | anything not foreseen |
| `kernels.csv` | one row per compute event (scope, GPU, limbs, ops, HBM bytes, start, end) | compute breakdown |
| `collectives.csv` | metrics C | traffic and exposure analysis |
| `links.csv`, `links_ts.csv` | metrics D, and the binned time series | utilization heatmaps |
| `switch.csv`, `switch_ts.csv` | metrics E | switch resource figures |
| `traffic_matrix.csv` | $P \times P$ bytes (+ switch) | heatmap |
| `timeline.json` | Chrome/Perfetto trace: one track per GPU stream, per link, plus switch counters | open in ui.perfetto.dev and zoom in |
| `packets.csv` | L2 only; off, sampled, or full | packet-level debugging and figures |
| `sweep.csv` | one row per run of a sweep: knobs + headline metrics | sensitivity plots |

### 7.4 Standard figures (`simfhe/obs/plots.py`)

| ID | Figure | Built from |
|---|---|---|
| Fa | stacked bars: time split into compute / exposed comm / wait / idle, vs P and per phase | summary, intervals |
| Fb | timeline (Gantt) of one bootstrap at P = 8: compute and comm streams, collectives colored by type | intervals (or a Perfetto screenshot) |
| Fc | bytes per phase by collective type, with padding hatched | collectives |
| Fd | message-size CDF per collective type, with the $\alpha$-$\beta$ crossover marking latency- vs bandwidth-bound | collectives |
| Fe | link-by-time utilization heatmap | links_ts |
| Ff | GPU-by-GPU traffic-matrix heatmap | traffic_matrix |
| Fg | switch-feature ladder: baseline, +F1, +F2, +F3, +F4, showing makespan and per-GPU send/receive bytes (like Cerium's Figs. 11 and 13) | sweep |
| Fh | one-knob sensitivity lines: makespan and exposed comm vs link bandwidth, latency, P, MTU | sweep |
| Fi | tornado chart: change in makespan when each knob is halved or doubled, to show which knobs matter most | sweep |
| Fj | 2-D heatmap, e.g. makespan over link bandwidth by latency, or P by bandwidth | sweep |
| Fk | switch buffer occupancy vs arrival skew (L2) | switch_ts, sweep |
| Fl | confidential-computing overhead vs message size (busBW with and without encryption and NVLS) | collectives, sweep |
| Fm | compute breakdown by kernel class (NTT, basis conversion, elementwise, automorphism) per phase | kernels |
| Fn | predicted vs published bootstrap time at P = 1/2/4/8 (sanity check) | sweep + Cerium Table 1 |

### 7.5 Knobs for sensitivity studies

Every knob lives in one config dataclass, serialized to `config.json`, and can be set from
the command line or a sweep file. Defaults describe an "8-GPU B200-like, Cerium
as-implemented" baseline.

**Workload and FHE parameters**

| Knob | Default | Sweep range | Tests |
|---|---|---|---|
| `workload` | `bootstrap` | `keyswitch`, `bootstrap`, `bert_layer`, `llama_block` | traffic mix |
| `P` (GPUs) | 8 | 1, 2, 4, 8 (16 as a what-if) | scaling |
| `logN` | 16 | 15-17 | limb size |
| `L` (levels at ModRaise) | 51 | 30-60 | message sizes |
| `word_bytes` | 4 | 4, 8 | wire efficiency |
| `prime_bits` | 28 | 28-60 | in-switch overflow limit (F2 vs F3) |
| `dnum` (broadcast / aggregation) | Cerium tables | 1-8 | key-switching traffic vs key size |
| bootstrap BSGS plan | Cerium's step lists | other stage counts and baby/giant splits | rotations vs comm |
| `evalmod_streams` | 2 | 1, 2, 4 | task parallelism |

**Partitioning and software (Cerium quirks as switches)**

| Knob | Default | Range | Tests |
|---|---|---|---|
| `ks_scheme` | Cerium mix (broadcast for baby steps, aggregation for giant steps) | all-broadcast, all-aggregation | which key-switching scheme fits which fabric |
| `allreduce_merge` (Fig. 8 rewrite) | on | on/off | Cerium's 44% byte reduction |
| `collective_fusion` | on | on/off | fewer, larger messages |
| `serialize_collectives` | on (as-implemented) | on/off | cost of the shared staging buffer |
| `zero_padding` | on | on/off | wasted bytes |
| `max_limbs_per_collective` | 63 (Cerium's assert, Section 2.4) | 8 to unlimited | message splitting |
| `comm_segments` (split long collectives, paper Section 4.7.2) | 1 | 1-16 | overlap granularity |
| `comm_issue` | as early as possible | in program order | value of reordering |
| `limb_placement` | round-robin | blocked | traffic locality |

**Compute model**

| Knob | Default | Range | Tests |
|---|---|---|---|
| `gpu_preset` | B200-like | H100-like, A100-like | hardware generation |
| `hbm_bw_eff`, `ops_eff` | set by the sanity check | 0.5x to 2x | compute vs comm balance |
| `kernel_launch_us` | ~2 | 0-10 | launch overhead |
| `comm_sm_fraction` | 0 | 0-0.3 | NCCL taking SMs away from compute |

**Network and topology** (the full topology and collective knob list is in Section 5.4)

| Knob | Default | Range | Tests |
|---|---|---|---|
| `topology` | NVSwitch star | direct mesh (4 GPUs), ring, PCIe tree | fabric shape |
| `link_bw_GBps` (per direction) | 900 | 50-1800 | bandwidth sensitivity |
| `link_latency_us` (per hop) | ~1 | 0.1-10 | latency sensitivity |
| `collective_sync_us` | a few | 0-20 | fixed per-collective cost |
| `collective_algorithm` | ring | direct, tree, switch | algorithm choice |
| `mtu_bytes` (L2) | 256 | 64-4096 | packetization |
| `switch_latency_ns` | ~300 | 100-1000 | switch hop cost |
| `port_buffer_bytes` (L2) | large | 64 KiB to unlimited | queueing and backpressure |
| `flow_control` (L2) | credit | credit, none | modeling detail |
| `host_link_bw_GBps` | ~64 (PCIe 5 x16) | 32-450 (C2C) | weight streaming (Milestone C) |

**Computable switch**

| Knob | Default | Range | Tests |
|---|---|---|---|
| `F1` to `F4` (`F5` later) | off | each on/off, and cumulative | feature ladder (Fg) |
| `reduce_width_bits` | 32 | 32, 64 | overflow headroom |
| `reduce_alu_rate` | line rate | 0.25x to 1x line rate | ALU sizing |
| `reduce_buffer_bytes` | unlimited (L1) | swept in L2 | SRAM sizing (Fk) |
| `arrival_skew_us` (L2) | 0 | 0-10 | contributors arriving at different times |

**Security**

| Knob | Default | Range | Tests |
|---|---|---|---|
| `cc_mode` | off | on/off | confidential-computing cost |
| `crypto_bw_GBps`, `crypto_latency_us` | set so 4-GPU all-reduce goes from 185 to 156 GB/s | swept | crypto-engine sizing (T2) |
| `nvls_in_cc` | off | on (what-if) | losing switch features |
| `fhe_flows_exempt` | off | on (what-if) | the "already encrypted" argument |

**Simulation control:** `fidelity` (L1/L2), `time_bin_us`, `packet_log`
(off/sampled/full), `seed`.

**How sensitivity studies are run** (`simfhe/obs/sweep.py`):
1. One knob at a time around a named baseline (Fh).
2. Halve and double each knob, for a tornado chart (Fi).
3. A few 2-D grids for interacting knobs (Fj).
4. Cumulative on/off ladders for features and optimizations (Fg).

Each study is a small JSON file (baseline name + overrides), so a figure is
`python -m simfhe.obs.sweep studies/<name>.json && python -m simfhe.obs.plots <name>`.

### 7.6 Keeping the numbers trustworthy

`tests/test_obs_invariants.py` checks conservation on every workload:
- Bytes sent = bytes received + bytes absorbed by in-switch reduction.
- Per GPU, the time breakdown sums to the makespan.
- Link busy time never exceeds wall time.
- Per-collective bytes match the size rules in Section 2.4.
- L1 and L2 agree on total bytes; only the timing may differ.

---

## 8. Experiments

| # | Question | Main figures |
|---|---|---|
| E1 | Traffic of one key switch (broadcast vs aggregation) at P = 2/4/8 | Section 2.4 table, Fc, Ff |
| E2 | Traffic profile of one bootstrap | Fa, Fb, Fc, Fd, Fe, Fm |
| E3 | Sanity check: predicted bootstrap time at P = 1/2/4/8 vs Table 1; the Fig. 13a steps | Fn, Fa |
| E4 | Topology, collective algorithm and GPU-count study (E4a-E4e, Section 5.5) | Fh, Fi, Fj, plus bandwidth curves and crossover maps |
| E5 | Computable switch, features F1-F4 | Fg, Fe, Ff |
| E6 | Confidential-computing mode vs "FHE flows exempt" | Fl, Fg |
| E7 | Switch buffer and incast (packet-level) | Fk, Fe |
| E8 | BERT layer and Llama block: breakdown, traffic mix, scaling, switch and mapping (E8a-E8e, Section 6.6) | Fa, Fc, Fe, Fg |

---

## 9. Milestones

Work the steps in order. Each step ends with tests, a `docs/STATUS.md` entry, a commit
and a review request (see `docs/WORKFLOW.md`).

**Milestone A: presentation-ready (Nov 24 to Dec 2; presentation Dec 3)**

| Step | Build | Done when | Feeds |
|---|---|---|---|
| A1 | Foundations (`simfhe/multigpu/`): Cerium parameter preset, optional word-size field on `PolyContext` (default keeps `logq/8`, so old results are unchanged), limb $i$ on GPU $i \bmod P$, message-size and padding rules (Section 2.4), compute and communication event records | Section 2.4 table reproduced exactly by tests; all existing tests still pass | report Table 2 |
| A2 | Lowering: broadcast and aggregation key switch, rescale, ModRaise into per-GPU compute (SimFHE costs at the local limb count) plus collectives (Section 4.3) | one key switch at $P$ = 2/4/8 gives the expected collectives and bytes | E1 |
| A3 | Analytic network model L1 (`simfhe/netsim/`): ring, direct and switch (F1-F4) algorithms, NCCL latency constants (Section 5.3), bytes per link, CC knob | hand-checked collective times match NCCL's formula | E5, E6 |
| A4 | Scheduler and observability core (`simfhe/obs/`): compute and comm streams per GPU, Cerium's serialized-collectives knob, interval log, summary metrics, Perfetto timeline, invariant tests (Section 7.6) | breakdowns sum to the makespan; bytes are conserved | all figures |
| A5 | Config and runner: YAML workload / system / run files, `python -m simfhe.run`, sweep runner, trace dump (Section 4.10) | one config file reproduces a run | sweeps |
| A6 | Bootstrap builder replaying Cerium's stage lists, EvalMod as 2 streams of $P/2$ GPUs | runs at $P$ = 1/2/4/8 | E2, E3 |
| A7 | Experiments and figures: E1, E2, E3 (sanity check against Cerium), E5 (switch ladder), E6 (CC, analytic) | plots generated from run directories under `results/` | report Figures 4-6, H1-H5 |
| A8 | Stretch: op and bootstrap counts for a BERT layer and a Llama block | 83 and 184 match | Q4 preview |
| A9 | Report hand-off for the presentation | results marked report-ready | report |

**Milestone B: topology and contention (after Dec 3)**

| Step | Build | Done when | Feeds |
|---|---|---|---|
| B1 | Topology presets and building blocks (switch, mesh, ring, PCIe, two-level), $P$ up to 64; halving-doubling, tree and hierarchical algorithms; NCCL-like algorithm choice (Section 5) | busBW curves resemble nccl-tests | E4 |
| B2 | Chunk-level congestion-aware model L1.5 (FIFO link queues) | agrees with L1 when there is no contention | EvalMod-stream contention |
| B3 | E4 topology study (E4a-E4e, Section 5.5) | figures for Q2 | report Q2 |

**Milestone C: LLM workloads**

| Step | Build | Done when | Feeds |
|---|---|---|---|
| C1 | Transformer builders (Section 6.3): model, packing and approximation configs; BERT-Base, Llama-3-8B, Llama-2-7B, GPT-2 presets | bootstrap counts 83 / 184 exact | |
| C2 | GPU mappings (cerium, limb_only, task_only, hybrid); ciphertext movement between phases as collectives | traffic matches hand counts | |
| C3 | Host link: weight streaming with compressed plaintexts, prefetch one block ahead | about 29 GB per Llama block | |
| C4 | E8 experiments (E8a-E8e, Section 6.6) | figures for Q4 | report Q4 |

**Milestone D: packet level and switch hardware**

| Step | Build | Done when | Feeds |
|---|---|---|---|
| D1 | Packet-level DES L2: packets, per-port queues, credit flow control, packet log | agrees with L1.5 on bytes and trends | |
| D2 | Switch hardware model: reduction buffer, adder throughput, multicast group table | buffer occupancy reported per run | |
| D3 | E7: buffer vs arrival skew, MTU, incast | switch-sizing figure | report Q3 |

**Milestone E: workload inputs and cross-checks**

| Step | Build | Feeds |
|---|---|---|
| E1 | Replay op traces (JSON Lines) through the FHE lowering | workloads without code |
| E2 | Replay collective traces directly (no FHE lowering) | non-FHE workloads |
| E3 | Chakra import and export; run our FHE traces in ASTRA-sim and its LLM traces on our switch model | cross-check |
| E4 | Import Cerium's per-GPU instruction files (`.comm_size`, `.comm_num_limbs`) | ground-truth traffic |

**Milestone C0: accuracy (done before C)**

| Step | Build | Done when |
|---|---|---|
| C0 | Affine kernel time (`kernel_fixed_us` per fused kernel group + roofline work); two-parameter calibration (scale and kernel_fixed_us) fitted on the 1- and 8-GPU bootstrap, 2 and 4 held out; leave-one-out; alternative mechanisms (small-kernel efficiency, NCCL latency multiplier, per-collective overhead) as evidence | held-out error within 10% at every P (`results/c0_accuracy/`) |

**Milestone G: in-switch compute**

| Step | Build | Done when | Feeds |
|---|---|---|---|
| G1 | F5, in-switch fast basis conversion: a switch compute model (`simfhe/netsim/switch_compute.py`: MAC rate, lanes, op latency, streaming, SRAM), broadcast key switching lowered with ModUp and ModDown BConvs in the switch (special limbs split, not replicated), experiment E9 (break-even MAC rate, bootstrap, total work vs P) | hand-checked MAC counts at L = 51, P = 8 (ModUp 171,245,568; ModDown 86,900,736); bytes conserved | Q3 |
| G2 | Optional what-ifs: F6 rescale assist, F7 stateful in-switch accumulators, F8 generic placement of any lowering event on the switch | sweeps only | discussion |

Every in-switch operand is a ciphertext residue or a public constant (BConv tables,
evaluation keys), so the open issue is integrity, not confidentiality.

**Order of work after Milestone A** (agreed Nov 24): C0, then C (BERT / Llama, which
subsumes A8), then A9 (report hand-off before Dec 1), then G1, then B, then G2, D and E.

**Milestone F: extensions (future work in the report)**

- Other secure workloads via collective traces: LLM training under CC, MPC share openings,
  masked aggregation.
- Scale-out: NICs and InfiniBand SHARP; multi-server topologies.
- Decode with an encrypted KV cache; continuous batching of encrypted requests.
- F5 (in-switch basis conversion) is now in scope: see Milestone G.
- Integrity: detecting a faulty switch, e.g. spot-checking its sums on the GPUs.

---

## 10. Assumptions and risks

**Assumed in the simulator** (each is a config knob, per Section 0):

| Assumption | Default | Real-world status (for context only) |
|---|---|---|
| The switch can reduce `uint32` (F2), or reduce mod q (F3) | on, when F2/F3 is enabled | F2: NVLS supports `uint32`/`int32` Sum (verified in NCCL source). F3 is hypothetical |
| Collective algorithm | chosen per experiment: ring / direct / switch | real NCCL choice unknown without a run |
| FHE flows can skip link encryption in confidential-computing mode | allowed in the what-if | hardware/policy question |
| Switch | one logical switch; buffer, latency, MTU swept | NVSwitch internals not public |
| Cerium quirks (serialized collectives, zero padding, 64-limb cap) | on in "as implemented" mode, off in "idealized" mode | as found in the code (Sections 2.4 and 2.5) |

**Real risks to the project:**
1. **Time.** Milestone A has to fit before Dec 3. Cut E6 and the partial E3 first if
   needed; E1, E2 and E5 carry the story.
2. **Over-reading the compute model.** It's a rough roofline with one scale factor.
   Present compute/communication ratios and trends, not absolute runtimes.
3. **Scope creep in the switch model.** Keep F1-F4 simple. F5 (in-switch basis
   conversion) is in scope as Milestone G1; F6-F8 stay optional what-ifs (G2).

## 11. References

- Cerium paper and code (links above). Cinnamon (ASPLOS '25) for the two key-switching
  schemes. MAD (MICRO '23) for SimFHE's memory model.
- NCCL 2.32, <https://github.com/NVIDIA/nccl>: tuning model (`src/tuning/`), topology
  and path bandwidths (`src/graph/topo.h`), NVLS data types (`src/include/device.h`).
- nccl-tests, <https://github.com/NVIDIA/nccl-tests>: algBW and busBW definitions
  (`doc/PERFORMANCE.md`).
- ASTRA-sim, <https://github.com/astra-sim/astra-sim>: collective algorithms
  (`astra-sim/system/astraccl/`), topology configs (`inputs/network/`), Chakra execution
  trace input. Its analytical backend,
  <https://github.com/astra-sim/astra-network-analytical>: per-message and per-chunk
  timing for Ring, Switch and FullyConnected.
- SimAI, <https://github.com/aliyun/SimAI>: NCCL-like algorithm choice and an NVLS
  bandwidth model on top of ASTRA-sim and ns-3; NVSwitch nodes in its ns-3 topologies.
- FHE transformer systems (Section 6.2):
  NEXUS <https://eprint.iacr.org/2024/136>,
  THOR <https://eprint.iacr.org/2024/1881>,
  Powerformer <https://aclanthology.org/2025.acl-long.543.pdf>,
  Rho et al. <https://arxiv.org/abs/2410.02486>,
  Cinnamon <https://sidjay10.github.io/resources/papers/2025_Cinnamon.pdf>,
  MOAI <https://arxiv.org/abs/2611.13641>,
  THEMIS <https://arxiv.org/abs/2609.12378>,
  Sylph <https://arxiv.org/abs/2601.18511>.
- Hybrid HE+MPC: BOLT <https://eprint.iacr.org/2023/1893>, BumbleBee (NDSS '25).
- Bootstrap placement and cost models: DaCapo (USENIX Security '24), Orion (ASPLOS '25),
  Fhelipe (PLDI '24).
- Model shapes: Hugging Face config files of Llama-3-8B, Llama-2-7B, BERT-base and GPT-2.
