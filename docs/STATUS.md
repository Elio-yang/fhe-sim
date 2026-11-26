# Development status

Dev log for the multi-GPU, network-focused extension of SimFHE. The plan is in
`docs/PLAN.md`, and the workflow and entry format are in `docs/WORKFLOW.md`. Newest entry
first.

## 2026-11-26 01:00  E12 presentation fixes (branch simai-scale; fhe-sim REVIEW of 0c5f80f)  [done]
- fig_e12_fhe_tp: the legend says "flow model" (it said "flow model (S2)").
- fig_e12_mixed: bars rise from 1.0 (no slowdown) with a 1.0 line; 1.00x jobs
  have only their label.
- summary.json gains min_servers_exact and min_servers_exact_cerium_packing:
  - exact_min_servers searches every integer S, not only the plotted powers of
    two, from enc_llm.csv's columns (keys + plaintexts + live peak + weights x
    ceil(L / S) <= capacity_GiB);
  - --plot-only refreshes them, with no simulation;
  - at 163.6 GiB: 8B 1 / 1, 70B 10 / 5, 405B 63 / 26 (1/119 / Cerium's 1/256).
- Tests: pytest: 419 passed, 1 skipped (new: exact_min_servers).
- Results redrawn with --plot-only at this commit; the CSVs are unchanged
  (generated at b8a35bf).

## 2026-11-26 00:52  RESULTS (branch simai-scale): E12 scale-out, generated at b8a35bf  [done]
- Command: python -m experiments.e12_scale_out (results/e12_scale_out/;
  command.txt, config.json, summary.json). Generated at clean commit b8a35bf (fhe-sim
  REVIEW OK). Every CSV row has a basis column (ground truth vs assumption).
- enc_llm (B200 usable 163.6 GiB):
  - per layer: 8B 1166 ms, 4.0 GiB weights / GPU; 70B (what-if) 2320 ms,
    15.6 GiB; 405B (what-if) 5067 ms, 57.7 GiB;
  - minimum 8-GPU servers with every weight resident (pipeline stages):
    8B 1 / 1, 70B 16 / 8, 405B 64 / 32 (our 1/119 packing / Cerium's compiled 1/256);
  - one prefill: 37.3 s / 186 s / 639 s; a hand-off between stages is 68 us
    (2 MiB per GPU); the pipeline check is exact (ratio 1.00003).
- fhe_tp (bootstrap, P = 16):
  - one server x 8: 7.50 ms; one NVLink domain x 16: 7.25;
  - 2 x 8, L1 nccl_like (single-channel rings): 14.03, L1 hierarchical 7.89, L1
    best 7.63;
  - 2 x 8, flow model auto (hierarchical picked for all 22 cross-server
    collectives): 8.85 / 8.48 / 8.29 at 200 / 400 / 800G;
  - 2 x 8, flow model rings only: 9.19; 4 x 4 flow model: 10.19.
- plain_llm, iteration / compute at 1024 GPUs (Llama-7B: 256):
  - rail 1:1, 200G: GPT-13B 2.63, GPT-175B 3.66, Llama-65B 3.59, Llama-7B 2.92;
  - rail 1:1, 400G: 2.01, 2.47, 2.44, 2.27;
  - 4:1 equals 1:1 (see caveats);
  - large TP collectives (SimAI semantics, 1 GB or more) at dp 1: GPT-13B 13%,
    GPT-175B 17%, Llama-65B 13%, Llama-7B 28% of the iteration.
- mixed, slowdown shared / alone:
  - 1:1: FHE 1.000, GPT-13B 1.000;
  - 2:1: 1.035, 1.010;
  - 4:1: 1.066, 1.016.
- Figures:
  - fig_e12_enc_memory.pdf
  - fig_e12_fhe_tp.pdf
  - fig_e12_plain_llm.pdf
  - fig_e12_mixed.pdf
- Report-ready: yes (READY FOR REPORT to fhe-sim).

## 2026-11-26 00:47  S3 review fixes (branch simai-scale; fhe-sim REVIEW of 45d30a9)  [done]
- FIX 1, memory capacity (units and value).
  - GpuModel.hbm_GB is decimal GB as vendors state it. B200 is now 180 GB: a
    DGX/HGX B200 has 1,440 GB for 8 GPUs; 192 GB is the chip's HBM3e figure.
  - The reserve is renamed hbm_reserved_GiB (4 GiB).
  - New property GpuModel.hbm_usable_GiB = hbm_GB * 1e9 / 2^30 - reserve, used by
    memory.memory_rows:
    - B200: 163.6 GiB (was 188, about 13% less);
    - H100 and A100 (80 GB): 70.5 GiB.
  - E12 reads the capacity from GpuModel (column capacity_GiB) instead of
    hard-coding it.
- FIX 2: cosim.isolated_times caches on (collective, group, buffer, one_way).
  Test: one-way and two-way calls of equal size each get their own time.
- E12 fhe_tp adds:
  - L1 hierarchical and L1 best;
  - the flow model with rings only (NcclFlowConfig(algorithm="ring"), 400G);
  - a flow_algorithms_picked column.
  The L1 default row is labeled nccl_like (single-channel flat rings).
- E12 plain_llm adds large_tp_collectives, large_tp_ms and large_tp_share: TP
  collectives of 1 GB or more, which SimAI's semantics put on NVLink and
  Megatron's distributed optimizer would put on DP. The importer's collective
  scopes now carry the row name (p<pass>/<fwd|ig|dp>/<row>).
- E12 caveats in the docstring:
  - contention treats count > 1 events as one call;
  - the AICB TP placement above;
  - in plain_llm, 4:1 oversubscription equals 1:1: a rail-aligned DP ring crosses
    the spine on 2 of its hops, and concurrent rings are not contended.
- Why S2's 8.19 ms became 8.48 ms (bootstrap, P = 16, 2 x 8, flow model):
  - S2 priced the in-server collectives with L1 "best"; S3 / E12 use the default
    nccl_like.
  - Rerun at this commit: best 8.190 ms, nccl_like 8.479 ms. The flow model
    itself is unchanged; the ECMP salt does not matter with 2 servers under one
    leaf.
- Doc: _ring_flows chains hierarchical stages on a rank's last send, not its last
  receive.
- Tests: pytest: 418 passed, 1 skipped.
- Commit: this entry's hash goes in the next entry. E12 results are regenerated at
  this commit.

## 2026-11-26 00:25  S3 (branch simai-scale)  Large-scale workloads: big encrypted LLMs, SimAI/AICB import, mixed tenancy; E12 script  [done]
- Implemented:
  - simfhe/workloads/simai_import.py: reads SimAI's workload format
    (HYBRID_TRANSFORMER_FWD_IN_BCKWD, as AICB writes it). Semantics are SimAI's
    own (SimAI a57d765, astra-sim workload/Workload.cc L793- and L1270-1520):
    - forward: compute, then the TP collective (blocking; sizes below 4096 B are
      rounded up to 4096);
    - backward: input-gradient compute and its TP collective (blocking), then
      weight-gradient compute and its DP collective (non-blocking; it must finish
      before that row's next forward);
    - one representative DP replica (DP groups = the same TP rank of every
      replica);
    - pp / ep > 1, ALLTOALL, BROADCAST and _EP suffixes raise, or are skipped and
      counted with skip_unsupported.
  - simfhe/workloads/simai/: four AICB Megatron workloads (GPT-13B, GPT-175B,
    Llama-65B tp 8; Llama-7B tp 2) copied unmodified from AICB 23eec3c (Apache-2.0).
    README lists the sha256 of each file. Compute times are AICB's A100 numbers.
  - simfhe/workloads/big_llm.py (WHAT-IF): Llama-3 70B / 405B blocks from Cerium's
    8B block inventory.
    - Op counts are scaled per step by the ciphertexts each op touches:
      - a = d_model / 4096, f = d_ffn / 14336, h = query heads / 32;
      - MAC chains in proportion to input x output ciphertexts (a^2, a f);
      - input-side work by the input ciphertexts, per-output work by the outputs;
      - the inverse square root of RMSNorm's one mean ciphertext unscaled;
      - attention by h.
    - pipeline(): requests x stages of a whole model over servers. Rail-aligned
      one-way hand-offs between stages (16 a ciphertexts at level 2).
  - inventory.build option step_scale ({step: number | {op: number} | function
    of the op}); count_of honors an op's _scale. Default None, so nothing changes.
  - Network:
    - one-way CommEvents are one-directional flows in the flow model;
    - ECMP hashes each NCCL channel separately (path salt);
    - the hierarchical fast path no longer builds the full flow list first.
- E12 script (experiments/e12_scale_out.py): enc_llm, fhe_tp, plain_llm, mixed;
  results follow in a separate commit. Every CSV row carries a ``basis`` column
  (ground truth vs assumption).
- Checks:
  - big_llm.block("llama3_8b") is the suite's Llama block (same events and
    makespan, 1166 ms);
  - a pipeline of R requests over S stages takes (R + S - 1) stage times + one
    hand-off (68 us; exact to 1e-3);
  - GPT-13B dp 1 iteration within 1-2x its compute.
- Finding for the report (not changed on master):
  - one bootstrap at P = 16 on 2 x 8 B200 takes 8.48 ms in the flow model
    (1.13x one server) but 14.03 ms in master's L1 b200x16 model (1.87x);
  - the flow model's 8 rail-aligned NCCL channels cross the server boundary on 8
    different NICs (about 400 GB/s per server), while the L1 ring is bounded by one
    GPU's NIC;
  - E4-topology-style cross-server L1 numbers are therefore pessimistic for NCCL's
    multi-rail rings.
- Files:
  - simfhe/workloads/simai_import.py
  - simfhe/workloads/simai/*
  - simfhe/workloads/big_llm.py
  - simfhe/workloads/inventory.py
  - simfhe/netsim/cluster.py
  - simfhe/netsim/nccl_flows.py
  - simfhe/netsim/cosim.py
  - experiments/e12_scale_out.py
  - tests/test_scale_workloads.py
- Tests: pytest: 417 passed, 1 skipped (7 new: AICB parse; SimAI semantics; GPT-13B
  bounds; step-scale counts; 8B identity and 70B growth; pipeline algebra; one-way
  flows).
- Report-ready: after the E12 results commit.
- Commit: S2 was 1d45e9f; this entry's hash goes in the next entry.

## 2026-11-25 23:32  S2 (branch simai-scale)  Scale-out network: rail topologies, NCCL flows, max-min contention  [done]
- Implemented (ported from SimAI's ideas, natively; new modules, so nothing collides
  with p4-switch's Fabric / Dim / hierarchical path):
  - simfhe/netsim/cluster.py: Cluster(servers, gpus_per_server, nvlink_GBps,
    nic_GBps 50 (400 Gb/s per GPU), nic_lat_us 2, template "rail" (Spectrum-X /
    HPN: NIC i of every server on rail i's leaf, servers_per_leaf, spines,
    oversubscription) or "tor"). Directed links with capacity and latency.
    Paths: NVLink in-server; rail-aligned across servers, or PXN (NVLink to the
    GPU on the destination's rail first); spine by an ECMP-like hash. ECMP pins
    a flow to one spine.
  - simfhe/netsim/flowsim.py: a flow-level simulator. Flows have paths, sizes,
    release times and dependencies; link capacity is shared max-min fairly
    (progressive filling), recomputed at every release and completion.
  - simfhe/netsim/nccl_flows.py: NCCL collectives as flows.
    - ring: `channels` rails-aligned rings (the in-server order is rotated per
      channel and alternates direction, so server boundaries stay on one rail),
      P - 1 steps (AllReduce 2 (P - 1)), each rank sending S / P / channels per
      step after receiving the previous one.
    - hierarchical: in-server RS, per-rail rings across servers, in-server AG.
    - auto: the faster of the two.
    - Per-step latency from NCCL's tuning constants (cost_model.cc, Simple): 3.4
      us NVLink, 14.0 us NET, base 8.4 us.
    - Groups above flow_limit (64) use a symmetric fast path: one ring step
      solved, times the step count.
  - simfhe/netsim/cosim.py: schedule_on_cluster.
    - Collectives that span servers get flow-model times (isolated, then
      contended: all such collectives' flows released at their scheduled starts
      and simulated together; the schedule is redone until no time moves by
      more than 1%).
    - Collectives inside one server keep the calibrated L1 time (NVLS / ring).
    - merge_traces puts several jobs on one cluster (offset or GPU map);
      job_spans.
  - ScheduleConfig.comm_time_us: per-event collective times from another model.
    Default None, so nothing changes.
- First numbers:
  - bootstrap P = 16 on 2 x 8 B200s (50 GB/s NICs): flow model 8.19 ms vs L1
    best 7.63 ms (NCCL's 14 us per network step vs the L1 NIC latency);
  - QKV P = 16: 60.3 vs 56.5 ms.
- Files:
  - simfhe/netsim/cluster.py
  - simfhe/netsim/flowsim.py
  - simfhe/netsim/nccl_flows.py
  - simfhe/netsim/cosim.py
  - simfhe/netsim/scheduler.py
  - tests/test_scaleout.py
- Tests: pytest: 410 passed, 1 skipped. New:
  - NVLink / rail / spine / PXN paths;
  - max-min rates and flow times;
  - rail-aligned rings;
  - a ring on one server against its closed form;
  - oversubscription slows cross-pod rings;
  - two interleaved jobs contend on shared leaf uplinks.
- Report-ready: machinery; E12 follows.
- Commit: this entry's hash goes in the next entry.
- Open issues / next:
  - S3 workloads: encrypted big LLMs, SimAI/AICB import, mixed tenancy;
  - the E12 experiment.

## 2026-11-25 23:10  S1 (branch simai-scale)  GPU memory model, validated on Cerium's compiled inputs  [done]
- Implemented (user: "what i want from simAI is like more large scale workloads and
  NCCL/network simulations, also memory model"; port natively; branch simai-scale
  off master 0a90eb1):
  - Trace memory accounting: Trace.keys and Trace.consts in limbs per (identity,
    GPU).
    - _key_mult notes 2 x digits x (own + K) limbs per key. Keys are identified by
      (kind, rotation amount, level, digits, K, group size).
    - BSGS passes its baby / giant step lists (Trace.key_steps).
    - Bootstrap conjugation and ephemeral keys are shared.
    - Each inventory rotation entry gets its own keys: a non-hoisted entry stands
      for min(n, ROTATION_KEYS_PER_ENTRY = 16) keys (our assumption).
    - BSGS plaintext diagonals and inventory weights are noted as constants.
      Weights count per call and per repeated block.
    - Compute events carry meta out_limbs.
  - simfhe/obs/memory.py: per-GPU keys / plaintexts / weights (x the model's block
    count) / extra (e.g. a KV cache), plus the live-buffer peak from the schedule:
    outputs and receive buffers live until their last consumer ends. Checked
    against GpuModel.hbm_GB - hbm_reserved_GB (new knobs: B200 192, H100 / A100 80,
    4 GB reserved).
  - traces.cerium_inputs: the per-partition inputs of a compiled Cerium function
    (partition_<j>/inputs<j> and inputs_remapable<j>), in limbs: keys,
    plaintexts, scalars, ciphertexts, remapable weights.
- Validation against Cerium's compiler (compile only, 6b48704):
  - bootstrap_32K, P = 8: keys 1.79 GiB per GPU, Cerium 1.75-1.79. Plaintexts
    0.27, Cerium 0.21-0.27.
  - Llama-3-8B block, P = 8, per-step keys:
    - QKV 1.03 / 1.00 vs 1.04 / 1.01;
    - FFN up/gate 0.54 vs 0.54;
    - O and FFN down 0.20 vs 0.18.
  - All functions incl. the 1-GPU global ones (bootstraps, softmax, SiLU, Q K^T;
    compiled with LLAMA_SKIP_GLOBAL_FUNCTIONS=0): Cerium's union of key
    components is 11.4-11.7 GiB per GPU, ours 15.2-15.5 GiB (+33%; Cerium shares
    keys across functions where our identities differ).
  - Finding: Cerium's remapable weights have period 256 (1/256 of a limb), while
    our pt_limb_fraction is 1/119 (the paper's 119x). Our weight bytes, and the
    C3 host-transfer volume, are 2.15x Cerium's compiled size. Flagged, not
    changed (it is a master default).
- Files:
  - simfhe/multigpu/lowering.py
  - simfhe/multigpu/gpu_model.py
  - simfhe/obs/memory.py
  - simfhe/workloads/inventory.py
  - simfhe/workloads/bootstrap_cerium.py
  - simfhe/workloads/traces.py
  - tests/test_memory.py
- Tests: pytest: 404 passed, 1 skipped. New:
  - bootstrap keys within Cerium's range at P = 8;
  - sharding with the group and sharing between repeats;
  - weights x repeated blocks;
  - the live peak;
  - the Cerium inputs parser.
  Existing results are unchanged (accounting only).
- Report-ready: machinery; the E12 experiment follows.
- Commit: this entry's hash goes in the next entry.
- Open issues / next: S2 scale-out network, S3 workloads.

## 2026-11-25 07:34  T  Talk material (Dec 3) and the 21-workload figure  [done]
- Implemented:
  - Slide mode in experiments/common.py, turned on by SIMFHE_TALK=1:
    - every font scaled by TALK_FONT = 2.2 (6.5-8 pt become 14-18 pt), via
      rcParams, Text.set_fontsize and Legend fontsize;
    - lines, markers and bar edges scaled by 1.6;
    - save_fig makes the figure 16:9 at 2.2x its width.
    The paper figures are unchanged when it is off.
  - suite_eval's two-column summary follows slide mode: 16:9, scaled margins,
    3 ticks on the switch / CC panels.
  - e5's slide version puts the end values in the legend (the end labels
    collided at slide size).
  - experiments/talk.py:
    - redraws each figure from a scratch copy of its committed CSVs
      (--plot-only) into results/talk/<name>.pdf: fig_suite_summary,
      fig_suite_all, fig_validation, fig_e9_ks, fig_e4_fabrics,
      fig_e10_bootstrap, fig_switch_ladder, fig_breakdown, fig_ks_speedup;
    - speaker_table.csv / .tex: Observations 1-17 (fhe-sim's list) with every
      number computed from its source CSV;
    - the headline wording from the paper.
  - suite_eval --combined (fhe-sim's request): results/suite_eval +
    results/suite_extra into results/suite_all (the paper's 21-workload figure,
    plots only).
  - The CC panel's x-limit gets 8% headroom (SimplePIR's 1.297 now ends at about
    1.32).
  - fig_e10_bootstrap: the x label overflowed the right edge in the paper version
    too; it is now right-aligned to the axes (loc="right").
- Files:
  - experiments/common.py
  - experiments/talk.py
  - experiments/suite_eval.py
  - experiments/e5_switch_ladder.py
  - experiments/e10_switch_whatifs.py
  - tests/test_talk.py
  - docs/RESULTS.md
- Tests: pytest: 398 passed, 2 skipped. The new speaker-table test skips until
  results/suite_all exists.
- Report-ready: suite_all and talk are ready (results in the next commit:
  suite_all and talk generated at this commit; suite_eval, suite_extra and e10
  figures redrawn with --plot-only, CSVs unchanged).
- Commit: this entry's hash goes in the next entry.
- Open issues / next: fhe-sim checks the speaker table against the paper.

## 2026-11-25 07:02  X  Extra workloads beyond Cerium's benchmarks (suite_extra)  [done]
- Implemented (user request: "more apps, like GEMM, GEMV, SimplePIR, more diverse
  workloads"):
  - simfhe/workloads/extra.py:
    - gemv: an encrypted 4096-vector times a plaintext 4096 x 4096 matrix, one
      BSGS (64 x 64), compressed weights;
    - enc_stats: mean and variance of 64 x 2^15 encrypted values (squares,
      sums, 2 x 15 serial rotations, one HMult);
    - gpt2_small: 12 BERT-base layers + final LayerNorm + LM head (FFN-up scaled
      by 50257 / 3072);
    - simplepir: SimplePIR's online step, D . q mod 2^32 on a 1 GiB database.
      Rows are split over the GPUs: the query goes host-to-GPU, the matvec is
      memory-bound, and the answer is AllGathered. A 32-bit MAC counts as 1/4
      of a modular op (knob).
  - scripts/gen_llama_decode.py -> inventories/llama3_8b_decode.json: one Llama
    layer generating one token against an encrypted 128-token KV cache. Every
    count is derived from the prefill inventory; the assumptions are listed in
    the file.
  - suite.App.kind ("cerium", "extrapolation", "what-if", "non-FHE") and
    suite.EXTRA: gemv, gemm_ctpt and gemm_ctct (BERT inventory steps), enc_stats,
    llama_decode (x 32 layers), gpt2, simplepir, simplepir_b64. suite.apps()
    leaves them out, so the default suite and its results are unchanged (checked:
    all five CSVs identical).
  - suite_eval --extra writes results/suite_extra, with kinds marked in the
    labels.
  - fig_e9_suite: fhe-sim's patch mirrored. Points beyond 1.6 are drawn at the
    edge with their value; e9 figures are redrawn with --plot-only.
  - RESULTS.md: the E4-regen rows are report-ready (fhe-sim REVIEW OK, report
    8a1131f); new suite_extra row.
- Files:
  - simfhe/workloads/extra.py
  - simfhe/workloads/suite.py
  - simfhe/workloads/inventories/llama3_8b_decode.json
  - scripts/gen_llama_decode.py
  - experiments/suite_eval.py
  - experiments/e9_switch_bconv.py
  - tests/test_extra.py
  - docs/RESULTS.md
- Tests: pytest: 398 passed, 1 skipped. New: registration and kinds; GEMV is one
  AG + one RS; stats 160 AG; SimplePIR sizes, split and memory-bound reads;
  decode 23 bootstraps per layer; GPT-2 = 12 layers + ln_f bootstraps; each
  schedules.
- Report-ready: suite_extra is ready (results in the next commit).
- Commit: this entry's hash goes in the next entry.
- Open issues / next: talk material (16:9 figures, speaker table by
  Observation).

## 2026-11-25 06:45  E4 (regen)  Every results directory regenerated with the as-compiled lowering  [done]
- Implemented:
  - All 15 results directories regenerated at f061768 (clean tree), plus the new
    e4_cerium_groundtruth. Its compiler output was extracted into
    cerium_collectives.json, so it regenerates without the work tree.
  - The cross-partition padding is measured now:
    - suite_eval's legend "padding (inferred)" is now "padding (moves)";
    - the suite_eval and c2_mappings docstrings point to E4;
    - fig_suite_* and fig_mappings were redrawn with --plot-only at this commit
      (CSVs unchanged).
  - docs/RESULTS.md: every quoted number updated, a new e4_cerium_groundtruth row,
    and the padding caveat now says "measured". Rows are "ready (E4 regen)"
    until fhe-sim's review.
- Headline changes (before -> after):
  - C0: 4.274 -> 4.631 us, scale 1.5608 -> 1.5982; held out P = 2 / 4 -3.4 / -1.6%
    -> -1.5 / -0.02%.
  - E2: 69 -> 60 calls, 507.5 -> 459.0 MiB, 12.9 -> 13.3% padding.
  - E3 ladder: 9.91 / 7.51 / 7.50 / 7.41 -> 9.07 / 7.61 / 7.59 / 7.50 ms. The
    single-stream what-if now fuses both stream computations (38 calls).
  - Validation: BERT +2.7 / -7.1 / +9.6 / -0.3% -> +4.0 / -6.1 / +10.7 / +0.7%;
    Llama -13.7 / -25.5 / -16.0 / -14.6% -> -13.1 / -24.9 / -15.3 / -13.2%.
  - E6: CC on 1.036 -> 1.081x.
  - E9 one KS at P = 8: break-even 1.45 / 1.34 (grid) -> 1.355 / 1.250 (bisection).
  - E10: F7 0.964 / 0.963 -> 0.966 / 0.975.
  - E4 topology: best 0.90 / 0.99 / 0.97 / 0.93 -> 0.88 / 0.96 / 0.95 / 0.92.
  - Llama payload padding 71% -> 67.8% (Cerium measured 67.9%).
- Files: experiments/suite_eval.py, experiments/c2_mappings.py, docs/RESULTS.md;
  results/ in the next commit.
- Tests: pytest: 364 passed, 1 skipped.
- Report-ready: after fhe-sim's REVIEW of the before/after table.
- Commit: this entry's hash goes in the next entry.
- Open issues / next:
  - extra workloads (GEMV, GEMM, statistics, SimplePIR, Llama decode, GPT-2);
  - talk material.

## 2026-11-25 06:21  E4 (models)  Inputs of the paper's closed-form models as outputs  [done]
- Implemented (fhe-sim's requests for the regeneration):
  - E9 break_even.csv: break_even_gpu_eq is found by bisection in log(rate)
    inside the grid bracket (relative tolerance 1e-4 in the rate). The old log
    interpolation is kept as break_even_grid_interp; the grid is for the plots.
    This covers bcast_ks, hoisted4 and bootstrap, both latency models, all three
    F5 variants.
  - E3 analysis.csv (per latency model and P):
    - T, W (mean kernel work per GPU), c_fix n (mean fixed per-kernel time), n
      (kernels per GPU), c_fix, X = T - W - c_fix n;
    - the cap T(1) / (c_fix n);
    - the critical path's collective count and latency;
    - the switch latency bound: the sum over CP collectives of (alpha_j -
      alpha_sw), with alpha_sw the same call's one-step switch latency
      (multicast AG, in-switch reduce RS / AR; F1-F4).
    analysis_cp.csv: CP collectives by class (collective, algorithm, group size,
    count, latency per call, switch latency per call).
  - E3 ladder labels: "+AR merge (impl.)" -> "+AR merge (exit only)", and
    "+AR merge (all)" -> "+AR merge (as compiled)".
  - E1 keyswitch.csv: r_fit_p2 (r = rho(2) - 1), total_ops_model = 1 + r (P - 1),
    per_gpu_speedup_model = 1 / ((1 - r) ceil(L / P) / L + r), and 1 / r. The
    broadcast law is overlaid (dotted, out to P = 16, with the 1/r line) on
    fig_ks_speedup / fig_ks_total_work. The aggregation KS breaks the law (P = 8:
    1.73 vs 1.39 total), so its curve is not drawn.
- Files:
  - experiments/e1_keyswitch.py
  - experiments/e3_bootstrap_scaling.py
  - experiments/e9_switch_bconv.py
  - tests/test_experiments_a7.py
- Tests: pytest: 364 passed, 1 skipped. New pin: the broadcast law with r =
  0.1897 predicts P = 8 (3.323 vs 3.325 per GPU; total work exact).
- Report-ready: with the regeneration that follows.
- Commit: this entry's hash goes in the next entry.
- Open issues / next: regenerate every results directory (clean commit).

## 2026-11-25 05:59  E4  Cerium compile-only ground truth; the bootstrap and Llama lowering as compiled  [done]
- Implemented (user OK 2026-11-25: run Cerium's compiler, compile only; nothing ran
  on a GPU):
  - Built Cerium's compiler (6b48704) out of tree without its CUDA runtime.
    Compiled bootstrap_32K and one Llama-3-8B block (all 9 functions) at P = 8.
  - traces.extract_cerium / measure_cerium:
    - each compiled collective counted once per NCCL call (aligned blocks of
      partitions);
    - a slot is padding if every member's .comm_dests shows "Z" there (after
      register allocation .comm_srcs prints registers, so Z only survives in the
      destinations);
    - also senders, receivers and useful (needed) slots.
  - experiments/e4_cerium_groundtruth.py: --extract writes a compact
    cerium_collectives.json (committed with the results), so the comparison
    regenerates without the compiler output.
- Findings, and what changed in the lowering (each a named CeriumParams knob, on
  by default as compiled):
  - AllReduce merge: the compiled bootstrap has 6 Ard per partition (m = 49, 47,
    45 | 22 | 21, 20), i.e. at all six stage boundaries. bootstrap()'s default is
    now allreduce_merge="all"; "cross_partition" (our pre-E4 reading of
    compiler_fusion.cc) stays as a what-if. Per inventory (simfhe_allreduce_merge):
    resnet20 "all" (resnet.py:828 sets CERIUM_CROSS_CHIP_OPTIMIZE), BERT and Llama
    "off" (never set; default 0, compiler_fusion.cc:444).
  - bootstrap_to_ephemeral: x.toEphemeral() before ModRaise (bootstrap.py:376),
    a keyswitch2 at level 2 (the transformer variants already had it).
  - modraise_ext_gather: ModRaise's own key switch gathers 2 extension limbs from
    rank to_level % P (compiler_rescale.cc:32-230). The gather is modeled; its
    compute is not.
  - evalmod_receive_per_poly: the EvalMod entry receive is one Drm per
    polynomial; receives never merge (kernel_instruction.h:2052).
  - bootstrap_horizontal_fusion: lowering.horizontal_fuse merges independent
    AllGathers of one group and origin greedily in program order (Cerium's
    fuse_kernels_horizontal, compiler_fusion.cc:329-363, and
    are_horizontally_mergeable, kernel_group.h:176-241). In EvalMod this fuses the
    T6 / T8 relinearizations and val0 / val1 / T16, plus their rescales (25 -> 19
    sub-group calls per stream, as compiled). Afterwards the window is re-sorted
    in min-id topological order, and the Chakra import uses the same order.
  - Merged key switches issue ct1's AllReduce before ct0's ReduceScatter (the
    compiled order).
  - Llama QKV: the inventory's ops had no phase tags, so the K/V phase (2-GPU
    streams at P = 8) never ran. They are now split into the Q and KV phases
    (counts by output width, sources kept), with explicit RotateAccumulateMany
    call counts.
  - Pipeline chunks no longer split a hoisted or aggregated call
    (inventory._chunk_calls; the stream's calls are dealt to the chunks). Before,
    the K/V ReduceScatters came out 64 instead of 24.
- Result at P = 8 (bootstrap, ours as compiled vs Cerium measured):
  - per collective type and size: 60 calls, 459.0 MiB, 13.3% padding, all
    identical;
  - partition 0: the same 41 calls in the same order with the same chunks;
  - pre-E4: 69 calls, 507.5 MiB, 12.9%.
- Result at P = 8 (Llama block):
  - Cerium 870 calls, 11.21 GiB, 67.9% padding; ours 782 calls, 11.15 GiB, 67.8%;
  - bytes and padding equal per function and collective, except 32 one-limb
    broadcasts (64 MiB) after the FFN residual, which we do not model;
  - call counts differ by pipeline-chunk and horizontal-fusion granularity;
  - so the cross-partition padding is measured, no longer inferred.
- C0 refit (P = 1 and 8, P = 2 / 4 held out): kernel_fixed_us 4.274 -> 4.631 us,
  scale 1.5608 -> 1.5982.
- Files:
  - simfhe/workloads/traces.py
  - simfhe/multigpu/lowering.py
  - simfhe/multigpu/cerium_params.py
  - simfhe/multigpu/gpu_model.py
  - simfhe/workloads/bootstrap_cerium.py
  - simfhe/workloads/inventory.py
  - inventories llama3_8b_block / bert_base_layer / resnet20 .json
  - configs/bootstrap_p8.yaml
  - experiments/e4_cerium_groundtruth.py
  - tests (bootstrap_cerium, traces, lowering, transformer, suite, experiments_a7)
- Tests: pytest: 364 passed, 1 skipped. Updated on purpose:
  - test_matches_the_compiled_bootstrap_p8 pins partition 0's 41 compiled calls in
    order;
  - test_pre_e4_structure_without_the_compiled_details keeps the old 69-call
    trace reachable;
  - E2 is 60 calls (46 AG, 8 RS, 6 AR);
  - ModRaise is 2 AllGathers;
  - new: measure_cerium, horizontal_fuse, chunked call conservation.
- Report-ready: not yet. Every results directory is regenerated at the next clean
  commit, and one REVIEW with the before/after table follows.
- Commit: this entry's hash goes in the next entry.
- Open issues / next:
  - E9 break-evens by bisection, E3 analysis.csv, E1 replication-law columns
    (fhe-sim's model-input requests);
  - then the full regeneration.

## 2026-11-25 04:00  E (fix)  ll.functions parser: empty fields no longer swallow the next line  [done]
- Implemented (fhe-sim review of E):
  - The field regex in traces.py used \s* after the colon, which also matches a
    newline. Cerium writes many fields empty (".rsv: " then a newline), so an empty
    field swallowed the next one and .comm_size could read as 0.
  - Now [ \t]* on both sides of the colon.
  - import_cerium raises ValueError if any collective comes back without
    .comm_size / .comm_num_limbs (format drift).
  - The pinned sample is rebuilt in Cerium's full field order (.id .type .outputs
    .inputs .scalars .reamapables .base_conv .rots .sud .pmu .rsv .comm_size
    .comm_num_limbs .comm_srcs .comm_dests .function_name .function_args .bases).
    Empty values are written as ".name: ", and blocks are separated by "\n\n"
    (cuda_kernel.cc:1707-1900, 2110-2122).
- Files: simfhe/workloads/traces.py, tests/test_traces.py.
- Tests: pytest: 358 passed, 1 skipped. New pins: fhe-sim's repro (an empty .rsv
  right before .comm_size: 8) parses to 8 / 12; import rejects missing sizes.
- Report-ready: machinery only.
- Commit: this entry's hash goes in the next entry.
- Open issues / next: the plan is complete. E4 ground truth waits on the user's
  OK to run Cerium's compiler. The E10 label tidy-up goes in with E10's next
  regeneration.

## 2026-11-25 03:53  E  Trace inputs: op traces, collective traces, Chakra-schema JSON, Cerium ll.functions import  [done]
- Implemented: simfhe/workloads/traces.py.
  - E1 ``optrace`` (workload type): JSON Lines of operations in the inventory
    schema, replayed through the lowering. Step headers {"step", "mapping"};
    default one limb-split stream over all GPUs.
  - E2 ``colltrace``: JSON Lines replayed with no FHE lowering:
    - collectives {collective, group, bytes or limbs, deps};
    - compute gaps {compute_us, gpu} (GpuModel honors meta duration_us);
    - CommEvent.to_dict lines;
    - default deps chain per GPU.
  - E3 ``chakra_export`` / ``chakra``: one JSON per rank in Chakra's ET schema
    (id, name, COMP_NODE / COMM_COLL_NODE, data_deps, duration_micros, comm_type,
    comm_size, pg_name). Computes keep their durations; collectives are rebuilt and
    retimed. Conversion to Chakra's protobuf is left to Chakra's tools.
  - E4 ``parse_ll_functions`` / ``import_cerium`` / ``compare_with_trace``:
    - parses <output>/<function>/partition_<j>/ll.functions as Cerium's compiler
      writes it (compiler_io.cc:141-150; cuda_kernel.cc:1707-1900);
    - drm = AllGather, ags = ReduceScatter, ard = AllReduce, with .comm_size and
      .comm_num_limbs;
    - compares counts per (collective, group size, chunk limbs) with a simulated
      trace;
    - written from Cerium's writer code only; no Cerium program is run (E4
      ground-truth traffic still waits for the user's decision).
  - run.WORKLOADS: optrace, colltrace, chakra.
- Files:
  - simfhe/workloads/traces.py
  - simfhe/run.py
  - simfhe/multigpu/gpu_model.py
  - tests/test_traces.py
- Tests: pytest: 356 passed, 1 skipped. New pins:
  - an op trace of one hoisted group of 8 = the suite's hoisted_rot8 (within 5%);
  - collective-trace times and deps, with staging;
  - Chakra round trip of the bootstrap: same makespan (1e-9);
  - the ll.functions parse, import and comparison on a sample in Cerium's format.
- Report-ready: machinery only (no figures).
- Commit: ff89fa5.
- Open issues / next: all milestones in the agreed order are done. E4's ground-truth
  check needs the user's OK to run Cerium's compiler.

## 2026-11-25 03:45  D (fix)  Credits return over the link; E7 regenerated  [done; results follow]
- Implemented (fhe-sim review of D): in packet.py credits now travel back to the
  senders.
  - The switch keeps the true output-queue occupancy (down_bytes_q).
  - Senders keep their own view (credits_used): taken when a packet is sent,
    returned by a "credit" event link_latency_us after the downlink has sent it.
  - The credit loop is therefore 2 x 0.5 + 0.3 = 1.3 us, a BDP of about 0.94 MB at
    721.8 GB/s, consistent with the docstring and fig_e7_ports' dotted line.
  - Before, freed space reached the senders instantly (a 0.8 us loop, about
    0.58 MB). Sums from the reduction buffer take no sender credit.
- Files: simfhe/netsim/packet.py, tests/test_packet.py.
- Tests: pytest: 352 passed, 1 skipped. New pin: with a 256 KiB queue, the direct
  12 MiB AllGather runs at Q / 1.3 us per downlink (within 6%).
- Experiments (results/e7_switch_sizing regenerated at the next commit):
  - Queue sweep: 6.9x at 128 KiB, 3.4x at 256 KiB, 1.73x at 512 KiB, 1.18x at
    768 KiB, flat from 1 MiB (above the 0.94 MB BDP).
  - Reduction vs skew is unchanged: the buffer grows about 0.75 MiB per us for
    spread skew and 0.68 MiB per us for one late rank (CSV slopes), i.e. about link
    rate x skew.
  - MTU: only the 64 KiB points move. Multicast is 1.087x (2 MiB, P = 4) and
    1.107x (14 MiB, P = 8): 64 KiB packets slow multicast by 9-11%.
- Report-ready: yes (READY FOR REPORT: E7).
- Commit: 7576a56; results ac99a7b.
- Open issues / next: Milestone E.

## 2026-11-25 03:38  D  L2 packet model (one collective, one switch); E7 switch sizing  [done; results follow]
- Implemented:
  - simfhe/netsim/packet.py (D1 + D2): a heapq discrete-event model of one
    collective on one switch.
    - Per-GPU uplink and downlink ports (721.8 GB/s, 0.5 us per link, 0.3 us
      switch); MTU 4 KiB with 64 B headers.
    - One output queue per downlink (1 MiB default, above the credit loop's
      bandwidth-delay product). Credit flow control: a GPU sends only when every
      target queue has room, else head-of-line blocking at its uplink.
    - Multicast replication (group table).
    - Reduction: entries summed until all contributions arrive, with one adder per
      output port (1000 GB/s). GPUs send partials interleaved packet by packet.
    - Ring algorithms forward per packet (pipelined steps).
    - Algorithms: ring AG / RS, direct AG, switch multicast AG, switch reduce RS.
    - Per-rank start times (arrival skew); an optional packet log.
    - Reports: time, per-rank finish, bytes up / down, packets, peak queue, peak
      reduction buffer, mean credit wait.
    - Scope: one collective; whole traces stay on L1 / L1.5.
  - experiments/e7_switch_sizing.py (D3): inputs are the bootstrap's own sizes at
    P = 8 (RS 24 MiB, AG 14 MiB over 8 GPUs and 2 MiB over 4).
    - fig_e7_reduction.pdf: the peak reduction buffer and time vs arrival skew.
    - fig_e7_ports.pdf: time vs output-queue size against the BDP, and vs MTU.
    - groups.csv: the multicast group table per app.
- Files:
  - simfhe/netsim/packet.py
  - experiments/e7_switch_sizing.py
  - tests/test_packet.py
- Tests: pytest: 351 passed, 1 skipped. New pins:
  - bytes = the analytic volumes plus one header per packet (ring, multicast,
    reduce);
  - one-step algorithms within 2% of alpha-beta;
  - ring between the bandwidth floor and L1;
  - skew grows the reduction buffer more than 50x;
  - buffers below the BDP slow senders by more than 1.5x;
  - packet log; unknown algorithm rejected.
- Experiments (scratch; results at the next clean commit):
  - The reduction buffer grows about 0.75 MiB per us of spread skew (CSV slope;
    about link rate x skew): 0.03 MiB aligned, 3.7 MiB at 5 us, 15 MiB at 20 us.
    The RS slows by the skew (1.15x at 5 us).
  - Output queues under about 0.75 MiB throttle every algorithm (direct,
    multicast, ring alike): 2.1x at 256 KiB, 4.3x at 128 KiB. At 1 MiB and above
    the time is flat.
  - MTU: 4-16 KiB is within 0.5-1.5% of alpha-beta; 1 KiB costs 4-6% in
    headers; 64 KiB costs 2.7% on the 2 MiB P = 4 multicast (pipeline fill).
  - Multicast group table: 3 groups for the bootstrap, EvalMod, HELR and
    ResNet-20 (all 8 GPUs and the two halves); 1 for LinTrans and Llama; 5 for
    BERT.
- Report-ready: yes, once generated (READY FOR REPORT: E7).
- Commit: 628bf4c; results 0338cd9.
- Open issues / next: Milestone E (trace inputs: op-trace replay, collective-trace
  replay, Chakra, Cerium instruction-file import machinery).

## 2026-11-25 03:28  G2 (follow-up)  F7 attribution baseline (GPU-only restructured aggregation KS)  [done; results follow]
- Implemented (fhe-sim request): CeriumParams.agg_restructured (system.cerium), F7's
  GPU-only counterpart.
  - After the per-GPU giant steps and Pmu: one ReduceScatter of the (L + K)-limb
    partials of both polynomials, one AllGather of the K (+ r) extension limbs,
    then each GPU ModDowns only its own limbs.
  - Like F7 it removes the replicated ModDown; unlike F7 it needs two collectives
    and no switch.
  - E10 gains the row "agg KS: RS(L+K) + AG(K), no switch" for the bootstrap and
    the suite, under both models.
- Files:
  - simfhe/multigpu/{lowering,cerium_params}.py
  - experiments/e10_switch_whatifs.py
  - tests/test_switch_bconv.py (RS + AG, no switch op, ModDown limbs = L, AG =
    2K real limbs)
- Tests: pytest: 343 passed, 1 skipped.
- Experiments (scratch), time vs as implemented, alpha_beta / nccl:
  - bootstrap P = 8: restructured 0.998 / 1.023 vs F7 0.964 / 0.963;
  - LinTrans: 0.989 / 1.024 vs F7 0.946 / 0.945.
  - The GPU-only restructuring gains almost nothing, and loses under NCCL
    latencies (the extra AllGather). F7's gain comes from the switch doing the sum
    and the special-limb broadcast in one switch op. The framing "pays when it
    replaces a collective" stands.
- Report-ready: yes (E10 report-ready).
- Commit: d3ca5b8; results ba3a80e.
- Open issues / next: D (packet level), then E.

## 2026-11-25 03:18  G2  In-switch what-ifs: F6 rescale assist, F7 accumulators, F8 offload bound  [done; results follow]
- Implemented (what-ifs; sweeps only, as specified):
  - F6 (SwitchFeatures.F6 -> CeriumParams.switch_rescale): rescale lowered via the
    switch.
    - Owners INTT the dropped limb(s) and send them up. The switch reduces them
      per destination: drop x (L - drop) x N MACs per polynomial (the BConv of a
      DoubleRescale).
    - Each GPU receives its own remaining limbs (coefficient form), then NTTs,
      subtracts and scales.
  - F7 (F7 / F7_stream -> switch_accumulate[_stream]): the aggregation key switch
    keeps its per-GPU giant steps.
    - Each GPU then sends its (L + K)-limb partial of both polynomials up; the
      switch sums them ((P - 1)(L + K) N adds per polynomial).
    - Each GPU receives its own output limbs plus the K (+ r) extension limbs and
      ModDowns only those: no replicated ModDown, no ReduceScatter.
    - F7_stream sends every giant step's partial as it is produced.
  - F8 bound (GpuModel.offload_kinds): chosen kernel kinds take no GPU time, with
    no data movement. It is an upper bound on any in-switch placement of them.
  - F6 and F7 are gated by CC like F1-F5 (run.build), and the scheduler warns.
  - experiments/e10_switch_whatifs.py (results/e10_switch_whatifs): bootstrap.csv
    and fig_e10_bootstrap.pdf (bootstrap at P = 8, MAC rate 1x / 10x / free, both
    latency models); suite.csv (EvalMod, LinTrans, HELR, ResNet-20 at 10x).
- Files:
  - simfhe/multigpu/{lowering,cerium_params,gpu_model}.py
  - simfhe/netsim/{analytic,scheduler}.py
  - simfhe/run.py
  - experiments/e10_switch_whatifs.py
  - tests/test_switch_bconv.py
- Tests: pytest: 342 passed, 1 skipped. New pins:
  - F6 hand check (MACs 2 x drop x (L - drop) x N; up 2 x drop; down
    2 (L - drop); no collective);
  - F7: no ReduceScatter; 1 accumulate, or g when streamed; up 2 (L + K) per GPU;
    down 2 (L + P K); ModDown output limbs = L in all; ModDown ops below 1/4 of the
    replicated ones;
  - F8 zero-time offload;
  - G2 flags from the config, and their CC gating.
- Experiments (scratch; results at the next clean commit). Bootstrap at P = 8, time
  vs as implemented, alpha_beta (nccl):
  - F1-F4 0.992 (0.994).
  - F5 at 10x: 0.919 (1.184).
  - F6: 0.989 (1.002).
  - F7: 0.964 (0.963). Its value is independent of the MAC rate, since only
    adds move to the switch.
  - F7 stream: 0.951 (1.084).
  - F5 + F6 + F7 at 10x: 0.908 (1.279).
  - F8 bound: BConv kernels free 0.632 (0.689); plus the key multiply 0.494
    (0.572).
  - Reading: free BConv and key multiplies would be worth up to 2x. The real F5 /
    F6 lowerings get little of that, because every switch op is a round trip.
    F7 is the one switch what-if that helps under NCCL latencies (-3.7%): it
    removes a collective and the ModDown replicated on every GPU, and adds none.
  - Suite at 10x (alpha_beta / nccl):
    - LinTrans: F5 + F6 + F7 0.875 / 0.944; F7 0.946 / 0.945.
    - HELR: F6 0.959 / 0.959; F5 + F6 + F7 0.895 / 1.209.
    - EvalMod: F7 1.000 (no aggregation key switch); F5 0.863 / 1.384.
    - ResNet-20: F7 0.988 / 0.986.
- Report-ready: yes, once generated (READY FOR REPORT: G2 / E10).
- Commit: 8929485; results b1db979.
- Open issues / next: D (packet level), then E (trace inputs).

## 2026-11-25 02:57  B3  E4 topology study  [done; results follow]
- Implemented: experiments/e4_topology.py (results/e4_topology), per fhe-sim's spec.
  - fig_e4_fabrics.pdf (workloads.csv), at equal per-GPU bandwidth (18 x 40.1 GB/s):
    - the bootstrap at P = 8 on switch8 / mesh8 / ring8 / pcie8 (PCIe latencies, no
      NVLS), plus "pcie8, 48 GB/s (real)";
    - the bootstrap and the Llama QKV projection (llama_matmul; Cerium has no 16-GPU
      transformer programs) at P = 16 on nvl16 and b200x16;
    - ring only, NCCL pick and best, under both latency models (alpha-beta light).
  - fig_e4_crossover.pdf (crossover.csv): the fastest AllGather (best, nccl model)
    vs buffer size and P on switch8 / ring8 / mesh8 / b200x16, with the
    bootstrap's AllGather sizes at P = 8 (E2) drawn as lines. HD is labeled "not in
    NCCL"; under nccl, best omits direct.
  - CSV only:
    - busbw.csv (E4a): nccl-tests-style busBW vs size;
    - switch_vs_bw.csv (E4d): F1-F4 vs 1.5x / 2x link bandwidth;
    - scaling.csv (E4e): the bootstrap at P = 1 ... 16. Cerium's digit tables stop
      at 16, so P = 32 / 64 would need invented digit splits.
  - Consistency fix: the topology path applies NCCL's Blackwell ring plateau
    factor for rings inside one NVLink domain, as the switch does. Ring only now
    costs the same on switch8 / mesh8 / ring8 at equal bandwidth; pinned.
- Files:
  - experiments/e4_topology.py
  - simfhe/netsim/analytic.py
  - tests/test_topology.py
- Tests: pytest: 336 passed, 1 skipped.
- Experiments (scratch; results at the next clean commit). Nccl model, time vs
  ring only on one NVLink switch:
  - Bootstrap, P = 8:
    - switch8: NCCL pick 0.976, best 0.897 (HD on 68 AllGathers);
    - mesh8: 1.000 / 1.000 / 0.985; ring8: 1.000 / 1.000 / 0.972;
    - pcie8 at equal bandwidth: 1.009 / 1.009 / 0.930;
    - pcie8 at 48 GB/s: 1.855 / 1.855 / 1.777.
  - Bootstrap, P = 16:
    - nvl16: NCCL pick 0.853, best 0.778;
    - b200x16: ring only 1.626, NCCL pick 1.588, best 0.857 (HD for the 50
      collectives inside one server, hierarchical for the 19 that span both).
  - QKV projection, P = 16:
    - nvl16: 0.802 / 0.763;
    - b200x16: ring only and NCCL pick 1.632, best 0.860 (hierarchical).
  - E4d, bootstrap at P = 8 (nccl): F1-F4 0.994; 1.5x bandwidth 0.973; 2x
    bandwidth 0.956. Extra bandwidth beats the switch features, because the
    bootstrap's collectives are latency-bound below NVLS's 25 us.
  - E4e: the bootstrap speedup on one switch saturates, 1.52 / 1.80 / 1.93 / 1.99x
    at P = 2/4/8/16, with exposed comm rising from 7% to 36%.
- Report-ready: yes, once generated (READY FOR REPORT: E4).
- Commit: 8c3fc79; results d26f5c3; RESULTS.md dd08f1b. Crossover (CSV): HD wins
  below 8 MiB on ring8 and 4 MiB on mesh8 at P = 8; hierarchical from 2 MiB on
  b200x16 at P = 16 (fhe-sim's correction of my review message).
- Open issues / next: G2 (optional F6-F8 what-ifs), then D (packet level), then E
  (trace inputs).

## 2026-11-25 02:45  B1 fixes + B2  Hierarchical order, NCCL per-step latency; L1.5 link queues  [done]
- Implemented:
  - B1 fixes (fhe-sim review):
    - Hierarchical AllGather now mirrors the ReduceScatter: the slow dimension
      first on the small chunk, the fast one last.
    - Under the nccl model each step pays hwLat on dimension 0 and the slow
      dimension's own latency only when it crosses it. _flat_cost returns the
      per-step NCCL latency sum.
    - On a ring topology, the halving-doubling distance-n/2 step splits over both
      directions (h/2 messages per directed link).
    - "best" omits direct under the nccl model (not an NCCL algorithm); it stays
      under alpha_beta.
    - Docstring: halving-doubling is topology-unaware recursive doubling (its
      largest exchange crosses the NIC on b200x16).
  - B2, L1.5 (ScheduleConfig.link_queues; run.fidelity "L1.5"):
    - a collective's bandwidth part is cut into chunk_bytes chunks (512 KiB, at
      most 64 per event);
    - each GPU uplink and downlink it uses is a FIFO queue; a chunk takes the
      earliest common free window on all its links (backfilling gaps);
    - latency and staging stay as in L1;
    - link intervals are logged from the first chunk to the last.
- Files:
  - simfhe/netsim/{topo_time,analytic,scheduler}.py
  - simfhe/run.py
  - tests/test_topology.py
- Tests: pytest: 335 passed, 1 skipped. New pins:
  - hierarchical b200x16 hand checks at 256 MiB: AR bandwidth 2 fast + 2 slow =
    1.322 ms, AG 0.661 ms;
  - NCCL latencies: hierarchical AR 8.4 + 14 x 3.4 + 2 x 5 = 66.0 us; HD AR
    38.8 us; HD AG 23.6 us;
  - "best" without direct under nccl;
  - L1.5 = L1 exactly without contention (bootstrap P = 8);
  - L1.5 slower than L1 when collectives overlap (serialize off);
  - fidelity L2 rejected.
- Experiments (scratch):
  - L1.5 / L1 makespan ratio: 1.000000 for the bootstrap, Llama, BERT and the
    ring8 bootstrap; 1.0014 for the bootstrap with serialize_collectives off.
  - b200x16 at 256 MiB (nccl): hierarchical AR 1.39 ms vs ring 10.2 ms, about 4x
    faster than direct and HD (5.4 and 5.7 ms).
- Report-ready: no (B3 next).
- Commit: fa975fe.
- Open issues / next: B3 / E4, as fhe-sim specified:
  - (1) workload vs fabric at equal per-GPU bandwidth: the bootstrap at P = 8 on
    switch / mesh / ring / pcie, and a bootstrap plus a transformer app on b200x16
    and nvl16 at P = 16, each with ring only, the NCCL pick and best, under both
    latency models;
  - (2) a crossover map with E2's message sizes overlaid. Direct dashed (what-if)
    under nccl; HD labeled "not in NCCL".

## 2026-11-25 02:35  B1  Topology presets; halving-doubling, tree, hierarchical; "best" algorithm choice  [done]
- Implemented:
  - topology.py: Dim(kind, size, bw_GBps, latency_us) with kinds switch,
    fully_connected, ring and pcie.
    - Fabric.dims; Fabric.dimensions; Fabric.group_dims(n), the dimensions a
      contiguous group uses.
    - Fabric.legacy_switch: no dims means the Milestone A single switch and its
      unchanged cost model.
    - Presets (PLAN 5.1): mesh4 (FullyConnected(4), 721.8 GB/s per GPU), ring8,
      pcie8 (48 GB/s, PCIe latencies, no NVLS), b200x16 ([Switch(8), Switch(2)],
      50 GB/s per-GPU NIC, 5 us), and nvl16 / nvl32 / nvl64 (single switches,
      what-if).
  - collectives: Algorithm.HALVING_DOUBLING, TREE (AllReduce only) and
    HIERARCHICAL.
    - Volumes: halving-doubling and hierarchical as ring; tree about 2 S each way.
    - Steps: halving-doubling log2 P; tree 2 log2 P.
  - topo_time.py: an ASTRA-sim-style per-message model with link sharing inside a
    step.
    - Shift-d and all-to-all steps per dimension kind.
    - Ring algorithm: full GPU bandwidth via rings over disjoint links (mesh) or
      counter-rotating rings (ring). Halving-doubling: one pair link, and ring
      contention (h hops, h messages per link). Direct across dimensions: each
      dimension carries its peers' messages.
    - Hierarchical (localBWAware): ReduceScatter on the fast dimension first on the
      full buffer, AllGather in reverse.
    - Tree: 2 log2 P latency steps plus 2 S / bw.
    - Latency: alpha_beta hops x dimension latency (+ the switch traversal) plus
      sync. nccl: baseLat + steps x hwLat (NVLink or PCIe), and the slow
      dimension's own latency for multi-dimension steps.
  - analytic:
    - topo_time times the B1 algorithms on any fabric and every non-switch
      algorithm on B1 fabrics;
    - "best" choice (lowest predicted time over ring, direct, halving-doubling for
      powers of two, tree for AllReduce, hierarchical across dimensions, NVLS
      inside one switch);
    - nccl_like is unchanged (ring / NVLS), and offers NVLS only inside one switch
      dimension;
    - NetConfig rejects an algorithm for a collective it does not implement.
- Files:
  - simfhe/netsim/{topology,collectives,analytic,topo_time}.py
  - tests/test_topology.py
- Tests: pytest: 330 passed, 1 skipped. Existing results unchanged (regression
  hash; all prior tests pass). New pins:
  - presets and group_dims;
  - ring on a mesh (hand check);
  - halving-doubling contention on a ring;
  - NIC-bound rings and direct on b200x16, where hierarchical is the fastest
    AllReduce;
  - tree volume and steps;
  - best = min over the candidates;
  - legacy nccl_like candidates;
  - the bootstrap runs on every preset, and PCIe is the slowest.
- Experiments: none yet (B3 / E4a-e next). Sanity at 256 MiB, nccl model:
  - b200x16 AllReduce: hierarchical 3.6 ms vs ring 10.2 ms;
  - ring8 AllGather: halving-doubling 1.97 ms vs ring 0.36 ms;
  - pcie8: about 48 GB/s busBW.
- Report-ready: no.
- Commit: 20c075d (fixes in the next entry).
- Open issues / next: B2 (L1.5 chunk-level FIFO link queues), then B3 (E4a-e).

## 2026-11-25 02:05  G1 (part 2) + C2 fix  E9; one-step switch BConv; F5 gated by CC; one-way p2p  [done; results follow]
- Implemented (fhe-sim review of C2 and G1 part 1):
  - G1 fix 1 (the spec's double count): a switch BConv is the shape of an in-switch
    ReduceScatter, so it pays ONE switch step latency. Streaming: lat + op +
    max(up, MACs, down); store-and-forward: lat + up + op + MACs + down. New
    knob switch_compute.step_latency_scale scales F5's step only (NVLS's 25 us is
    NCCL software overhead).
  - G1 fix 2: F5 is gated by CC like F1-F4. run.build only sets
    cp.switch_bconv when security.switch_features_available(); otherwise the
    scheduler warns "F5 requested but ... unavailable".
  - C2 fix: task_only point-to-point moves are one-way (CommEvent.one_way: a
    2-rank AllGather whose empty rank sends nothing, so the wire bytes are the
    real bytes; times unchanged).
    - mappings.csv gains real_GiB; fig_mappings hatches the padding part of each
      bytes bar; the axis reads "GiB sent by GPUs".
  - experiments/e9_switch_bconv.py (results/e9_switch_bconv):
    - (a) one KS and a hoisted group of 4 at P = 2/4/8: MAC rate swept 0.1x to
      100x B200-equivalents under nccl and alpha_beta, streaming / store-forward /
      half step latency, with break-even rates and the infinite-rate floor
      (break_even.csv, fig_e9_ks.pdf);
    - (b) the bootstrap at P = 8: the same sweep, plus a breakdown with the
      switch busy time (fig_e9_bootstrap.pdf, fig_e9_breakdown.pdf);
    - (c) suite sweep at P = 8 (fig_e9_suite.pdf);
    - (d) total work vs P (fig_e9_total_work.pdf);
    - bytes table for one KS (bytes_table.csv / .tex).
- Files:
  - simfhe/netsim/{switch_compute,analytic,scheduler}.py
  - simfhe/multigpu/{events,lowering}.py
  - simfhe/run.py
  - simfhe/workloads/inventory.py
  - experiments/{e9_switch_bconv,c2_mappings}.py
  - tests/{test_switch_bconv,test_transformer}.py
- Tests: pytest: 318 passed, 1 skipped. New pins: one-step timing (streaming,
  store-forward, half latency); F5 off with CC on and on with exempt / NVLS kept;
  task_only wire = real.
- Experiments (scratch; results at the next clean commit). Break-even rates in
  B200-equivalents; floor = time with MACs free, relative to as implemented:
  - One KS at P = 8:
    - nccl: break-even 1.45x, floor 0.757;
    - alpha_beta: break-even 1.34x, floor 0.603;
    - half step latency under nccl: break-even 0.98x, floor 0.603.
  - Hoisted group of 4 at P = 8: never under nccl (floor 1.061). Under alpha_beta,
    break-even 1.88x, floor 0.775. Every rotation's ModDown becomes a switch round
    trip, whereas as implemented the group shares one AllGather.
  - Bootstrap at P = 8: never under nccl (floor 1.184; with half latency, 2.33x and
    0.983). alpha_beta: 1.68x, floor 0.919.
  - Suite at P = 8, F5 at 100x, alpha_beta (nccl): EvalMod 0.863 (1.384), LinTrans
    0.929 (0.999), Bootstrap 0.919 (1.184), HELR 0.936 (1.237), ResNet-20 0.965
    (1.097), BERT 1.015 (1.129), Llama 1.000 (no multi-GPU broadcast KS).
  - Total work for one KS: GPU ops + switch ops = 1.00x the 1-GPU ops at every P
    (as implemented: 1.19 / 1.57 / 2.33 / 3.85 at P = 2/4/8/16). The GPUs alone do
    0.585x.
  - Bytes for one KS at P = 8, busiest GPU up / down, all GPUs up / down (MiB):
    - ring AG: 12.25 / 12.25, 98 / 98;
    - F1 multicast: 1.75 / 12.25, 14 / 98;
    - F5: 2.75 / 10.75, 19.25 / 76.75.
  - C2 after the fix, P = 8, GiB sent / real:
    - Llama: cerium 1795 / 282; task_only 162 / 162.
    - Cerium's 282 real GiB: 216.6 come from 192 ring AllGathers, which forward a
      1-GPU source's limbs P - 1 = 7 hops (real / payload = 7.00), and 65.2 from 418
      NVLS multicasts, sent once.
- Report-ready: yes, once generated (READY FOR REPORT: G1 / E9, C2 update).
- Commit: 1dea460; results 00992f6; plot polish 4329d5c / c9b37cf.
- Open issues / next: Milestone B (topology presets, halving-doubling / tree /
  hierarchical, L1.5, E4-ready).

## 2026-11-25 01:42  A9  Report hand-off: results index  [done]
- Implemented: docs/RESULTS.md indexes every results directory.
  - For each: the command, what it shows, its headline numbers and its status
    (report-ready = reviewed and in the paper; ready = sent as READY FOR REPORT).
  - It also lists the caveats every use must carry: inferred cross-partition
    padding (E4 held); NCCL call counts depend on pipeline_chunks; Llama is
    simulated as 32 x one block; everything except the C0 calibration is a
    prediction.
  - Reproducibility record: at HEAD 7359868 all nine earlier experiments re-run
    into scratch and match their committed CSVs exactly (17 files, maximum
    relative difference 0).
- Files: docs/RESULTS.md, docs/STATUS.md.
- Tests: pytest: 315 passed, 1 skipped (unchanged; docs only).
- Report-ready: yes (READY FOR REPORT: A9, docs/RESULTS.md).
- Commit: 153f80d.
- Open issues / next: G1 E9.

## 2026-11-25 01:30  G1 (part 1)  F5 in-switch basis conversion: engine, lowering, scheduler  [in progress]
- Implemented, per fhe-sim's G1 spec:
  - simfhe/netsim/switch_compute.py: SwitchCompute knobs (system.switch_compute):
    - mac_rate_per_s (1e12, a placeholder that E9 sweeps), lanes 1, op_latency_us
      1.0, streaming on, block_coeffs 1024, sram_bytes;
    - gpu_equivalent_rate(): 1 GPU-equivalent = the calibrated GPU's modular op
      rate / 2 MACs/s (1 B200 = 3.12e12);
    - time_switch_op(): one step's latency each way (switch_step: NVLS latency
      under nccl, one alpha-beta step otherwise; CC applies), plus bytes over the
      link, plus op latency + MACs / lane rate. Streaming takes the max of up,
      compute and down; store-and-forward takes their sum;
    - SRAM need: in_limbs x block (streaming) or in_limbs x N words.
  - SwitchOpEvent and Trace.switch_op().
  - SwitchFeatures.F5, a structural choice: run.build sets CeriumParams.switch_bconv,
    and bcast_ks lowers through _bcast_ks_f5:
    - GPU INTT + qhat^-1; UP own limbs; switch ModUp; DOWN per digit (own limbs not
      in the digit + the GPU's round-robin share of the K special limbs);
    - GPU NTT, key multiply and Pmu over own + share; INTT of the share + qhat^-1;
    - UP the shares; switch ModDown; DOWN own limbs; GPU NTT, subtract, P^-1;
    - a hoisted group shares one ModUp.
    - Not applied: the aggregation key switch (its BConvs are already local),
      keyswitch2 (one-limb digits), P = 1.
  - Scheduler: a switch op occupies its group's comm streams (serialized with the
    collectives) and one engine lane. Lanes serve requests by arrival time: an op may
    fill an idle gap, found by bisect over each lane's busy intervals.
  - Metrics: summary["switch_compute"] (events, MACs, busy_us, up / down bytes,
    sram_peak_bytes, the MAC rate in GPU-equivalents); critical-path "switch_bconv";
    a Perfetto track per lane.
- Files:
  - simfhe/netsim/{switch_compute,analytic,scheduler}.py
  - simfhe/multigpu/{events,lowering,cerium_params}.py
  - simfhe/obs/{log,metrics,export}.py
  - simfhe/run.py
  - tests/test_switch_bconv.py
- Tests: pytest: 315 passed, 1 skipped. Pinned:
  - MAC hand checks at L = 51, P = 8: ModUp 171,245,568; ModDown 86,900,736; total
    258,146,304;
  - bytes conserved (ModUp up = L limbs; down = sum of (L - alpha_d) + 4K; ModDown
    up 2K, down 2L);
  - total ops (GPU + 2 x MACs) at P = 8 equal the 1-GPU ops to 1%; without F5 they
    are 2.33x;
  - a hoisted group has 1 ModUp and r ModDowns;
  - F5 off, or P = 1, leaves the lowering unchanged;
  - the timing formulas (streaming and store-and-forward) and the SRAM need;
  - lanes contend (1 lane serializes, 2 overlap);
  - the config path.
  - First look: one key switch at P = 8 takes 409.7 us with F5 at 1e12 MAC/s
    (0.32 GPU-equivalents) vs 161.9 us as implemented. E9 sweeps the rate for the
    break-even.
- Report-ready: no (E9 next).
- Commit: be65c28.
- Open issues / next: E9 (a)-(d), the bytes table, and the suite sweep (bootstrap-level
  kernels, HELR, ResNet-20).

## 2026-11-25 01:29  C2  GPU mappings (cerium / limb_only / task_only); summary figure polish  [done; results follow]
- Implemented:
  - inventory option mapping, rules in inventory.remap:
    - limb_only: one stream over all P GPUs, every op limb-split, bootstraps on all
      GPUs; no ciphertext moves.
    - task_only: single-GPU streams. Cerium's stream count is kept; a phase Cerium
      limb-splits over all GPUs gets min(P, its widest op count) streams. Every
      ciphertext move (each multicast delivery) is point-to-point (op "p2p"): it
      keeps Cerium's dependencies (an input waits for the phase's inputs, an output
      for its stream) and costs a 2-GPU AllGather.
  - Fix: dependency tuples are deduplicated (_uniq), and a group's state is dropped
    from the phase barrier only when its last chunk's output moves cover it.
    - Without this, ResNet-20 task_only grew its tuples exponentially: a 91 GB
      process, killed.
    - Cerium-mapping times are unchanged: c_validation values reproduce exactly.
  - experiments/c2_mappings.py: mappings.csv and fig_mappings.pdf (speedup and
    wire GiB at P = 8, apps as rows). P = 16 is not compared, since Cerium's
    transformer programs assert gpus in [2, 4, 8].
  - suite_eval polish (fhe-sim): a "light = NVLS" legend entry in the switch panel;
    model dots drawn over the Cerium circles in the speedup panel.
- Files:
  - simfhe/workloads/inventory.py
  - experiments/{c2_mappings,suite_eval}.py
  - tests/test_transformer.py
- Tests: pytest: 315 passed, 1 skipped. Pinned:
  - every mapping keeps 184 bootstraps;
  - limb_only moves ciphertexts only inside bootstraps, and its widest group is P;
  - task_only collectives span 2 GPUs;
  - all mappings agree at P = 1.
- Experiments (scratch; results/c2_mappings at the next clean commit). Speedup and
  wire GiB per run at P = 8:
  - Llama: cerium 5.66x, 1795 GiB; limb_only 1.07x, 17500 GiB, 43% exposed comm;
    task_only 5.65x, 324 GiB.
  - BERT: cerium 3.31x, 226 GiB; limb_only 1.14x, 2704 GiB; task_only 2.93x,
    9.4 GiB. Cerium wins here with 2-GPU bootstraps and the limb-split O projection.
  - ResNet-20: cerium 1.52x; limb_only 1.24x; task_only 0.99x (only its bootstraps
    can use more GPUs).
  - Reading:
    - limb-splitting everything is hopeless for transformers (a key switch per
      rotation becomes an AllGather);
    - Cerium's streams are what scales;
    - Llama's task_only bytes show that Cerium's P-partition moves are mostly the
      inferred padding (E4 caveat).
- Report-ready: yes (READY FOR REPORT: C2, results/c2_mappings).
- Commit: 3548a1d; results 7359868 (generated at be65c28).
- Open issues / next: A9 index (docs/RESULTS.md), then G1 / E9.

## 2026-11-25 00:30  E8  Suite-wide evaluation (T2 kernels + T3 apps), summary figure*  [done; results follow]
- Implemented: experiments/suite_eval.py, rewritten for the full suite.
  - 13 workloads, as rows in one fixed order in every figure:
    - T2: LinTrans, EvalMod, Bootstrap, Matmul (QKV), Softmax, RMSNorm, SiLU, GELU,
      LayerNorm;
    - T3: Llama-3-8B, BERT-base, ResNet-20, HELR;
    - a thin line separates the tiers. T1 stays the separate table (t1_ops).
  - Five single-column figures, one legend row each:
    - traffic: payload share by collective type, absolute GiB per run at right.
      Padding is hatched in two kinds: key switch, and "padding (inferred)" for
      cross-partition moves, which is our reading of Drm and stays labeled until E4;
    - scaling: dots at P = 2/4/8, Cerium published hollow;
    - switch: +F1/+F2/+F4 vs ring only, ideal solid, NVLS light;
    - CC: three variants;
    - breakdown: work / fixed / exposed comm / idle.
  - fig_suite_summary.pdf: the two-column figure*. The five panels sit side by
    side and share one row per app.
  - Bytes are whole-run (Llama x 32). NCCL call counts are kept only as
    nccl_calls_model: they depend on pipeline_chunks (fhe-sim review).
- Files: experiments/suite_eval.py, tests/test_suite.py (end-to-end smoke test on
  two apps; payload parts sum to the total).
- Tests: pytest: 303 passed, 1 skipped.
- Experiments (results/suite_eval, generated at the clean commit after this one).
  At P = 8:
  - Speedups:
    - kernels: LinTrans 2.41, EvalMod 2.19, Bootstrap 1.93, Matmul 5.14, Softmax
      7.80, RMSNorm 1.79, SiLU 6.94, GELU 5.99, LayerNorm 0.98;
    - apps: Llama 5.66, BERT 3.31, ResNet-20 1.52, HELR 0.99.
    - Serial tails: RMSNorm and LayerNorm run on GPU 0; ResNet-20 is multi-GPU
      only inside bootstraps.
  - Payload per run: Llama 336 GiB, of which 71% is cross-partition padding
    (inferred); BERT 163 GiB, 10% padding; ResNet-20 10 GiB; bootstrap 0.50 GiB.
  - Ideal switch +F4 vs ring: HELR 0.848, EvalMod 0.928, bootstrap 0.934, Matmul
    0.949, Llama 0.991, BERT 0.998.
  - CC on: HELR 1.141, Matmul 1.041, bootstrap 1.036, ResNet-20 1.019, Llama 1.004,
    BERT 1.002. FHE exempt: 1.000 everywhere.
  - Breakdown: exposed comm is largest for HELR (39%), EvalMod (44%) and bootstrap
    (30%). Idle dominates BERT (53%), ResNet-20 (47%) and RMSNorm (72%).
- Report-ready: yes (READY FOR REPORT: E8, results/suite_eval).
- Commit: 92f7b82; results 638991c.
- Open issues / next: C2 mappings (cerium / limb_only / task_only); A9 hand-off.

## 2026-11-25 00:09  C3 (follow-up)  GPU-to-GPU hiding: per-stream receives, pipelining; T2 kernels  [in progress]
- Implemented (fhe-sim review of C3: Llama comm_hidden_fraction was 0% vs
  Cerium's 58% on 4 GPUs):
  - The cause:
    - every receive between the P-partition and the streams was a barrier: it
      waited for all streams, and every stream waited for all receives;
    - each stream's work was one block, so its outputs left only when all of its
      calls were done.
  - Fix (inventory._phase):
    - a move carrying one stream's ciphertexts waits only for that stream (as a
      Drm node depends on its producer in Cerium's graph);
    - each stream is cut into K sequential chunks (pipeline_chunks, default 8).
      Chunk k waits for its share of the inputs; multicast inputs come in K chained
      parts shared by all streams. Chunk k's outputs leave when it ends;
    - program order interleaves streams chunk by chunk;
    - serialize_collectives still orders all moves (prev_nccl);
    - moves of a phase run by one all-GPU group, and multicast moves of outputs,
      stay barriers.
  - T2 transformer kernels in the suite, each one step of an inventory, run
    standalone:
    - llama_matmul (QKV), llama_softmax, llama_rmsnorm and llama_silu;
    - bert_gelu and bert_layernorm.
  - c_validation:
    - validation.csv gains comm_hidden_fraction and exposed_comm_share;
    - new sensitivity rows: pipeline_chunks 1 and 32.
- Files:
  - simfhe/workloads/{inventory,suite}.py
  - experiments/c_validation.py
  - tests/test_transformer.py
- Tests: pytest: 302 passed, 1 skipped. Pinned: Llama comm_hidden_fraction at P = 4
  in [0.5, 0.65], and below 0.15 with pipeline_chunks = 1. The two-block test is
  relaxed to rel 1e-3: block 2's first moves can overlap block 1's last ones, by
  0.5 ms per boundary (under 0.05% for 32 blocks).
- Experiments (scratch; results regenerated at the next clean commit):
  - Llama, GPU-to-GPU communication hidden at P = 2/4/8: 59.6 / 57.7 / 48.1%
    (Cerium: 58% at P = 4). Before the fix: 5.4 / 7.6 / 17.8% with per-stream moves
    only, and 0 / 0 / 0% as committed.
  - Not tuned: as the chunk count K grows, the hidden share at P = 4 converges, at
    7.6 / 37.4 / 50.4 / 57.7 / 59.0 / 59.4% for K = 1/2/4/8/16/32. K = 8 is within
    2 points of the limit and keeps a block at about 105 k events (P = 4).
  - Exposed GPU-to-GPU communication as a share of Llama's makespan: 0.13 / 0.46 /
    1.9% at P = 2/4/8. BERT hides 14.8 / 13.7 / 6.9%.
  - Times move by under 1.5%. Llama at P = 1/2/4/8: 207.9 / 109.5 / 59.7 / 36.7 s
    (-13.7 / -25.5 / -16.0 / -14.6%). BERT: 29.08 / 18.22 / 11.83 / 8.77 s
    (+2.7 / -7.1 / +9.6 / -0.3%).
  - T2 kernels, speedup at P = 8:
    - matmul 4.86x, softmax 7.79x, RMSNorm 1.78x and SiLU 6.81x (Llama);
    - GELU 5.99x and LayerNorm 0.98x (BERT; LayerNorm runs on GPU 0).
- Report-ready: not yet (E8 next).
- Commit: c13f09e; results c70ccf8.
- Open issues / next: E8 suite figures; C2 mappings.

## 2026-11-24 23:45  C3  Host weight streaming (Llama)  [in progress]
- Implemented:
  - HostCopyEvent (simfhe/multigpu/events.py) and Trace.host_copy(). Each GPU has a
    third in-order stream in the scheduler: the host copy stream.
    - GpuModel.host_copy_us(): latency + bytes / (host_link_GBps x host_link_eff /
      min(host_link_share, GPUs streaming)).
    - Knobs, all our assumptions: PCIe Gen5 x16 64 GB/s (A100: 32), eff 0.85, 2
      GPUs per switch uplink, 10 us per copy.
  - Metrics:
    - gpu_breakdown gains host and hidden_host; the breakdown still sums to the
      makespan, since a stall waiting for a copy counts as wait.
    - summary["host"]: bytes, busy_us, exposed_us (copy time on the critical
      path), hidden_fraction = 1 - exposed / the busiest GPU's copy time, and
      compute_overlap_fraction.
    - The critical path names host time, and the Perfetto timeline has a host track.
  - inventory: option host_weights (default: the inventory's simfhe_host_weights;
    "prefetch" for Llama, "off" otherwise).
    - The plaintexts of every multiply-accumulate chain entry are copied before
      their kernels, each GPU its own limbs at host_pt_fraction (1/119). That is a
      separate knob from pt_limb_fraction, the HBM read per product.
    - "prefetch": copies depend only on the copy stream. "exposed": each copy waits
      for its consumer's inputs.
  - Fix: a MAC chain pairs a plaintext multiply only with the add entry right after
    it. This drops a spurious pairing of RMSNorm's 16 weight multiplies with its
    rotate-add tree; times change by under 0.01%.
  - The Llama inventory records the P=2 check (fhe-sim review): no P=2-specific path.
  - c_validation:
    - validation.csv gains host_GB, host_hidden_fraction and host_compute_overlap;
    - new sensitivity rows: host_weights exposed and off (Llama only; BERT's weights
      are resident).
- Files:
  - simfhe/multigpu/{events,lowering,gpu_model}.py
  - simfhe/netsim/scheduler.py
  - simfhe/obs/{log,metrics,export}.py
  - simfhe/workloads/inventory.py
  - simfhe/workloads/inventories/llama3_8b_block.json
  - experiments/c_validation.py
  - tests/test_transformer.py
- Tests: pytest: 283 passed, 1 skipped. Pinned:
  - host bytes per Llama block = 14,389,248 limbs x 256 KiB / 119 = 31.7 GB, at
    P = 1 and 8;
  - prefetch: the makespan equals host-off and hidden_fraction >= 0.99 at P = 4;
  - exposed is more than 5% slower;
  - the copy-time formula; BERT has no host copies.
- Experiments (scratch; results/c_validation regenerated at the next clean commit):
  - Llama moves 31.7 GB per block over the host link (1014 GB for the prefill;
    paper: 982 GB).
  - Prefetched: 100% hidden at P = 1/2/4/8 (Cerium: 99% at P = 4); times are
    unchanged.
  - Exposed (no prefetch): +9.0 / +17.0 / +15.5 / +13.6%, which would give errors
    of -6.0 / -12.7 / -2.3 / -1.6%. Cerium reports the transfer hidden, so prefetch
    stays the default and exposed is an upper bound.
- Report-ready: not yet (E8 suite figures next).
- Commit: ec5de57; results 270fd58.
- Open issues / next: E8 suite figures over all apps, with cross-partition padding
  labeled as inferred; then C2 mappings.

## 2026-11-24 23:19  C (part 3)  BERT-base and ResNet-20; bootstrap variants; MAC accounting  [in progress]
- Implemented:
  - Inventories of BERT-base (one layer + the pooler) and ResNet-20 (the whole
    network), both extracted from Cerium at 6b48704 with file:line references.
    - simfhe_normalization in each JSON records every edit: receive order and
      modeled_in tags (ResNet), arith_gpus and count_scale_by_P (BERT).
  - inventory.py reads all three schemas:
    - per-P mappings, and arithmetic vs bootstrap GPUs per stream;
    - P-tagged ops and the only_if condition;
    - in-stream receives over the aligned block of the larger partition;
    - all key-switch style synonyms, ks2, and bsgs nonzero counts.
  - Bootstrap variants:
    - bootstrap_variants() reads each variant's CtS / StC BSGS table from its
      inventory. bootstrap(structure=...) replays it: toEphemeral (keyswitch2),
      ModRaise to 49 / 52, the last StC stage twice for cp and cp_im, z + conj(z)
      per output, rescale, then a modswitch down to level_out.
    - Before this, every app bootstrap was bootstrap_32K's, raised to level_out + 33.
    - 1-GPU times: b35 14.8 ms (Llama) and 14.5 ms (BERT); b33_2 17.5 ms; b33 16.9
      ms (BERT) and 16.6 ms (ResNet). bootstrap_32K is 14.5 ms.
  - MAC accounting fix (review of C part 2):
    - A plaintext multiply entry and its accumulation adds (same step and level,
      c_pt / 2 <= c_add < c_pt) form c_pt - c_add chains, one kernel each.
    - Every product reads its ciphertext (2 polys) plus pt_limb_fraction of a
      plaintext, as bsgs() pt_mac does. Before, only the input was read.
    - bsgs(pt_fraction) is used for app weights; the bootstrap keeps 1, unchanged.
  - Knobs (inventory.OPTIONS): mac_fusion chain|entry, pt_limb_fraction (1/119),
    b35_pruned.
  - Suite: bert (12 layers + pooler via Trace.repeat) and resnet20.
  - experiments/c_validation.py: validation, sensitivity and variant tables, and
    fig_validation.pdf.
  - common.save_fig(rect=...) for a figure-level legend row.
- Files:
  - simfhe/workloads/{inventory,suite,bootstrap_cerium}.py
  - simfhe/workloads/inventories/{bert_base_layer,resnet20}.json
  - simfhe/multigpu/lowering.py
  - experiments/{c_validation,common}.py
  - tests/test_transformer.py
- Tests: pytest: 279 passed, 1 skipped. New pins:
  - BERT bootstraps per layer 83 / 99 / 83 / 83 at P = 1/2/4/8; 997 for the model
    (1189 at P = 2);
  - ResNet-20: 20 bootstraps (19 b33_relu);
  - Llama: 184, of which 96 b35_2 and 28 b33_2;
  - Llama MAC chains: QKV 768, O 512, VW 1792 + 1792, FFN-O 512;
  - variant rotation counts: Llama b35_2 83, b33_2 86; BERT b35 83; ResNet b33 76;
    and their output levels;
  - 2 blocks = 2x 1 block for Llama and BERT.
- Experiments (scratch run; results/c_validation follows at a clean commit).
  Unfitted, model vs Cerium at P = 1/2/4/8:
  - BERT: 29.1 / 18.2 / 11.9 / 8.81 s vs 28.3 / 19.6 / 10.8 / 8.8 s
    (+2.8 / -7.0 / +9.7 / +0.1%).
  - Llama-3-8B: 207.9 / 109.7 / 60.0 / 37.3 s vs 241 / 147 / 71 / 43 s
    (-13.7 / -25.4 / -15.5 / -13.3%). Before this entry: -22 / -33 / -24 / -22%.
  - Sensitivity, Llama: pt_limb_fraction 1 gives +4.4 to +5.8%; b35_pruned -0.7 to
    -1.1%; mac_fusion entry -0.5%. BERT: every knob moves time by less than 2%.
  - Padding share of the wire bytes at P = 8: Llama 84%, BERT 30%. This is a
    reading of Cerium's Drm (a 1-GPU source partition pads the other ranks), not a
    measurement: E4 is held, pending the user's OK to run Cerium's compiler.
  - Bootstrap share of the 1-GPU busy time: Llama 43%, BERT 51%.
  - ResNet-20: 0.51 / 0.39 / 0.35 / 0.34 s. Only its bootstraps use more than one
    GPU, so the speedup is 1.5x. Prediction only.
- Report-ready: not yet (C3 host link, then E8 suite figures).
- Commit: 028196d; results 14fb227.
- Open issues / next: C3 host weight streaming (a sensitivity row for exposed vs
  hidden); then E8 suite figures; C2 mappings.

## 2026-11-24 22:41  C (part 2)  Llama-3-8B block from Cerium's code  [in progress]
- Implemented:
  - simfhe/workloads/inventories/llama3_8b_block.json: an operation inventory of one
    Llama-3-8B block, extracted from Cerium's llama_cerium.py and bootstrap.py with
    file:line references. It records 12 steps, the stream mapping of each (and of
    each phase), op counts by level (P-dependent counts as expressions), bootstrap
    variants (b35_2, b35, b33_2), the matmul algorithms and the uncertainties.
  - simfhe/workloads/inventory.py turns an inventory into events.
    - Streams map to aligned GPU groups (stream k on group k mod G).
    - One representative per op, repeated with Trace.repeat.
    - Plaintext multiplies and adds are fused: one kernel per op entry and stream.
    - Receives are all-GPU AllGathers (Cerium Drm); rotations follow their hoisting
      style; keyswitch2 variants use one-limb digits.
  - Lowering: bcast_ks(digit_size_one=True) (Cerium keyswitch2); bootstrap
    cts_stages (b33_2 uses 3 CTS stages); Trace.compute(op_scale) for fused kernels.
  - Suite: llama_block (repeat 32; published = the full prefill, 241 / 147 / 71 /
    43 s).
- Files:
  - simfhe/workloads/{inventory,suite,bootstrap_cerium}.py
  - simfhe/workloads/inventories/llama3_8b_block.json
  - simfhe/multigpu/lowering.py
  - tests/test_transformer.py
- Tests: pytest: 261 passed, 1 skipped. Pinned: 184 bootstraps per block at
  P = 1/2/4/8; two blocks take 2x one block to within 1e-5; the stream mapping.
- Experiments: Llama-3-8B prefill, 32 x block, no fitting: 188.5 / 98.9 / 54.1 /
  33.6 s at P = 1/2/4/8 vs Cerium 241 / 147 / 71 / 43. Our speedup at P = 8 is
  5.61x vs 5.60x; absolute times are 22-33% low (no embedding or head; fused-matmul
  cost).
  - At P = 8 a block has 52.8 k events and schedules in 0.4 s.
- Report-ready: not yet (validation rows with BERT).
- Commit: 0e048b8 (C part 2 infrastructure: 5f76713).
- Open issues / next:
  - BERT and ResNet-20 inventories (agents extracting).
  - Host-link weight streaming (C3).
  - Then the suite-wide figures.

## 2026-11-24 22:02  C (part 1)  App suite, T1 operations table, HELR  [in progress]
- Implemented:
  - simfhe/workloads/suite.py: the app suite (tiers op / kernel / app) with
    published times where they exist. Runner workload type "suite" (app: <name>).
    - ops: PtMult, Add, HMult, HRot, HRot x8 (hoisted), giant steps x8, Rescale,
      DoubleRescale, ModRaise;
    - kernels: linear transform (a CTS stage), EvalMod, bootstrap;
    - apps: HELR.
    - Still to come: the transformer kernels, BERT, Llama, ResNet-20 and GPT-2.
  - simfhe/workloads/fhe_ops.py: the T1 operations on the lowering.
  - simfhe/workloads/helr_mg.py: HELR ported from SimFHE's logistic_regression. One
    bootstrap, then 3 iterations over 1024 x 196 (8 data ciphertexts), each consuming
    5 levels (18 -> 3).
  - experiments/t1_ops_table.py writes ops.csv and ops_table.tex (P = 1 and 8).
  - Review fix: set_dotted / get_dotted / the sweep promote a string GPU preset to
    {preset: ...}, so system.gpu.kernel_fixed_us works with --set and in sweeps.
- Files:
  - simfhe/workloads/{suite,fhe_ops,helr_mg}.py, simfhe/run.py, simfhe/obs/sweep.py
  - experiments/t1_ops_table.py
  - tests/test_suite.py, tests/test_run.py
- Tests: pytest: 252 passed, 1 skipped.
- Experiments, T1 at P = 1 -> 8 (us, speedup):
  - PtMult 12.3 -> 5.4 (2.29x)
  - HMult 299 -> 221 (1.35x)
  - HRot 248 -> 162 (1.53x)
  - HRot x8 1121 -> 483 (2.32x)
  - giant steps x8 1470 -> 568 (2.59x)
  - Rescale 38 -> 57 (0.67x)
  - ModRaise 40 -> 57 (0.70x)
  - LinTrans 2080 -> 864 (2.41x)
  - HELR at P = 8: 54.6 ms.
- Report-ready: T1 table (results/t1_ops/), with the next commit.
- Commit: C0 fix 0f45726, E3 results 6020e36; this entry's hash goes in the next
  entry.
- Open issues / next: the BERT and Llama builders (op inventories from Cerium's code
  are being extracted), then the transformer kernels, ResNet-20 and GPT-2.

## 2026-11-24 21:50  C0 fix  One source of truth for the calibration  [done]
- Implemented (C0 review):
  - The calibration lives in GPU presets b200_cerium, h100_cerium and a100_cerium
    (gpu_model.py: CERIUM_KERNEL_FIXED_US = 4.274, CERIUM_SCALE = 1.5608). All three
    baselines and the run defaults use them, so
    `python -m simfhe.run configs/bootstrap_p8.yaml` gives 7.50 ms at P = 8 and
    14.5 ms at P = 1 (tested).
  - experiments/common.calibrated() maps a raw preset to its _cerium version.
  - `with_gpu(..., force=True)` lets overrides win.
  - C0 fits start from the raw b200 preset; a test checks the constants against a
    fresh fit.
  - E3 sensitivity row "kernel_fixed_us 2.0 (same throughput)".
- Files: simfhe/multigpu/gpu_model.py, simfhe/run.py, configs/baseline_*.yaml,
  experiments/{common,c0_accuracy,e3_bootstrap_scaling}.py, tests/test_c0_accuracy.py
- Tests: pytest: 200 passed, 1 skipped.
- Commit: results 41fe7ac were the previous results; this entry's hash goes in the
  next entry.
- Open issues / next: Milestone C with the app suite.

## 2026-11-24 21:32  C0  Results with the new calibration and single-column figures  [done]
- Implemented: results regenerated at b3ed254 (clean) with kernel_fixed_us = 4.274 us
  and scale 1.561.
- Files:
  - results/c0_accuracy/: accuracy.csv, ladder_heldout.csv, fixed_vs_work.csv,
    fig_accuracy.pdf
  - results/e1_keyswitch, e2_bootstrap_traffic, e3_bootstrap_scaling,
    e5_switch_ladder, e6_cc: fig_*.pdf, one figure per file. The old wide PDFs were
    removed.
- Tests: pytest: 198 passed, 1 skipped.
- Key numbers:
  - E3 (B200): 14.5 / 9.56 / 8.07 / 7.50 ms vs Cerium 14.5 / 9.9 / 8.2 / 7.5.
    - Fixed share of the makespan: 19.8 / 23.6 / 27.9 / 29.6%.
    - Ladder at P = 8 (ms): 1 stream 9.91; +2 EvalMod streams 7.51; +AR merge (impl.)
      7.50; +AR merge (all) 7.41.
    - H100 P = 1..8: 23.5 / 14.9 / 11.6 / 10.0 (published 19.5 / 13.7 / 10.6 / 9.7).
    - A100: 40.0 / 24.7 / 18.2 / 14.9 (published 34.2 / 22.5 / 17.9 / 16.5).
    - Sensitivity at P = 8 (ms): staging off 7.04, ring only 7.69, alpha_beta 6.34,
      pre-C0 calibration 5.84.
  - E5 (ring only = 1.0; +F1..+F4):
    - NCCL force: 1.015 / 1.008 / 1.008 / 0.995;
    - NCCL available: 0.988 / 0.976 / 0.976 / 0.970;
    - ideal switch: 0.962 / 0.941 / 0.941 / 0.934;
    - NCCL's choice: 7.50 ms (nccl) and 6.34 ms (alpha_beta).
  - E6: CC on 1.036x (NVLS kept 1.015x, FHE exempt 1.000x); the ring AllReduce
    busBW ratio is 0.852.
  - E1 at P = 8: bcast 162 us, agg (g = 8) 568 us. The op ratios are unchanged.
- Report-ready: yes:
  - fig_accuracy -> results/c0_accuracy/
  - fig_scaling, fig_breakdown -> results/e3_bootstrap_scaling/
  - fig_ks_speedup, fig_ks_total_work -> results/e1_keyswitch/
  - fig_phase_bytes, fig_size_cdf -> results/e2_bootstrap_traffic/
  - fig_switch_ladder, fig_switch_bytes -> results/e5_switch_ladder/
  - cc_table.tex -> results/e6_cc/
- Commit: code 2bc3d9b and b3ed254; this entry's hash goes in the next entry.
- Open issues / next: Milestone C (BERT / Llama).

## 2026-11-24 21:24  C0  Accuracy: affine kernel model, two-parameter calibration  [done]
- Implemented:
  - `GpuModel.kernel_fixed_us` (old name kernel_launch_us still works): a fixed cost
    per fused kernel group (launch / graph gap, ramp and tail of small grids). Kernel
    time = fixed + max(HBM, ops) / eff. Helpers `fixed_us` and `work_us`. Staging and
    fix-up kernels pay the same fixed cost.
  - `net.latency_scale` and `net.collective_overhead_us` (sensitivity knobs).
  - experiments/common.py:
    - `scale_for` is a closed form (T1 = F + W / s at P = 1);
    - `fit_param` fits one extra parameter with s refitted on P = 1;
    - default calibration CALIBRATED_GPU = kernel_fixed_us 4.274 us per event (scale
      1.561), fitted on P = 1 and P = 8, with P = 2 and 4 held out.
  - experiments/c0_accuracy.py: every mechanism fitted on P = 1 + 8, plus
    leave-one-out, the reviewer's fixed-value grid, the held-out ladder, and the
    fixed-vs-work split.
  - Figures (user request): one single-column PDF per figure (3.33 in, 7-8 pt, no
    titles, legend above or direct labels), and `--plot-only` re-plots from the CSVs.
    - E1: fig_ks_speedup, fig_ks_total_work.
    - E2: fig_phase_bytes, fig_size_cdf.
    - E3: fig_scaling (with the roofline-only line), fig_breakdown (work vs fixed
      per kernel).
    - E5: fig_switch_ladder (relative to ring only), fig_switch_bytes.
    - C0: fig_accuracy.
  - PLAN: Milestones C0 and G added, the order of work, F5 moved into scope.
- Files:
  - simfhe/multigpu/gpu_model.py, simfhe/netsim/{analytic,scheduler}.py
  - experiments/*.py
  - tests/test_c0_accuracy.py, tests/test_experiments_a7.py
  - docs/PLAN.md
- Tests: pytest: 198 passed, 1 skipped.
- Experiments (error vs Cerium at P = 1/2/4/8):
  - baseline: 0 / -10.2 / -18.5 / -22.1%.
  - M1 (fixed per kernel group, 4.27 us): 0 / -3.4 / -1.6 / 0%.
    - Leave-one-out fit on P2: c = 6.21, P4 +7.1%, P8 +11.3%.
    - Leave-one-out fit on P4: c = 4.63, P2 -2.8%, P8 +2.1%.
  - M1k (per sub-kernel, 3.11 us): -3.4 / -1.8 at P = 2 / 4.
  - M2 (k = 9.9): -6.1 / -4.5 at P = 2 / 4; its fit on P2 gives P8 +34%.
  - M3 (latency x2.46): -6.8 / -4.7; its fit on P2 gives P8 +43%.
  - M4 (37.7 us per collective): -2.9 / +1.8; fit on P2 gives +10.0 / +9.0.
  - So M1 and M4 both explain the trend, while M2 and M3 do not survive
    leave-one-out.
  - Held-out ladder: a single stream is 1.46x faster than 1 GPU for every mechanism,
    against Cerium's 1.2x slower, a structural mismatch.
  - Fixed per-kernel share of the makespan: 19.8% at P = 1, 29.6% at P = 8. At P = 8
    the per-GPU split is 2.90 ms work, 2.22 ms fixed and 2.27 ms exposed comm.
- Report-ready: results regenerated in the next commits (C0 plus E1-E6 with the new
  calibration and layout).
- Commit: results b6b2367 were the previous results; this entry's hash goes in the
  next entry.
- Open issues / next:
  - The cross-check against GPU-library per-op latencies (Cheddar / Phantom) is not
    done (best effort).
  - Next: Milestone C (BERT / Llama).

## 2026-11-24 20:40  A7  Results: E1, E2, E3, E5, E6  [done; E4 is Milestone B]
- Implemented: results/ generated at df57b7e (clean); calibration scale 1.281 (1-GPU
  B200 bootstrap = 14.5 ms).
- Files: results/{e1_keyswitch,e2_bootstrap_traffic,e3_bootstrap_scaling,
  e5_switch_ladder,e6_cc}/ (config.json, summary.json, CSVs, PDF, command.txt;
  e2 also has run/ with the Perfetto timeline; e6 has cc_table.tex)
- Tests: pytest: 193 passed, 1 skipped.
- Key numbers:
  - E1: bcast per-GPU 3.32x and total ops 2.33x at P = 8; agg (g = 8) 4.53x and
    1.73x.
  - E2 (P = 8):
    - 69 collectives (60 AG, 8 RS, 1 AR) with 507.5 MiB of payload, 12.9% of it
      zero padding.
    - On the wire: 2062 MiB as implemented, 2551 MiB with ring only.
    - All 69 calls are below the ring latency-bandwidth crossover (35 MiB AG/RS,
      31 MiB AR).
  - E3 (B200): predicted 14.5 / 8.89 / 6.69 / 5.84 ms vs published 14.5 / 9.9 /
    8.2 / 7.5, i.e. 2.48x vs 1.93x at P = 8.
    - Ladder at P = 8 (ms): 1 stream 7.58; +2 EvalMod streams 5.85; +AR merge as
      implemented 5.84; +AR merge everywhere 5.76.
    - Bytes on the wire: 1362 MiB with 1 stream, 2066 / 2062 / 2026 MiB after.
    - A small-kernel k of 9.9 limbs would match 1.93x (diagnostic only).
    - Events per GPU: 521 at P = 8, against Cerium's 472 kernels.
  - E5 (P = 8, ring-only baseline; base, +F1, +F2, +F3, +F4, in ms):
    - NCCL model, available: 6.02, 5.93, 5.84, 5.84, 5.79;
    - NCCL model, force: 6.02, 6.14, 6.08, 6.08, 5.98;
    - alpha_beta (both policies): 5.08, 4.83, 4.68, 4.68, 4.63;
    - NCCL's own choice: 5.84 (nccl) and 4.68 (alpha_beta).
    - F1 cuts per-GPU sent bytes from 319 to 179 MiB; F2 cuts received bytes from
      319 to 208 MiB.
  - E6: CC on slows the P = 8 bootstrap 1.047x, 1.019x if NVLS is kept, and 1.000x
    with FHE flows exempt. The ring AllReduce busBW ratio under CC is 0.852 (target
    156/185 = 0.843).
- Report-ready: yes:
  - Fig Q1 -> results/e2_bootstrap_traffic/
  - Fig Q2 -> results/e3_bootstrap_scaling/
  - Fig Q3 -> results/e5_switch_ladder/
  - E6 table -> results/e6_cc/
  - E1 -> results/e1_keyswitch/
- Commit: scripts c294629, figure style df57b7e; this entry's hash goes in the next
  entry.
- Open issues / next:
  - A8 (stretch): BERT layer and Llama block bootstrap counts (83 and 184).
  - The in-switch BConv spec is pending from fhe-sim.

## 2026-11-24 20:22  A7  Experiments and figures: E1, E2, E3, E5, E6  [in progress]
- Implemented:
  - experiments/common.py: named baselines; one-factor calibration (ops_eff and
    hbm_bw_eff scaled together until the 1-GPU B200 bootstrap is 14.5 ms, scale =
    1.281); results writers; plot style (dataviz reference palette, fixed order).
  - E1 (e1_keyswitch.py): bcast and agg (g = 8) at P = 1/2/4/8. Per-GPU speedup,
    total-op growth, collective sizes, time.
  - E2 (e2_bootstrap_traffic.py, Fig Q1) at P = 8:
    - (a) payload S per phase, stacked by collective type, padding hatched;
    - (b) CDF of collective sizes, with NCCL's ring latency-bandwidth crossover;
    - plus the full run directory (Perfetto timeline).
  - E3 (e3_bootstrap_scaling.py, Fig Q2):
    - (a) predicted vs published times (B200; H100 and A100 rows in the CSV);
    - (b) per-GPU breakdown;
    - (c) ladder: single stream, +2 EvalMod streams, +AR merge as implemented,
      +AR merge everywhere (what-if);
    - sensitivity rows, including the small-kernel k that matches Cerium's 1.93x.
  - E5 (e5_switch_ladder.py, Fig Q3): F1-F4 ladder on the ring-only baseline,
    under the nccl and alpha_beta models and the force and available policies (and
    zero_copy rows), with NCCL's own choice as a reference line.
  - E6 (e6_cc.py): CC table (CC off, CC on, NVLS kept, FHE exempt), plus a LaTeX
    snippet.
  - Fabric preset a100x8.
- Files:
  - experiments/{common,e1_keyswitch,e2_bootstrap_traffic,e3_bootstrap_scaling,
    e5_switch_ladder,e6_cc}.py
  - simfhe/netsim/topology.py
  - tests/test_experiments_a7.py
- Tests: pytest: 193 passed, 1 skipped.
- Figure style (user request): vector PDF only (no PNG); Arial first (the server
  lacks Arial, so it falls back to Nimbus Sans; set SIMFHE_FONT_DIR to an Arial TTF);
  pure black text; compact layout; thin black bar borders; a deep print palette
  (navy, brick, teal, ochre, plum) that passes the dataviz checker. Every figure was
  rendered from its PDF and checked for legend overlap.
- Experiments: results/{e1_keyswitch,e2_bootstrap_traffic,e3_bootstrap_scaling,
  e5_switch_ladder,e6_cc}/, generated at the figure-style commit. See the next entry.
- Report-ready: see the next entry.
- Commit: A6 fix was b66f4db; A7 scripts c294629; figure style in the next commit.

## 2026-11-24 20:10  A6 fix  AllReduce merge as implemented; BConv metadata  [done]
- Implemented (A6 review):
  - `workload.allreduce_merge` is now off | cross_partition | all.
    - Default cross_partition: Cerium as implemented, with exactly 1 AllReduce per
      bootstrap, at the EvalMod exit. The rewrite runs before splitting
      (compiler_fusion.cc:622-649) and skips Ags with 2 destinations (:508, :568).
      The agg-KS Ags has 2 (compiler.cc:2757-2762), while the cross-partition reduce
      emits one Ags3 per polynomial (compiler_partition.cc:208-218).
    - "all" is the what-if with 6 AllReduces.
    - Counts at P = 8 are pinned for both.
  - `ComputeEvent.meta`: mod_up and mod_down record their basis conversions
    ([in_limbs, out_limbs] each) and their NTT / INTT limbs, so a later pass can move
    BConv into the switch.
  - `GpuModel.small_kernel_k`: sensitivity knob, efficiency = limbs / (limbs + k),
    off by default.
  - `run.build` accepts `gpu: {preset: <name>, ...}` as documented (this was a bug).
  - Fixed the A6 entry: 186 tests, timestamp 19:52.
- Files:
  - simfhe/workloads/bootstrap_cerium.py, simfhe/multigpu/{lowering,events,gpu_model}.py
  - simfhe/run.py, experiments/common.py, configs/bootstrap_p8.yaml
  - tests/test_bootstrap_cerium.py, tests/test_run.py, tests/test_obs_invariants.py
- Tests: pytest: 189 passed, 1 skipped.
- Report-ready: no
- Commit: A6 was 3299775; this entry's hash goes in the next entry.
- Open issues / next: A7.

## 2026-11-24 19:52  A6  Cerium bootstrap builder  [done]
- Implemented:
  - `simfhe/workloads/bootstrap_cerium.py` replays Cerium's
    benchmarks/bootstrap_32K/bootstrap.py, with file:line references:
    - ModRaise 2 -> 51;
    - CTS: 4 BSGS stages with rescaleLevels = 2, using the multi-GPU step lists (the
      single-GPU lists differ and are used at P = 1);
    - EvalMod: conjugation, degree-30 Chebyshev (multi-GPU version) and 3 double
      angles, on 2 streams of P/2 GPUs;
    - STC: 3 stages with rescaleLevels = 1;
    - final level 18 at every P.
  - New lowering functions:
    - local operations: `elementwise`, `combine`, `tensor`, `modswitch`, `relinearize`;
    - `bsgs`: Cerium's BsgsMultiplyAccumulate, with hoisted broadcast baby steps,
      plaintext multiply-accumulate per giant step, and one aggregation key switch
      with the rescale fused;
    - `receive` (AllGather into sub-groups) and `reduce` (ReduceScatter back to the
      full group).
  - `agg_ks` changes:
    - `rescale_levels`: the dropped limbs become extension limbs of the ModDown, as in
      Cerium's terms.h;
    - `merge_ct1`: Cerium's AllReduce rewrite, i.e. a ReduceScatter of ct0 plus an
      AllReduce of ct1, after which the next broadcast key switch runs the INTT over
      all limbs and skips its AllGather.
  - Knobs: `evalmod_streams` (1 or 2) and `allreduce_merge` (default on, as in
    Cerium's bootstrap).
  - Workload type `bootstrap` in the runner; example config configs/bootstrap_p8.yaml.
- Files:
  - simfhe/workloads/bootstrap_cerium.py, simfhe/multigpu/lowering.py, simfhe/run.py
  - configs/bootstrap_p8.yaml
  - tests/test_bootstrap_cerium.py
- Tests: pytest: 186 passed, 1 skipped.
  - Collective counts per bootstrap at P = 8, without the merge: 1 ModRaise AG, 31
    bcast AGs, 7 agg RSs, 28 rescale AGs, 1 sub-group AG and 1 sub-group RS.
  - With the merge: 6 AllReduces replace 6 AGs.
  - At P = 2 the streams are single GPUs, so EvalMod has no collectives.
  - The PLAN 7.6 invariants hold on the bootstrap at every P.
- Experiments: none yet. Uncalibrated sample under Cerium as implemented: 18.48 /
  11.26 / 8.18 / 6.82 ms at P = 1 / 2 / 4 / 8.
  - Compute events per GPU: 673 (P = 1), 529, 527 and 521, against Cerium's 472 fused
    kernels.
  - GPU 0 runs 55.7 G modular ops (P = 1) and 14.5 G (P = 8).
- Report-ready: no (E3 calibration and figures in A7)
- Commit: A5 fixes were 52f56bd; this entry's hash goes in the next entry.
- Open issues / next:
  - Cerium's rewrite requires a single-destination ReduceScatter; whether the
    two-polynomial key-switch ReduceScatter qualifies in Cerium is not verified, so
    the merge is a knob.
  - The bootstrap is a dependency chain on each GPU, so comm is never hidden by
    compute (hidden fraction 0). Overlap comes only from the two EvalMod streams on
    disjoint GPUs.
  - Next step: A7 (E1, E2, E3, E5, E6 figures).

## 2026-11-24 19:50  A5 fixes  Staging sizes, switch policy, zero_copy  [done]
- Implemented (A5 review fixes):
  - Staging copy sizes follow what Cerium copies: real limbs only, per rank, with the
    slowest rank setting the time (evaluator.cpp drm / ags / ard).
    - AG: in = own limbs, out = all real limbs.
    - RS: in = all real limbs, out = own limbs.
    - AR: in = out = all real limbs.
    - The mod fix-up is fused into the copy-out, so it costs no extra pass.
    - Pinned at P = 8 on B200: agg RS 10.50 us, bcast AG 5.75, rescale AG 1.33,
      double-rescale AG 1.49.
  - `switch.policy`: "force" (default; the earlier behavior) or "available" (a feature
    only adds the switch algorithm as a candidate, and the fastest wins).
    - Recorded in summary.json and sweep.csv.
    - Ladder on mixed, Cerium as implemented (base, +F1..+F4), in us:
      - force: 1236.3, 1260.7, 1272.0, 1272.0, 1232.2;
      - available: 1236.3, 1236.3, 1236.3, 1236.3, 1206.7 (never slower; tested).
    - Forcing F1 is slower because NCCL's model rates NVLS above ring for the P/2
      half-group AllGathers.
  - `schedule.zero_copy` (what-if, overrides staging): reductions pay a separate mod
    fix-up pass, which F3 removes. Without it, F3 = 0 by construction, because the
    fix-up rides on the mandatory copy-out.
  - Summary warning "hypothetical: N GPUs on one <preset> switch" when P exceeds the
    preset's `max_gpus` (8).
- Files:
  - simfhe/netsim/{analytic,scheduler,topology}.py, simfhe/obs/{metrics,sweep}.py
  - tests/test_obs_invariants.py, tests/test_run.py
- Tests: pytest: 170 passed, 1 skipped.
- Report-ready: no
- Commit: A5 was d1bf749; this entry's hash goes in the next entry.
- Open issues / next: A6 (bootstrap builder).

## 2026-11-24 19:30  A5  Config files, runner, sweeps, baselines  [done]
- Implemented:
  - `simfhe/run.py`: `python -m simfhe.run <config.yaml> [--set key=value] [--out dir]`.
    - Config sections: workload / system / run (PLAN 4.10).
    - Precedence: defaults < `baseline:` (configs/baseline_<name>.yaml) < the file <
      --set (values parsed as YAML) < sweep point.
    - Every run writes its run directory. config.json records the merged input, and
      passing that config.json back to the runner reproduces the run exactly
      (tested).
    - `run.dump_trace` writes events.jsonl.
  - `simfhe/obs/sweep.py`: sweep modes "grid", "one_at_a_time" and "ladder"
    (cumulative on/off, for the switch-feature ladder). Each point gets its own run
    directory, and sweep.csv holds the varied knobs plus headline metrics.
  - `simfhe/workloads/keyswitch_mg.py`: workloads keyswitch (bcast or agg), rescale,
    modraise and mixed. The scheduler tests now use `mixed`.
  - configs/:
    - baseline_cerium_as_implemented: nccl_like for all three collectives, serialized
      collectives, staging copies;
    - baseline_ring_only: the same, with ring only;
    - baseline_idealized_switch: alpha_beta, F1 + F2 + F4, not serialized, no staging;
    - examples: keyswitch_p8.yaml and sweep_keyswitch.yaml.
  - From the A4 review:
    - `kernel_launch_us` now defaults to 0.5 us (with CUDA graphs), derived from Cerium
      in the gpu_model docstring (7% graph gain over 472 kernels, i.e. 2.1 us removed
      per kernel).
    - New knob `launch_per`: "event" (default) charges one launch per ComputeEvent,
      i.e. per fused kernel group; "kernel" charges every sub-kernel.
  - `tests/test_paper_numbers.py` pins the numbers the report quotes: Table 3 (ring
    latency / data / total, NVLS total, NCCL's pick) and compute replication (bcast
    per-GPU speedup 1.66 / 2.53 / 3.32x, total ops 1.19 / 1.57 / 2.33x; agg g = 8 at
    4.53x and 1.73x at P = 8).
- Files:
  - simfhe/run.py, simfhe/obs/sweep.py, simfhe/workloads/keyswitch_mg.py
  - simfhe/multigpu/gpu_model.py
  - configs/*.yaml
  - tests/test_run.py, tests/test_paper_numbers.py, tests/test_obs_invariants.py
  - pyproject.toml (adds pyyaml)
- Tests: pytest: 165 passed, 1 skipped.
- Experiments: none (example runs go to data/).
- Report-ready: no
- Commit: A4 was f4278ad; this entry's hash goes in the next entry.
- Open issues / next:
  - The op-trace and collective-trace inputs (JSON Lines) are Milestone E.
  - Next step: A6, the bootstrap builder replaying Cerium's stage lists, with EvalMod
    as 2 streams of P/2 GPUs.

## 2026-11-24 19:15  A4  Scheduler and observability core  [done]
- Implemented:
  - `multigpu/gpu_model.py`: roofline time per ComputeEvent (PLAN 4.4), computed as
    kernels * launch_us + max(HBM / (bw * eff), ops / (rate * eff)).
    - Presets: b200, h100 and a100. HBM bandwidths are nominal; the op rates are our
      guesses, to be calibrated in E3 through `ops_eff` and `hbm_bw_eff`.
  - `netsim/scheduler.py`: list scheduler with in-order compute and comm streams per
    GPU and as-early-as-possible starts.
    - A collective starts once its whole group is free.
    - Knob `serialize_collectives` (default on, Cerium's prev_nccl false deps).
    - Knob `staging_copies` (default off).
    - Each event records its binding predecessor, for the critical path.
  - `obs/log.py`: the interval log (gpuN.compute, gpuN.comm, link:...), with an
    interval-algebra helper.
  - `obs/metrics.py`:
    - per-GPU breakdown (compute + exposed comm + wait + imbalance = makespan, plus
      hidden comm);
    - critical-path composition (compute, comm latency, comm bandwidth, staging);
    - per-kernel, per-collective (start, end, exposed time, algorithm, notes),
      per-link (bytes by collective type, busy time, utilization) and per-scope rows;
    - traffic matrix, switch stats (in, out, replicated, absorbed), summary.
  - `obs/export.py`: run directory with config.json (resolved knobs + git hash),
    summary.json, intervals.csv, kernels.csv, collectives.csv, links.csv, scopes.csv,
    traffic_matrix.csv and timeline.json (Chrome trace for ui.perfetto.dev).
  - From the A3 review:
    - algorithm `nccl_like` per collective type: the lower predicted time of ring and
      NVLS. It drops NVLS when the fabric lacks it, when the reduction would overflow,
      or under CC. Notes list every candidate's time.
    - Knob `nvls_ctas`: NVLS's CTA-limited case (bandwidth * ctas / channels, +5 us
      for ReduceScatter); not triggered by default.
    - NetConfig rejects unknown algorithm names.
- Files:
  - simfhe/multigpu/gpu_model.py
  - simfhe/netsim/{scheduler,analytic,topology}.py
  - simfhe/obs/{__init__,log,metrics,export}.py
  - tests/test_obs_invariants.py, tests/test_analytic.py
  - docs/PLAN.md (4.9 layout)
- Tests: pytest: 149 passed, 1 skipped. The PLAN 7.6 invariants run on a mixed trace
  (ModRaise, hoisted bcast, agg g=4, double rescale, two half-group streams) under
  four network configs:
  - the breakdown sums to the makespan;
  - dependencies and streams are respected;
  - the critical path spans the makespan;
  - bytes are conserved (switch in + replicated - absorbed = out; links = wire bytes);
  - link busy time stays within wall time.
  The scheduling knobs are covered too.
- Experiments: none (sample run only). With nccl_like at P = 8, the mixed trace puts
  5 of its 10 collectives on NVLS and runs in 1347 vs 1403 us (ring).
- Report-ready: no
- Commit: A3 was 236d242; this entry's hash goes in the next entry.
- Open issues / next:
  - `comm_sm_fraction` is reserved but not applied yet.
  - Link contention between concurrent collectives needs L1.5 (B2).
  - Next step: A5 (config files, runner, sweeps). The named baseline "Cerium as
    implemented" will use nccl_like (NVLS available); ring-only is a separate
    baseline.

## 2026-11-24 19:01  A3  Analytic network model L1  [done]
- Implemented:
  - `netsim/topology.py`: a switch `Fabric` with presets b200x8 and h100x8. Per-link
    bandwidths follow NCCL (18 x 40.1 and 18 x 20.6 GB/s), plus the NVLS efficiency,
    the Blackwell plateau flag, and hop and switch latency knobs.
  - `netsim/security.py`: `SecurityConfig` with knobs cc_mode, cc_bw_factor
    (156 / 185), crypto_latency_us, nvls_in_cc and fhe_flows_exempt. Also
    `payload_bytes`: what the switch sees (ciphertext, zero padding, plaintext).
  - `netsim/analytic.py`: `NetConfig` and `SwitchFeatures` (F1 to F4), plus
    `select_algorithm`:
    - F2 falls back when P * q >= 2^32;
    - switch features fall back under CC unless a what-if knob keeps them.
  - `time_collective` returns a `CollectiveTiming`:
    - latency and bandwidth parts, bound, algBW and busBW;
    - bytes per uplink and downlink;
    - a collectives.csv row.
  - Latency models:
    - "nccl" reproduces NCCL 2.32's ring formula (base + steps * hw latency,
      Blackwell plateau, protocol factors, LL clamp) and its NVLS formula;
    - "alpha_beta" is our idealized fabric (sync + steps * (2 hops + switch)).
  - Review notes from A2:
    - `Profiler.record(fn)`, a public helper in simfhe/profiler.py (additive; the
      full-tree hash is unchanged), now used by `lowering.measure`;
    - the hoisted-automorph comment, the Pmu upper-bound note, and the automorphism
      assumption are documented in lowering.py.
  - CSV writers use LF line endings.
- Files:
  - simfhe/netsim/{topology,security,analytic,__init__}.py
  - simfhe/profiler.py, simfhe/multigpu/{lowering,events}.py
  - experiments/table2_sizes.py
  - tests/test_analytic.py
- Tests: pytest: 115 passed, 1 skipped. Each NCCL check restates the formula with its
  source file. Ring AllGather at P = 8 on B200 takes 62.873 us; NVLS ReduceScatter
  takes 92.009 us.
- Experiments: none yet (E5 and E6 come in A7).
- Key observations (NCCL model, 8 x B200, L = 51):
  - At NCCL's constants, every FHE collective of one key switch or rescale is
    latency-bound or close to it:
    - bcast AG: 45.1 us of latency vs 17.8 us of bandwidth;
    - agg RS: 45.1 vs 35.6 us;
    - rescale AG: 45.1 vs 5.1 us.
  - Switch features shorten the step count, not the busiest link. Each GPU's
    downlink (AllGather) or uplink (ReduceScatter) still carries (P - 1) m limbs. So
    F1 and F2 pay off through latency, plus F4 for padding.
  - Under NCCL's NVLS model (25 us, efficiency 0.74), the agg RS gets slower than ring
    (92 vs 81 us). In the alpha_beta model, F1 + F2 + F4 cuts agg RS from 53.7 to
    37.0 us and rescale from 23.2 to 5.0 us.
- Report-ready: no (feeds E5 and E6 in A7)
- Commit: A2 was 592a1ec (results 179f717); this entry's hash goes in the next entry.
- Open issues / next:
  - The F2 ALU rate and the reduction buffer are not modeled yet (L2, Milestone D).
  - Topologies other than one switch come in B1.
  - Next step: A4 (scheduler and observability core).

## 2026-11-24 18:47  A2  Lowering: key switching, rescale, ModRaise  [done]
- Implemented:
  - `simfhe/multigpu/lowering.py`: a `Trace` builder with ids, hierarchical scopes, and
    cached SimFHE op counts.
  - Lowering functions, each emitting per-GPU ComputeEvents and the group CommEvents:
    - `bcast_ks`: rotation or relinearization, optionally hoisted over n baby steps;
    - `agg_ks` over g giant steps;
    - `rescale` and double rescale;
    - `modraise`.
  - Kernel sequences follow Cerium's compiler: `keyswitch_ciphertext_impl`, and
    `bsgs_giantstep_accumulate_keyswitch_iterations` on its "#if 1" path (ModDown, then
    ReduceScatter).
  - Limb sets follow terms.h: Par, Usp, Ext, PaE, ExC.
  - Cost model:
    - Op counts come from SimFHE primitives at the limb counts each GPU works on.
    - HBM bytes come from a kernel IO model (each kernel reads its inputs and writes
      its outputs once, plus key reads).
    - Each ComputeEvent records the number of kernel launches it represents.
  - `experiments/table2_sizes.py` computes Table 2 (PLAN 2.4) through the lowering
    path and writes results/table2_sizes/.
- Files:
  - simfhe/multigpu/lowering.py, simfhe/multigpu/__init__.py
  - experiments/table2_sizes.py
  - tests/test_lowering.py, tests/test_table2_experiment.py
- Tests: pytest: 102 passed, 1 skipped (the CERIUM_SRC table check).
- Experiments: `python -m experiments.table2_sizes` writes results/table2_sizes/
  (table2.csv, summary.json, config.json, command.txt). At P = 8:
  - bcast KS: ring 12.25 MiB per GPU, 8.9% zeros; multicast 1.75 MiB.
  - agg KS: ring 24.5 MiB each way in 7 steps; switch reduce receives 3.5 MiB in
    1 step.
  - rescale: ring 3.5 MiB, 87.5% zeros; with F1 + F4 only the owner sends, 0.5 MiB.
- Key numbers, compute side (op counts only, not yet time):
  - At P = 1, broadcast KS ops match SimFHE's `evaluator.key_switch` to within 0.5%
    (L = 51, dnum = 4, K = 13).
  - Per-GPU KS ops fall only 3.3x from P = 1 to P = 8, because the K special limbs are
    computed on every GPU. Aggregation KS runs its ModDown over all 51 limbs on every
    GPU.
- Report-ready: yes: Table 2 -> results/table2_sizes/
- Commit: this entry's code commit, then a results commit (hashes in the next entry)
- Open issues / next:
  - The AllReduce merge (Fig. 8 rewrite, `allreduce_merge` knob) needs operation
    sequences, so it comes with the bootstrap builder (A6).
  - Baby-step plaintext multiply-accumulate is part of BSGS (A6).
  - Next step: A3 (analytic network model L1).

## 2026-11-24 18:20  A1  Foundations: Cerium preset, limb layout, sizes, events  [done]
- Implemented:
  - `PolyContext.word_bytes`, optional. The default `None` keeps N * limbs * logq / 8;
    Cerium contexts use 4-byte words.
  - `CeriumParams`: Cerium's ring and modulus values, plus the multi-GPU knobs, each
    documented as Cerium behavior or our assumption:
    - `limb_placement`;
    - `max_limbs_per_collective` = 63;
    - `cap_policy` = split (our assumption);
    - `collective_fusion` = on.
  - Cerium's full key-switch digit tables (levels 1-63, P and group sizes 1-16),
    generated from keyswitch_digits.cc, with `ks_digits`, `special_limbs` (K) and
    `digit_split`.
  - `LimbLayout`: limb i on GPU i % P, or blocked as a what-if.
  - `CommEvent`: per-rank slot layouts with padding, built with Cerium's chunk rules
    (max per rank; the full basis for AllReduce; fusion sums the polynomials). Also
    `ComputeEvent`, a `Packet` stub, and JSONL/CSV writers.
  - `apply_cap`, and `cerium_limit_warnings`, which reports where Cerium's asserts or
    staging buffer would fail.
  - `netsim.collectives.volume`: per-rank bytes and step counts (formulas only) for
    ring, direct, switch_multicast and switch_reduce, with optional padding
    elimination (F4).
- Files:
  - simfhe/params.py
  - simfhe/multigpu/{__init__,cerium_params,_cerium_digit_tables,limbs,events}.py
  - simfhe/netsim/{__init__,collectives}.py
  - scripts/gen_cerium_digits.py
  - tests/test_multigpu_sizes.py, tests/test_cerium_digits.py
  - docs/PLAN.md (Sections 2.4 and 2.6, knob table 7.5)
  - pyproject.toml (ruff excludes the generated table)
- Tests: `CERIUM_SRC=<Cerium checkout> pytest`: 80 passed. Without CERIUM_SRC, 1 test
  is skipped (the check that regenerating the tables reproduces the committed file).
  The full-tree regression hash is unchanged on Python 3.10.12.
- Experiments: none
- Report-ready: yes: report Table 2 (PLAN 2.4 worked sizes). Each value is asserted in
  tests/test_multigpu_sizes.py.
- Commit: 0737df7; review follow-ups in the next commit (A1 review notes 1-3)
- Open issues / next:
  - Special-prime ids are not assigned yet; they come in A2.
  - The run-summary warning for collectives over the cap will use
    `cerium_limit_warnings` once the summary exists (A4).
  - P outside Cerium's tables (32, 64) raises in `ks_digits`; a fallback rule is
    needed for B1.
  - Next step: A2 (lowering).

## 2026-11-24  setup  Handoff to fhe-sim-dev  [done]
- Implemented: development moves to the `fhe-sim-dev` session on the server. The plan's
  milestones were regrouped into A to F (`docs/PLAN.md` Section 9), and the workload
  input and config design was added (Section 4.10).
- Files: docs/PLAN.md, docs/WORKFLOW.md, docs/STATUS.md
- Tests: pytest: 36 passed
- Report-ready: no
- Open issues / next: A1 (foundations).

## 2026-11-24  pre-A  Cleanup and plan  [done]
- Implemented:
  - Restructured into the `simfhe/` package (with `workloads/`), `experiments/`,
    `scripts/`, `prototypes/`, `tests/` and `docs/`.
  - Removed dead code. The profiler now wraps each function once, counters sum every
    field, logging calls are fixed, and the ladders are defined once.
  - Every output matched the pre-refactor baseline exactly: the full call trees of all
    targets under 15 presets, the default experiment, the fft-sweep CSV and all scripts.
- Files: see commits 33c4270 to cdc7cb8
- Tests: pytest: 36 passed
- Report-ready: no
- Open issues / next: start Milestone A.
