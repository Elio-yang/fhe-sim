# Results index (A9 hand-off)

Every report figure and table comes from one experiment script and lives in
`results/<exp>/`, with `config.json` (git hash of the generating commit, calibration),
`summary.json`, `command.txt` and the CSVs it plots. Regenerate any of them with the
command shown (add `--plot-only` to redraw from the CSVs). All figures are vector PDF,
single column (3.33 in) unless noted.

Status: "report-ready" means reviewed by the report owner (fhe-sim) and quoted in the
paper; "ready" means generated at a clean commit and sent as READY FOR REPORT.

Reproducibility check (2026-11-25, see the bottom of this file): every experiment
re-run at the current HEAD reproduces its committed CSVs.

## Calibration and validation

| Dir | Command | What it shows | Status |
|---|---|---|---|
| `c0_accuracy` | `python -m experiments.c0_accuracy` | Bootstrap-time model vs Cerium Table 1 (B200, P = 1/2/4/8). Two parameters (kernel_fixed_us = 4.631 us, one scale = 1.5982) fitted on P = 1 and 8 with the as-compiled bootstrap (E4); P = 2 and 4 held out at -1.5% and -0.02%. Alternatives M1k, M2, M3, M4 compared (M1k fits as well, M4 to 3.7%), so uniqueness is not claimed. `fig_accuracy.pdf` | report-ready |
| `e3_bootstrap_scaling` | `python -m experiments.e3_bootstrap_scaling` | Bootstrap 14.5 / 9.75 / 8.20 / 7.50 ms (Cerium 14.5 / 9.9 / 8.2 / 7.5); Cerium's optimization ladder (1 stream 9.07 ms, 2 EvalMod streams 7.61, AR merge at the EvalMod exit only 7.59, AR merge as compiled 7.50); per-GPU breakdown; sensitivity rows. `analysis.csv` / `analysis_cp.csv`: the closed-form model inputs (P = 8, nccl: W 2.88 ms, c_fix n 2.44 ms with n = 526, X 2.18 ms, cap T(1) / (c_fix n) 5.95; critical path 41 collectives, 1.05 ms of latency, switch latency bound 30 us; alpha-beta: 0.19 ms, bound 0). `fig_scaling.pdf`, `fig_breakdown.pdf` | report-ready |
| `c_validation` | `python -m experiments.c_validation` | Unfitted transformer validation. BERT 29.4 / 18.4 / 11.9 / 8.86 s vs 28.3 / 19.6 / 10.8 / 8.8 s (+4.0 / -6.1 / +10.7 / +0.7%). Llama-3-8B 209.5 / 110.4 / 60.1 / 37.3 s vs 241 / 147 / 71 / 43 s (-13.1 / -24.9 / -15.3 / -13.2%). Bootstraps 997 and 5,888 exact. Host weights 31.7 GB per block, 100% hidden (Cerium: 99% at P = 4). GPU-to-GPU communication 57.8% hidden at P = 4 (Cerium: 58%). Sensitivity rows for every assumption. `fig_validation.pdf` | report-ready |

## Bootstrap-level network study (Milestone A)

| Dir | Command | What it shows | Status |
|---|---|---|---|
| `table2_sizes` | `python -m experiments.table2_sizes` | The message-size table of PLAN Section 2.4 computed by the simulator (pinned by tests). `table2.csv` | report-ready |
| `e1_keyswitch` | `python -m experiments.e1_keyswitch` | One key switch, broadcast vs aggregation, P = 1-8: per-GPU work speedup vs total-work growth vs time speedup (broadcast at P = 8: 3.32x per-GPU work, 2.33x total work, 1.50x time). Replication law columns (r = 0.1897 from P = 2; P = 8 predicted 3.323 vs 3.325; 1/r = 5.3x), drawn dotted for the broadcast KS. `fig_ks_speedup.pdf`, `fig_ks_total_work.pdf` | report-ready |
| `e2_bootstrap_traffic` | `python -m experiments.e2_bootstrap_traffic` | Bootstrap at P = 8, as compiled: 60 collectives (46 AG, 8 RS, 6 AR), 459.0 MiB payload (13.3% padding), all below the ring/NVLS crossover; 51 latency-bound. Identical to Cerium's compiled bootstrap (e4_cerium_groundtruth). `fig_phase_bytes.pdf`, `fig_size_cdf.pdf` | report-ready |
| `t1_ops` | `python -m experiments.t1_ops_table` | T1 table of single CKKS operations at P = 1 and 8 (time, speedup, collectives, MiB per GPU, exposed comm). PtMult: fixed per-kernel cost is 81% of its 8-GPU time. ModRaise is now 2 AllGathers (its key switch's extension gather; 101.6 us at P = 8). `ops_table.tex` | report-ready |
| `e5_switch_ladder` | `python -m experiments.e5_switch_ladder` | Switch features F1-F4 on the bootstrap at P = 8, relative to ring only (8.02 ms, nccl), NCCL as shipped (7.50) and idealized. With the six compiled AllReduces, F2 (in-switch reduction) is now the largest step: -0.42 ms (nccl, available). `fig_switch_ladder.pdf`, `fig_switch_bytes.pdf` | report-ready |
| `e6_cc` | `python -m experiments.e6_cc` | Confidential computing: bootstrap 1.081x with CC on (the six AllReduces lose NVLS), 1.014x with NVLS kept, 1.000x with FHE flows exempt. `cc_table.tex` | report-ready |

## Application suite (Milestone C)

| Dir | Command | What it shows | Status |
|---|---|---|---|
| `suite_eval` | `python -m experiments.suite_eval` | E8 over 13 workloads (T2 kernels: LinTrans, EvalMod, Bootstrap, Matmul, Softmax, RMSNorm, SiLU, GELU, LayerNorm; T3 apps: Llama-3-8B, BERT-base, ResNet-20, HELR): speedup, payload mix, time breakdown, switch ladder and CC at P = 8. Llama-3-8B payload 356.7 GiB at P = 8, 67.8% padding (measured: Cerium 67.9%). `fig_suite_summary.pdf` (two-column figure*, in the paper); single-column `fig_suite_{traffic,scaling,switch,cc,breakdown}.pdf` for slides / appendix | report-ready |
| `c2_mappings` | `python -m experiments.c2_mappings` | E8d: GPU mappings on Llama-3-8B, BERT-base and ResNet-20 at P = 1/2/4/8. Speedup at P = 8, Cerium / limb only / task only: Llama 5.61 / 1.06 / 5.56x; BERT 3.32 / 1.13 / 2.94x; ResNet-20 1.51 / 1.22 / 0.99x. GiB sent (real) for Llama: 1815 (300) / 16890 (13400) / 162 (162); Cerium's padding is measured (E4). `fig_mappings.pdf` (padding hatched) | report-ready |
| `suite_extra` | `python -m experiments.suite_eval --extra` | Eight workloads beyond Cerium's benchmarks, same panels as suite_eval (P = 8): GEMV 4096 x 4096 (ext.) 1.85x; GEMM ct x pt (BERT QKV projection, Cerium inventory) 5.89x; GEMM ct x ct (BERT Q K^T) 6.00x, no collectives; encrypted mean / variance (ext.) 0.62x, a serial rotate-and-sum chain of latency-bound AllGathers; Llama-3-8B decode, one token with an encrypted KV cache (what-if) 1.41x, 11.0 s per token at P = 8; GPT-2 small (ext., BERT-base blocks + LM head) 3.34x; SimplePIR 1 GiB (non-FHE) 1.82x for one query (its answer AllGather is latency-bound: F1-F4 0.77x, CC on 1.31x), 5.28x for 64 queries. Kinds are marked in the labels. `fig_suite_summary.pdf` and the single-column panels | ready |
| `suite_all` | `python -m experiments.suite_eval --combined` | The paper's Q4 figure over 21 workloads: suite_eval's and suite_extra's CSVs concatenated (Cerium's kernels, Cerium's apps, extra kernels, extra apps; the tier changes draw the band lines), plotted with the same panels. Switch gains up to 23% (Stats, one-query SimplePIR), 15% HELR, 12% Llama decode (what-if), about 1% transformer prefill. `fig_suite_summary.pdf` (the paper's figure*) and the single-column panels | ready |

## In-switch compute (Milestone G)

| Dir | Command | What it shows | Status |
|---|---|---|---|
| `e9_switch_bconv` | `python -m experiments.e9_switch_bconv` | F5, BConv in the switch. MAC-rate sweeps (0.1-100x B200-equivalents, nccl and alpha-beta, streaming / store-forward / half step latency) with break-even rates (bisection on the rate) and the infinite-rate floor. One KS at P = 8: break-even 1.355x (nccl) / 1.250x (alpha-beta), floor 0.764 / 0.614. Hoisted groups and the bootstrap lose under nccl (every rotation's ModDown is a switch round trip; the bootstrap now also with half step latency, floor 1.049); bootstrap under alpha-beta: break-even 1.83x, floor 0.946. Total work = 1.00x the 1-GPU work at every P. `fig_e9_{ks,bootstrap,breakdown,suite,total_work}.pdf`, `break_even.csv`, `bytes_table.tex` | report-ready |

| `e10_switch_whatifs` | `python -m experiments.e10_switch_whatifs` | G2 what-ifs on the bootstrap at P = 8 (alpha-beta / nccl): F6 rescale assist 0.994 / 1.015; F7 in-switch accumulators 0.966 / 0.975 (the one switch what-if that helps under NCCL latencies); its GPU-only attribution baseline, RS(L+K) + AG(K) with own-limb ModDown, 1.001 / 1.037, so the gain is the switch fusing the sum and the special-limb broadcast into one op, not the restructuring; F5 + F6 + F7 at 10x 0.927 / 1.301; F8 bound (BConv kernels free) 0.639 / 0.688, + key multiply 0.500 / 0.568. Suite table at 10x. `fig_e10_bootstrap.pdf` | report-ready |

| `e7_switch_sizing` | `python -m experiments.e7_switch_sizing` | D3 with the L2 packet model (one collective, one switch; credits return over the link, a 1.3 us loop), on the bootstrap's own sizes at P = 8. The reduction buffer grows about 0.75 MiB per us of spread arrival skew (0.68 for one late rank; about link rate x skew): 3.7 MiB at 5 us, and the 24 MiB in-switch ReduceScatter slows by the skew. Output queues below the 0.94 MB bandwidth-delay product throttle every algorithm alike (3.4x at 256 KiB, 1.18x at 768 KiB); 1 MiB is flat. MTU 4-16 KiB within 0.5-1.5% of alpha-beta; 64 KiB packets slow multicast by 9-11%. Multicast group table: 3 groups (bootstrap, EvalMod, HELR, ResNet-20), 1 (LinTrans), 5 (Llama: its K/V 2-GPU streams; BERT). `fig_e7_reduction.pdf`, `fig_e7_ports.pdf` | report-ready |

## Topology (Milestone B)

| Dir | Command | What it shows | Status |
|---|---|---|---|
| `e4_topology` | `python -m experiments.e4_topology` | E4 (nccl model unless noted). Bootstrap at P = 8 on switch / mesh / ring / PCIe at equal per-GPU bandwidth: ring only 1.00 everywhere (PCIe 1.01); NCCL's pick on the switch 0.94; best 0.88 / 0.96 / 0.95 / 0.92; PCIe at its real 48 GB/s 1.82x. P = 16, one 16-GPU NVLink domain vs two B200 servers: flat rings 1.57x slower across the NIC; best recovers 0.84x (b200x16 bootstrap: HD for the 38 collectives inside one server, hierarchical for the 22 that span both; QKV projection: hierarchical on 216, HD on the 172 K/V-stream calls). Crossover (fastest AllGather): HD at every size on switch8 at P = 4-8; HD below 8 MiB (ring8) and 4 MiB (mesh8) at P = 8, ring above; hierarchical from 2 MiB on b200x16 at P = 16. E4d: F1-F4 0.992x vs 2x link bandwidth 0.962x. E4e: 2.00x at P = 16 on one switch. `fig_e4_fabrics.pdf`, `fig_e4_crossover.pdf` | report-ready |
| `e4_cerium_groundtruth` | `python -m experiments.e4_cerium_groundtruth` (`--extract <out>` re-reads a compiler output tree) | Cerium's compiler (6b48704, compile only, built without its CUDA runtime; nothing ran on a GPU) on bootstrap_32K and one Llama-3-8B block at P = 8, vs the simulator. Bootstrap: identical per collective type and size, 60 calls (46 AG, 8 RS, 6 AR), 459.0 MiB, 13.3% padding; partition 0 has the same 41 calls in the same order with the same chunks (pre-E4 model: 69 calls, 507.5 MiB, 12.9%). Llama block: Cerium 870 calls, 11.21 GiB, 67.9% padding; ours 782 calls, 11.15 GiB, 67.8%; equal bytes and padding per function and collective except 32 one-limb broadcasts after the FFN residual (64 MiB, not modeled); call counts differ by pipeline-chunk and horizontal-fusion granularity. `bootstrap_by_type.csv`, `bootstrap_sequence.csv`, `llama_by_function.csv`, `cerium_collectives.json` | report-ready |

## P4-programmable switch (branch p4-switch only)

| Dir | Command | What it shows | Status |
|---|---|---|---|
| `e11_p4` | `python -m experiments.e11_p4_switch --talk` | A P4 RMT switch (Tofino-like) in place of NVLS, first order (simfhe/netsim/p4.py, A1-A6): (a) six-workload profiles, (b) call latency x aggregation rate heatmap and the CP latency bound, (c) F5 with P4 + extern, (d) 21-workload suite, (e) scale-out on 16 GPUs as 2 / 4 / 8 servers, (f) register memory vs skew, plus an L2 packet check. `fig_e11_{profiles,sweep,f5,suite,scaleout,sizing}.pdf`, slides in `talk/` | ready (branch) |

## Talk material (Dec 3)

| Dir | Command | What it shows | Status |
|---|---|---|---|
| `talk` | `python -m experiments.talk` | 16:9 slide versions (fonts scaled 2.2x, none below 14 pt; redrawn from the committed CSVs) of fig_suite_summary, fig_suite_all, fig_validation, fig_e9_ks, fig_e4_fabrics, fig_e10_bootstrap, fig_switch_ladder, fig_breakdown, fig_ks_speedup; `speaker_table.csv` / `.tex`: one line per claim in the order of the paper's Observations 1-17, every number computed from its source CSV. Headline wording: "up to 23% across 21 workloads, including 12% for a modeled decoding step, but about 1% for transformer prefill" | ready |

## Caveats that every use must carry

- Cross-partition padding is measured (E4): Llama's collective payload is 67.8%
  padding in the model and 67.9% in Cerium's compiled program at P = 8 (83.4% of
  wire bytes in the model). The figures no longer mark it "inferred".
- NCCL call counts for the transformer apps depend on the model's pipeline_chunks
  discretization (782 model calls vs 870 compiled per Llama block at P = 8, equal
  bytes); quote bytes, or Cerium's logical receives (28 per Llama block).
- Llama-3-8B is simulated as one block x 32; two blocks take 2x one block to within
  1e-3 (tests/test_transformer.py).
- Everything except the C0 calibration (bootstrap at P = 1 and 8) is a prediction.
- E4: halving-doubling and direct are not NCCL algorithms (direct is left out of
  "best" under the nccl model); halving-doubling is topology-unaware recursive
  doubling. L1.5 queues only GPU ports (links through other GPUs on a ring are not
  separate queues); with Cerium's serialized collectives it equals L1.

## Reproducibility record

- 2026-11-25, E4 regeneration: every directory above regenerated at f061768
  (results committed separately); e4_cerium_groundtruth extracted from the
  compiler output in /p/confidentialgpu/fhe-sim-work/out.

- 2026-11-25 01:40, at HEAD 7359868 (after Milestone C, C2 and G1 part 1):
  table2_sizes, e1_keyswitch, e2_bootstrap_traffic, e3_bootstrap_scaling,
  e5_switch_ladder, e6_cc, c0_accuracy, t1_ops and c_validation were re-run into a
  scratch directory. All 17 CSVs matched the committed ones exactly (maximum
  relative difference 0).
- suite_eval and c2_mappings were generated at be65c28 (results 7359868). The
  suite_eval CSVs are identical to their first generation at 92f7b82.
- `config.json` in each directory names the generating commit.
