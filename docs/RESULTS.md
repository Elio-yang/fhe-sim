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
| `c0_accuracy` | `python -m experiments.c0_accuracy` | Bootstrap-time model vs Cerium Table 1 (B200, P = 1/2/4/8). Two parameters (kernel_fixed_us = 4.274 us, one scale = 1.5608) fitted on P = 1 and 8; P = 2 and 4 held out at -3.4% and -1.6%. Alternatives M1k, M2, M3, M4 compared (M4 fits equally well, so uniqueness is not claimed). `fig_accuracy.pdf` | report-ready |
| `e3_bootstrap_scaling` | `python -m experiments.e3_bootstrap_scaling` | Bootstrap 14.5 / 9.56 / 8.07 / 7.50 ms (Cerium 14.5 / 9.9 / 8.2 / 7.5); Cerium's optimization ladder (1 stream 9.91 ms, 2 EvalMod streams 7.51, AR merge 7.50); per-GPU breakdown; sensitivity rows. `fig_scaling.pdf`, `fig_breakdown.pdf` | report-ready |
| `c_validation` | `python -m experiments.c_validation` | Unfitted transformer validation. BERT 29.1 / 18.2 / 11.8 / 8.77 s vs 28.3 / 19.6 / 10.8 / 8.8 s (+2.7 / -7.1 / +9.6 / -0.3%). Llama-3-8B 207.9 / 109.5 / 59.7 / 36.7 s vs 241 / 147 / 71 / 43 s (-13.7 / -25.5 / -16.0 / -14.6%). Bootstraps 997 and 5,888 exact. Host weights 31.7 GB per block, 100% hidden (Cerium: 99% at P = 4). GPU-to-GPU communication 57.7% hidden at P = 4 (Cerium: 58%). Sensitivity rows for every assumption. `fig_validation.pdf` | report-ready |

## Bootstrap-level network study (Milestone A)

| Dir | Command | What it shows | Status |
|---|---|---|---|
| `table2_sizes` | `python -m experiments.table2_sizes` | The message-size table of PLAN Section 2.4 computed by the simulator (pinned by tests). `table2.csv` | report-ready |
| `e1_keyswitch` | `python -m experiments.e1_keyswitch` | One key switch, broadcast vs aggregation, P = 1-8: per-GPU work speedup vs total-work growth vs time speedup (broadcast at P = 8: 3.32x per-GPU work, 2.33x total work, 1.53x time). `fig_ks_speedup.pdf`, `fig_ks_total_work.pdf` | report-ready |
| `e2_bootstrap_traffic` | `python -m experiments.e2_bootstrap_traffic` | Bootstrap at P = 8: 69 collectives (60 AG, 8 RS, 1 AR), 507.5 MiB payload (12.9% padding), all below the ring/NVLS crossover; 62 latency-bound. `fig_phase_bytes.pdf`, `fig_size_cdf.pdf` | report-ready |
| `t1_ops` | `python -m experiments.t1_ops_table` | T1 table of single CKKS operations at P = 1 and 8 (time, speedup, collectives, MiB per GPU, exposed comm). PtMult: fixed per-kernel cost is 79% of its 8-GPU time. `ops_table.tex` | report-ready |
| `e5_switch_ladder` | `python -m experiments.e5_switch_ladder` | Switch features F1-F4 on the bootstrap at P = 8, relative to ring only, NCCL as shipped (force / available) and idealized. `fig_switch_ladder.pdf`, `fig_switch_bytes.pdf` | report-ready |
| `e6_cc` | `python -m experiments.e6_cc` | Confidential computing: bootstrap 1.036x with CC on, 1.015x with NVLS kept, 1.000x with FHE flows exempt. `cc_table.tex` | report-ready |

## Application suite (Milestone C)

| Dir | Command | What it shows | Status |
|---|---|---|---|
| `suite_eval` | `python -m experiments.suite_eval` | E8 over 13 workloads (T2 kernels: LinTrans, EvalMod, Bootstrap, Matmul, Softmax, RMSNorm, SiLU, GELU, LayerNorm; T3 apps: Llama-3-8B, BERT-base, ResNet-20, HELR): speedup, payload mix, time breakdown, switch ladder and CC at P = 8. `fig_suite_summary.pdf` (two-column figure*, in the paper); single-column `fig_suite_{traffic,scaling,switch,cc,breakdown}.pdf` for slides / appendix | report-ready |
| `c2_mappings` | `python -m experiments.c2_mappings` | E8d: GPU mappings on Llama-3-8B, BERT-base and ResNet-20 at P = 1/2/4/8. Speedup at P = 8, Cerium / limb only / task only: Llama 5.66 / 1.07 / 5.65x; BERT 3.31 / 1.14 / 2.93x; ResNet-20 1.52 / 1.24 / 0.99x. GiB sent (real) for Llama: 1795 (282) / 17500 (14083) / 162 (162); Cerium's real bytes are 7x payload on its ring AllGathers from 1-GPU sources. `fig_mappings.pdf` (padding hatched) | report-ready |

## In-switch compute (Milestone G)

| Dir | Command | What it shows | Status |
|---|---|---|---|
| `e9_switch_bconv` | `python -m experiments.e9_switch_bconv` | F5, BConv in the switch. MAC-rate sweeps (0.1-100x B200-equivalents, nccl and alpha-beta, streaming / store-forward / half step latency) with break-even rates and the infinite-rate floor. One KS at P = 8: break-even 1.45x (nccl) / 1.34x (alpha-beta), floor 0.757 / 0.603. Hoisted groups and the bootstrap lose under nccl (every rotation's ModDown is a switch round trip); bootstrap under alpha-beta: break-even 1.68x, floor 0.919. Total work = 1.00x the 1-GPU work at every P. `fig_e9_{ks,bootstrap,breakdown,suite,total_work}.pdf`, `break_even.csv`, `bytes_table.tex` | report-ready |

| `e10_switch_whatifs` | `python -m experiments.e10_switch_whatifs` | G2 what-ifs on the bootstrap at P = 8 (alpha-beta / nccl): F6 rescale assist 0.989 / 1.002; F7 in-switch accumulators 0.964 / 0.963 (the one switch what-if that helps under NCCL latencies); its GPU-only attribution baseline, RS(L+K) + AG(K) with own-limb ModDown, 0.998 / 1.023, so the gain is the switch fusing the sum and the special-limb broadcast into one op, not the restructuring; F5 + F6 + F7 at 10x 0.908 / 1.279; F8 bound (BConv kernels free) 0.632 / 0.689, + key multiply 0.494 / 0.572. Suite table at 10x. `fig_e10_bootstrap.pdf` | report-ready |

| `e7_switch_sizing` | `python -m experiments.e7_switch_sizing` | D3 with the L2 packet model (one collective, one switch; credits return over the link, a 1.3 us loop), on the bootstrap's own sizes at P = 8. The reduction buffer grows about 0.75 MiB per us of spread arrival skew (0.68 for one late rank; about link rate x skew): 3.7 MiB at 5 us, and the 24 MiB in-switch ReduceScatter slows by the skew. Output queues below the 0.94 MB bandwidth-delay product throttle every algorithm alike (3.4x at 256 KiB, 1.18x at 768 KiB); 1 MiB is flat. MTU 4-16 KiB within 0.5-1.5% of alpha-beta; 64 KiB packets slow multicast by 9-11%. Multicast group table: 3 groups (bootstrap, EvalMod, HELR, ResNet-20), 1 (LinTrans, Llama), 5 (BERT). `fig_e7_reduction.pdf`, `fig_e7_ports.pdf` | report-ready |

## Topology (Milestone B)

| Dir | Command | What it shows | Status |
|---|---|---|---|
| `e4_topology` | `python -m experiments.e4_topology` | E4 (nccl model unless noted). Bootstrap at P = 8 on switch / mesh / ring / PCIe at equal per-GPU bandwidth: ring only 1.00 everywhere (PCIe 1.01); best 0.90 / 0.99 / 0.97 / 0.93; PCIe at its real 48 GB/s 1.86x. P = 16, one 16-GPU NVLink domain vs two B200 servers: flat rings 1.63x slower across the NIC; best recovers 0.86x (b200x16 bootstrap: HD for the 50 collectives inside one server, hierarchical for the 19 that span both; QKV projection: hierarchical on all 216). Crossover (fastest AllGather): HD at every size on switch8 at P = 4-8; HD below 8 MiB (ring8) and 4 MiB (mesh8) at P = 8, ring above; hierarchical from 2 MiB on b200x16 at P = 16. E4d: F1-F4 0.994x vs 2x link bandwidth 0.956x. E4e: 1.99x at P = 16 on one switch. `fig_e4_fabrics.pdf`, `fig_e4_crossover.pdf` | report-ready |

## Caveats that every use must carry

- Cross-partition padding (Llama: 71% of its collective payload, 84% of wire bytes at
  P = 8) is our reading of Cerium's Drm (a 1-GPU source partition pads the other
  ranks), not a measurement. It is hatched "padding (inferred)" in the figures. E4
  (running Cerium's compiler to read the real transfer sizes) is held, pending the
  user's OK.
- NCCL call counts for the transformer apps depend on the model's pipeline_chunks
  discretization; quote bytes, or Cerium's logical receives (28 per Llama block).
- Llama-3-8B is simulated as one block x 32; two blocks take 2x one block to within
  1e-3 (tests/test_transformer.py).
- Everything except the C0 calibration (bootstrap at P = 1 and 8) is a prediction.
- E4: halving-doubling and direct are not NCCL algorithms (direct is left out of
  "best" under the nccl model); halving-doubling is topology-unaware recursive
  doubling. L1.5 queues only GPU ports (links through other GPUs on a ring are not
  separate queues); with Cerium's serialized collectives it equals L1.

## Reproducibility record

- 2026-11-25 01:40, at HEAD 7359868 (after Milestone C, C2 and G1 part 1):
  table2_sizes, e1_keyswitch, e2_bootstrap_traffic, e3_bootstrap_scaling,
  e5_switch_ladder, e6_cc, c0_accuracy, t1_ops and c_validation were re-run into a
  scratch directory. All 17 CSVs matched the committed ones exactly (maximum
  relative difference 0).
- suite_eval and c2_mappings were generated at be65c28 (results 7359868). The
  suite_eval CSVs are identical to their first generation at 92f7b82.
- `config.json` in each directory names the generating commit.
