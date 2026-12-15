# Reproducing the ACM report

For the course artifact use the [replay guide](../../ARTIFACT.md) and the isolated reproduction runner. The individual commands below write into the reference results tree by default. Use them for development, with the environment installed from requirements.txt.

```sh
python -m experiments.critical_path
python -m experiments.protocol_probes
python -m experiments.server_capacity
python -m experiments.switch_budget
python -m experiments.gemm_placement
python -m experiments.gemm_overlap
python -m experiments.matrix_grid
python -m experiments.gemm_system
python -m experiments.scaling_policies
python -m experiments.matrix_capacity
python -m experiments.switch_service
python -m experiments.offload_controls
python -m experiments.finite_slots --workers 3
python -m experiments.app_phases
python -m experiments.app_phases --check-chunks
python -m experiments.simulator_cost
make plots
make course
python -m pytest -q
```

Application, switch and simulator-cost experiments read the bootstrap fit in the default comparisons.csv. The [matched products and scale-out study](../gemm_system/README.md) covers native output restoration, capacity and switch resource limits. The [placement study](../gemm_placement/README.md) documents the isolated traffic and pipelining experiments. Run the commands in order. Root `make plots` writes the input snapshots, numerical plots and Table 3 under `build/plots/`. Run `make course` to build the report from its bundled figures. The [course deck](../../acm-template/slides/paper-figures.pptx) is the editable source for 17 figures. Figure 2 uses TikZ. The embedded chart workbooks are independent snapshots. Prebuilt vector figures make the LaTeX source independently buildable. For the optional Cerium table test, set CERIUM_SRC to a checkout of CMU-CAOS/Cerium at 6b48704. The test only reads cerium/compiler/backend/keyswitch_digits.cc.

- signatures.csv compares the archived eight-rank compiler extract with generated calls. The extract is in results/e4_cerium_groundtruth. Regenerate its aggregate checks with python -m experiments.e4_cerium_groundtruth using a separate output directory if desired.
- comparisons.csv reports time, injection, selected protocols, startup, transfer, and staging. Each row covers a full application, including repeat where applicable. Counts reflect multiplicity. Savings and bounds are signed percentages relative to each graph's own fit. The two settings permit the Simple ring with NVLS, then also LL and LL128 rings. Time includes staging and serialized collectives. Parameter fits use one and eight GPUs. The analytic presets in earlier experiments use a rounded intercept.
- probes.csv groups calls by primitive, rank count and logical buffer size. The sum of each penalty column equals the corresponding full bootstrap slowdown in microseconds. channels.csv varies the number of ring channels only, refitting the compute parameters at each point.
- capacity.csv uses independent groups and no cross-group contention. Work speed scales useful GPU work only. The network share excludes staging.
- results/switch_budget/budgets.csv contains the 466 switch scenarios. The limit column describes a balanced eight-way ReduceScatter. The scheduler prices the actual busiest sender and destination for each call. The multicast-only and force policies are counterfactuals. Design parameters in unused paths do not imply installed hardware.
- results/switch_budget/packets.csv reports independent event timing and state demand. The skew rows intentionally compare a delayed packet schedule against a zero-skew formula. They are excluded from the 16 zero-skew consistency checks.
- results/switch_budget/matrix.csv isolates output communication in the two-prime matrix case. Both timings use canonical 28-bit inputs. The fits_30bit flag is an independent word-width check. The peer exchange uses one full-duplex startup and runs across four disjoint pairs.
- results/switch_budget/area.txt is the synthesis summary. The Yosys script and library fingerprints are in scripts/switch_area. Run scripts/switch_area/reproduce.sh with the path to the [OpenROAD Nangate45 library directory](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/master/flow/platforms/nangate45/lib). Use Yosys 0.71, or set YOSYS to the executable installed by yowasp-yosys 0.71.0.0.post1285. Logic uses an explicit minimum-drive mapping without ABC timing optimization. The two macro areas are capacity proxies.

The simulated times are deterministic. Local wall-clock measurements vary by machine and run. Existing case-study numbers also use results/c0_accuracy, c_validation, e1_keyswitch, e2_bootstrap_traffic, e3_bootstrap_scaling, e9_switch_bconv, and e10_switch_whatifs. Their original invocation and configuration files accompany each directory.


## Protocol constants

For reproducibility, the per-call timing constants omitted from the compact reference table are listed below. The rate B is the per-direction bus bandwidth of 721.8 GB/s and C is 16 channels for the default replay. The startup terms precede the size-dependent Blackwell correction. The model evaluates u steps for the ring collective.

| Protocol | Startup (µs) | Rate (GB/s) |
|---|---:|---:|
| Simple | 8.4 + 3.4u | B |
| LL | 6.6 + 0.6u | min(B/2, 282.4) |
| LL128 | 14 + 1.9u | min(0.92B, 40C) |

See [the analytic timing model](../../simfhe/netsim/analytic.py) for protocol selection and the NVLS rate transformation. The matrix model uses a 4.631 µs intercept per batch, 16 raw FP64 TFLOP/s, four trillion modular operations/s and 4.14 TB/s for HBM. Each server has up to eight GPUs. For the scale-out studies one NIC per GPU connects matching local ranks across servers.
