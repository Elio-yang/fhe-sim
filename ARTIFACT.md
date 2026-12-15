# Evaluating SimFHE-Net

This artifact accompanies [When Does In-Network Aggregation Accelerate Multi-GPU Homomorphic Encryption?](acm-template/main.pdf), the CS 6457 final report. It includes the simulator, experiment drivers, inputs, reference CSVs, tests, numerical plots, editable figure sources and report. The [project repository](https://github.com/Elio-yang/fhe-sim) may require collaborator access. The archive runs without a GitHub account.

## 1. Install

Unpack the archive and enter its `simfhe-net` directory, or start at the repository root. Use a Python environment with pip. The standard evaluation needs a CPU only. No compiler for Cerium, GPU, model weights, network hardware, proprietary SDK or remote VM is required. Internet access is needed for installing packages unless cached. The supplied simulations run offline.

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

The recorded evaluation ran on an Apple M2 with macOS 26.5.2, CPython 3.14.6 and two packet workers. See [tested versions](constraints-tested.txt). To match that Python environment, add `-c constraints-tested.txt` to the pip command. Other Python versions may need different package versions. The editable install uses the local simulator and installs its YAML presets and workload inventories.

On macOS, check the downloaded ZIP contents with `shasum -a 256 -c SHA256SUMS` before making edits. On Linux, use `sha256sum -c SHA256SUMS`. The checksum list is generated for the artifact ZIP.

## 2. Quick check

~~~sh
python scripts/reproduce.py
python -m pytest -q
~~~

The first command schedules new events with the supplied calibration, checks the compiler sequence on every rank, reruns matched matrix products and sends 3,584 simulated multicast packets. It took 0.38 seconds on the test machine after installation. A successful run prints PASS and writes `build/smoke/summary.json`, `smoke.csv` and `signatures.csv`. The test suite took about one minute. One optional source-comparison test skips when CERIUM_SRC is unset.

| Quick check | Expected result |
|---|---|
| Eight-GPU bootstrap | 7,500 µs in each fit, 328 rank-local descriptors matched |
| Time penalty after disabling NVLS | Simple 6.92%, Expanded 1.69% |
| Replacement switch, 3 µs startup | 6,746.8 µs for the bootstrap, 10.04% saved |
| One encrypted operand, 128 columns | Paired slots 2.67 ms, coefficients 35.85 ms |
| One encrypted operand, 8,192 columns | Paired slots 168.11 ms, coefficients 70.39 ms |
| Two encrypted operands, square order 8,192 | Local restoration 179.04 ms and 896 MiB per GPU, distributed 150.01 ms and 2,944 MiB |
| 14 MiB multicast | 19.38 µs to last delivery |

## 3. Refit and replay

~~~sh
python scripts/reproduce.py --full --workers 2
python scripts/plot_results.py --results build/full
~~~

The combined simulation run took 310.5 seconds on the M2. Allow extra time on a slower computer. Use `--workers 1` to reduce concurrency. The operating system reported peak resident memory of about 464 MiB for the largest measured process. This is distinct from the GPU allocation estimates in Figure 16. Use `--out DIR` for an alternate result directory and pass the same DIR to the plotter's `--results` argument.

The full command re-estimates both protocol fits, regenerates the compiler comparisons and replays the kernel, application, matrix, switch and packet studies. It compares **31 CSVs and 7,334 rows**. The fixed compiler extract is an input. The script checks column order, row order, counts and categorical fields. Floating-point comparisons use relative tolerance 1e-8 and absolute tolerance 1e-7. It checks local runtime measurements for positive finite values and records the host and Python version. Those five host-dependent fields need not equal the reference machine's.

Inspect [the recorded run](docs/replay-summary.json) or your new `build/full/summary.json`. A failure returns a nonzero exit code and identifies the affected table or job. See `build/full/logs/` for the per-job output. If a run stops early, use a fresh output directory. Keep `results/` unchanged for comparison. The runner sets SIMFHE_RESULTS_DIR in its child processes. The older individual experiment drivers otherwise write to results/ by default.

The plotter builds **14 numerical PDFs** and checks the generated LaTeX body of Table 3 against the manuscript. Its default output is `build/plots/`. Use `python scripts/plot_results.py` to plot the saved results immediately. Matplotlib renders independent versions of the data charts. Their fonts and annotation positions can differ from the PowerPoint publication figures. The other four figures are diagrams.

## 4. Locate the evidence

Paths in the table are relative to the chosen results directory. Each row identifies the script that produces the data or the source for the drawing.

| Report item | Producer | Data or source |
|---|---|---|
| Figures 1, 3, 10 | Editable diagrams | [PowerPoint slides](acm-template/slides/paper-figures.pptx), same slide numbers |
| Figure 2 | Standalone TikZ | [Limb placement](acm-template/figures/paper_doublecrt.tex) |
| Figure 4 | c_validation | c_validation/validation.csv, comparison with [Cerium Table 1](https://arxiv.org/pdf/2512.11269#page=11) |
| Figure 5 | e2_bootstrap_traffic, critical_path | e2_bootstrap_traffic/phase_bytes.csv and critical_path/comparisons.csv |
| Figure 6 | critical_path, refresh_data | First four eight-rank gathers reconstructed from the two fits, also saved under build/plots/inputs/bootstrap_timeline.json |
| Figure 7 | gemm_system | gemm_system/best.csv, family minima from 669 rows in plans.csv |
| Figure 8 | scaling_policies | gemm_system/program_scaling.csv and matrix_scaling.csv |
| Figure 9 | app_phases, scaling_policies | gemm_placement/phases.csv and gemm_system/matrix_scaling.csv |
| Figures 11, 12 | gemm_placement, matrix_grid | gemm_placement/exchange.csv and grid.csv |
| Figure 13 | gemm_system | gemm_system/plans.csv, eight-rank CT×CT rows |
| Figure 14 | scaling_policies | gemm_system/matrix_scaling.csv, compare distributed_ms with total_ms on fixed CT×CT rows |
| Figure 15 | gemm_overlap | gemm_placement/overlap.csv, two buffers and 3,000 µs producer |
| Figure 16 | matrix_capacity | gemm_system/memory.csv and cluster.csv |
| Figure 17 | finite_slots | gemm_system/slots.csv, match the skew before comparing capacities |
| Figure 18 | switch_budget | switch_budget/budgets.csv, Expanded, grid, fallback |
| Table 1 | Configuration | [Bootstrap preset](configs/bootstrap_p8.yaml), experiments/critical_path.py and experiments/gemm_system.py |
| Table 2 | switch_budget, switch_service | switch_budget/budgets.csv, gemm_system/service.csv and simfhe/netsim/budget.py |
| Table 3 | offload_controls, control_table | switch_budget/controls.csv and [generated table](acm-template/tables/controls.tex) |
| Protocol probes | protocol_probes | critical_path/probes.csv and channels.csv |
| Compiler validation | e4_cerium_groundtruth, critical_path | e4_cerium_groundtruth/ and critical_path/signatures.csv |
| Host simulation cost | simulator_cost | gemm_placement/runtime.csv, median after warmup |

## 5. Interpret the comparisons

* **Calibration.** The 14.5 ms and 7.5 ms B200 bootstrap endpoints are used to fit the two models. Two- and four-GPU measurements are excluded from fitting. Measurements come from Cerium. The code here performs simulation. A Llama block matches logical volume within 0.56% while omitting 88 of 870 calls. Sub-percent model differences need hardware validation.
* **Bytes.** The 60 logical bootstrap calls have 459 MiB of buffers and 13.3% unused capacity. The Simple placement injects 1,888 MiB including forwarding. Application phase bytes count every call, while startup is charged along one critical path.
* **Switch controls.** Table 3 holds application graphs fixed. At 25 µs startup, the replacement saves 0.36% for bootstrapping. With a 3 µs target, reducing only NVLS startup saves 5.18% and the replacement saves 10.04%. Llama selects zero switch reductions at 3 µs. The savings include protocol reselection and cannot be summed.
* **Matrix comparison.** Both layouts begin with native inputs and finish with two ciphertext components on the same logical owners before rescaling. No encrypted inference, noise budget or decryption accuracy is measured. Matched products include restoration. Figure 15 instead isolates tile overlap at an assumed production time. Figure 16 varies order for capacity and fixes order at 8,192 for timing.
* **Packet simulation.** The 24 MiB scatter has 688,128 input frames and 98,304 outputs. At 10 µs skew a 2 MiB pool stalls an early sender for 8.13 µs with no change to the final 49.43 µs delivery. Zero-skew comparisons check analytical versus simulated service under common assumptions. The experiments do not test dropped packets or congestion from concurrent jobs.

## 6. Optional checks and report rebuild

* [Cerium revision 6b48704](https://github.com/CMU-CAOS/Cerium/tree/6b48704) is needed only to recheck the generated digit table against its C++ source. Set CERIUM_SRC to that checkout and run `python -m pytest -q tests/test_cerium_digits.py`. The communication extract in [cerium_collectives.json](results/e4_cerium_groundtruth/cerium_collectives.json) came from a compile-only run. See [compiler metadata](results/e4_cerium_groundtruth/summary.json) and [extraction code](experiments/e4_cerium_groundtruth.py).
* The area estimate is separate from the simulation. [Recorded synthesis statistics](results/switch_budget/area.txt) are included. To repeat the component mapping, use Yosys 0.71 and the three [Nangate45 libraries](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/master/flow/platforms/nangate45/lib) matching [the checksums](scripts/switch_area/libraries.sha256). Run `sh scripts/switch_area/reproduce.sh /path/to/lib`. Library files are external. Area proxies exclude routing, controller logic and timing closure.
* Build the report with `make course` using pdfLaTeX and BibTeX. The [paper directory](acm-template/README.md) includes the pre-rendered vector PDFs. Re-exporting editable figures requires additional tools described in its [figure instructions](acm-template/slides/README.md).
