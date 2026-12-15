# SimFHE-Net

SimFHE-Net is a CPU simulator for multi-GPU CKKS fully homomorphic encryption. It models GPU computation, memory traffic and collective communication on a shared timeline. Use it to compare ring and switch collectives, study finite switch buffers, or explore how encrypted matrix layouts affect execution time and traffic.

The simulator extends [SimFHE](https://github.com/bu-icsg/SimFHE). It schedules operations and counts data movement. It does not execute cryptographic kernels or measure hardware performance. The standard experiments run offline after installation, without GPUs, model weights, a network testbed or an external compiler.

## 1. Install

Use a POSIX shell and Python 3.9 or newer. Clone the repository with an account that has read access. If you have a source archive, unpack it and start in the directory containing `pyproject.toml`.

```sh
git clone https://github.com/Elio-yang/fhe-sim.git
cd fhe-sim
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

This installs the simulator in editable mode, the `simfhe-run` command, plotting libraries and test tools. For the exact package versions used on macOS arm64 with CPython 3.14.6, use `python -m pip install -c constraints-tested.txt -r requirements.txt` in place of the install command above. Other Python versions may require different package versions.

## 2. Verify the installation

```sh
python scripts/reproduce.py
python -m pytest -q
```

The quick replay uses saved calibration parameters to schedule new events, match 328 rank-local compiler descriptors, evaluate matrix products and simulate a multicast. Look for `PASS` and inspect `build/smoke/summary.json`, `smoke.csv` and `signatures.csv`. The replay takes about a second on an Apple M2. The tests take about a minute. One test skips if the optional Cerium checkout is absent.

| Check | Expected simulation result |
|---|---|
| Eight-GPU bootstrap | 7,500 µs under both protocol fits |
| Slowdown with NVLS disabled | 6.92% with Simple, 1.69% with Expanded |
| Replacement switch with 3 µs startup | 6,746.8 µs, a 10.04% reduction |
| Plaintext × ciphertext, 128 columns | Paired slots 2.67 ms, coefficients 35.85 ms |
| Plaintext × ciphertext, 8,192 columns | Paired slots 168.11 ms, coefficients 70.39 ms |
| Ciphertext × ciphertext, order 8,192 | Local restoration 179.04 ms and 896 MiB/GPU, distributed restoration 150.01 ms and 2,944 MiB/GPU |
| 14 MiB multicast | 3,584 frames, 19.38 µs to last delivery |

## 3. Run a workload or sweep

```sh
simfhe-run bootstrap_p8.yaml --out build/bootstrap
python -m simfhe.run configs/keyswitch_p8.yaml --set system.gpus=4 --out build/keyswitch
python -m simfhe.run build/keyswitch/config.json --out build/replay
python -m simfhe.run configs/sweep_keyswitch.yaml --out build/sweep
```

The first command schedules an eight-GPU bootstrap. Its 60 collective calls have 459 MiB of logical buffers and inject 1,888 MiB including forwarding. The second overrides a [YAML preset](configs/keyswitch_p8.yaml). The third reuses the recorded configuration. Both key switches should take about 639.2 µs in simulated time. The last command writes 12 configurations to `build/sweep/sweep.csv`.

For a single run, read `summary.json` for latency and traffic totals, `collectives.csv` for per-call choices and `intervals.csv` for overlap. The same directory contains GPU kernels, per-link traffic, a traffic matrix and a timeline. Set `--set run.dump_trace=true` to save the input events as JSON Lines. See [configs](configs/) for ring-only, Cerium and idealized-switch baselines.

## 4. Reproduce the full evaluation

```sh
python scripts/reproduce.py --full --workers 2
python scripts/plot_results.py --results build/full
```

The first command refits the protocols and replays the compiler comparisons, applications, matrix products, switch controls and packet experiments. Allow about five minutes on an Apple M2 with two packet workers. Use `--workers 1` for lower concurrency. For an alternate destination, pass `--out build/my-run` to the runner and `--results build/my-run` to the plotter.

A complete run checks **31 CSVs and 7,334 rows** against [results](results/). The runner checks row and column order, integer counts and categorical fields. Floating-point tolerances are 1e-8 relative and 1e-7 absolute. Host timings must be finite and positive. Host and Python version strings may vary. The [recorded run](results/replay-summary.json) lists all tables, row counts and job times.

* Read `build/full/summary.json` for status and `build/full/logs/` for individual jobs. A mismatch returns a nonzero exit code. After a failed run, use a fresh output directory.
* Run `python scripts/plot_results.py` to plot the bundled reference data immediately. The default output directory is `build/plots/`. Use `--out` to change it. The plotter generates 14 PDFs, `bootstrap_timeline.json` and `controls.tex`. No TeX installation is needed.
* Keep `results/` unchanged for comparisons. The replay runner sets `SIMFHE_RESULTS_DIR` for all child jobs. When running an individual driver, use a separate directory, for example `SIMFHE_RESULTS_DIR=build/grid python -m experiments.matrix_grid`. Some studies need earlier calibration outputs, so run the full sequence for comparisons across studies.

### Find the inputs for a plot

Paths below are relative to `results/` or `build/full/`. The [replay driver](scripts/reproduce.py) lists the execution order. The [plotting code](scripts/plots/) reads the same CSVs in both cases.

| Plot or output | Experiment modules | Input data |
|---|---|---|
| Validation | `c_validation` | `c_validation/validation.csv` |
| Bootstrap phases and timeline | `e2_bootstrap_traffic`, `critical_path` | `e2_bootstrap_traffic/phase_bytes.csv`, `critical_path/comparisons.csv` |
| Workload scaling and application breakdown | `scaling_policies`, `app_phases` | `gemm_system/{program_scaling,matrix_scaling}.csv`, `gemm_placement/phases.csv` |
| Width, grid and tile overlap | `gemm_placement`, `matrix_grid`, `gemm_overlap` | `gemm_placement/{exchange,grid,overlap}.csv` |
| Product scaling, movement and restoration | `gemm_system`, `scaling_policies` | `gemm_system/{plans,best,matrix_scaling}.csv` |
| Device and cluster capacity | `matrix_capacity` | `gemm_system/{memory,cluster}.csv` |
| Switch slots, service and savings | `finite_slots`, `switch_budget`, `offload_controls` | `gemm_system/slots.csv`, `switch_budget/{budgets,controls}.csv` |

### Interpret the numbers

**Calibration.** The one- and eight-GPU B200 bootstrap times of 14.5 and 7.5 ms from [Cerium, Table 1](https://arxiv.org/pdf/2512.11269#page=11) anchor the fits. Two- and four-GPU results are held out. Simple allows the Simple ring protocol and NVLS. Expanded also allows LL and LL128. Model error depends on workload. For example, the Llama block matches logical data volume within 0.56% even though the trace omits 88 of 870 calls.

**Switch controls.** Compare services on the same workload graph and startup time. At 25 µs startup, replacing the switch saves 0.36% on bootstrapping. Moving only NVLS startup to 3 µs saves 5.18%. The combined change saves 10.04%. The scheduler can change protocol choices, so these savings are not additive. Packet experiments model finite credits, skew and buffering for a single collective. They exclude packet loss and competing jobs.

**Matrix products.** Each layout starts with native inputs and returns two ciphertext components to the same logical row owners before rescaling. The matched comparison includes output restoration. The tile-overlap experiment isolates a single stage at an assumed production rate. Compare latency and per-GPU traffic together. Distributed restoration can finish sooner even when it sends more bytes. These experiments do not evaluate encryption accuracy, noise growth or end-to-end inference.

## 5. Optional checks

### Compiler inputs

The [compiler extract](results/e4_cerium_groundtruth/cerium_collectives.json) and [build metadata](results/e4_cerium_groundtruth/summary.json) come from a compile-only run of [Cerium](https://github.com/CMU-CAOS/Cerium/tree/6b48704). To check the generated key-switch digit tables against the original C++ file, run the following from the repository root.

```sh
git clone https://github.com/CMU-CAOS/Cerium.git build/Cerium
git -C build/Cerium checkout --detach 6b48704
CERIUM_SRC="$PWD/build/Cerium" python -m pytest -q tests/test_cerium_digits.py
```

### Switch component area

The [recorded synthesis statistics](results/switch_budget/area.txt) are sufficient for the standard replay. To repeat the component estimate, install Yosys 0.71 and `shasum`. Download the three Liberty files named in [libraries.sha256](scripts/switch_area/libraries.sha256) from the [OpenROAD Nangate45 library](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/master/flow/platforms/nangate45/lib) into one directory.

```sh
sh scripts/switch_area/reproduce.sh /path/to/nangate45/lib
```

The script checks the hashes before synthesis and prints the temporary output path. The area estimates exclude routing, controller logic and timing closure.

## Development

The [simulator](simfhe/) contains arithmetic counters, workload lowering, network models and observability tools. [Experiments](experiments/) generate the study data. [Scripts](scripts/) handle replay, plots and input extraction. The [tests](tests/) cover numerical invariants, network scheduling and end-to-end runs.

| Make target | Action |
|---|---|
| `make check` | Run the smoke check, test suite and reference plots |
| `make full WORKERS=2` | Refit and replay the evaluation |
| `make plots RESULTS=build/full` | Plot the regenerated tables |
| `make lint` | Check Python code with Ruff |

## License and credits

SimFHE-Net extends [Boston University’s SimFHE](https://github.com/bu-icsg/SimFHE). The [BSD 3-Clause license](LICENSE) retains the upstream notice and identifies the extensions. The generated digit tables, extracted communication descriptors and workload inventories use Cerium inputs. See the [Cerium license and notices](third_party/Cerium-LICENSE.txt), [digit-table generator](scripts/gen_cerium_digits.py) and [compiler comparison](experiments/e4_cerium_groundtruth.py). Timing parameters draw on [NCCL v2.32.7-1](https://github.com/NVIDIA/nccl/tree/v2.32.7-1/src/tuning). This repository includes no model weights, CUDA runtime or external cell libraries.
