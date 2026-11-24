# SimFHE

SimFHE is a python-based custom simulator that can be used to benchmark the compute and memory requirements of a CKKS-based application.
SimFHE models the primitive operations in CKKS FHE scheme by keeping track of both individual compute operations as well as the DRAM transfers for a given cache size.
This enables one to benchmark the compute and memory requirements of individual complex operations as well as the CKKS-based application as a whole.

An execution of primitive operations and bootstrapping in SimFHE is parameterized by the CKKS scheme parameters, the number of functional units, the size of the on-chip memory, and the MAD optimizations to include in bootstrapping. 
SimFHE tracks compute at the modular arithmetic level, i.e., in terms of modular multiplications and additions.
SimFHE tracks DRAM transfers based on the data size and the available cache size instead of directly tracking cache hits or misses through actual data reads.
SimFHE implements the proposed memory-aware design optimizations in a modular fashion, allowing to toggle between each optimization independently so as to isolate the benefit of each optimization. 
In addition, many of these optimizations are memory-aware, and so for a large enough on-chip memory, SimFHE will automatically deploy the applicable optimization. 

SimFHE also helps in optimal parameter selection by combining the simulation of algorithmic optimizations and hardware constraints. 
Given the on-chip memory size, SimFHE searches the CKKS parameter space using a brute-force approach to find the optimal parameters that maximize the bootstrapping throughput for a given underlying compute system. 
The parameters computed by SimFHE include the high-level ring parameters such as the polynomial degree and coefficient modulus as well as the low-level, internal bootstrapping parameters such as the number of FFT iterations (fftIter) and the number of digits (dnum) in the KeySwitch operation. 
SimFHE can help answer questions like how changing a specific CKKS algorithm parameter or system constraint such as on-chip memory size would affect the overall bootstrapping performance. 
This, in turn, helps save significant design and development time.
Moreover, the security level constraints limit the number of possible parameter sets, so the optimal parameter search takes only a few minutes.

## Repository layout

| Path | Purpose |
|---|---|
| `simfhe/` | The simulator library. |
| `simfhe/params.py` | CKKS scheme parameters, architecture parameters (cache size, optimizations) and named presets. |
| `simfhe/perf_counter.py` | The cost counters every operation returns: modular ops, cycles and DRAM bytes. |
| `simfhe/poly.py` | Polynomial operations: add, multiply, NTT/iNTT, automorphism. |
| `simfhe/evaluator.py` | Ciphertext operations: multiply, rotate, key switching, rescale. |
| `simfhe/fft.py`, `eval_sine.py`, `poly_eval.py`, `bootstrap.py` | Bootstrapping and its parts (homomorphic FFT, EvalMod, polynomial evaluation). |
| `simfhe/workloads/` | Single-operation benchmarks and applications (logistic regression). |
| `simfhe/profiler.py`, `report.py`, `runner.py` | Record call trees, aggregate them, and print or save tables. |
| `experiments/benchmarks.py` | Named experiments (command-line entry point). |
| `scripts/` | Standalone scripts: `key_sizes.py` and closed-form cost models in `simplified/`. |
| `prototypes/` | Unfinished sketches that are not part of the simulator. |
| `tests/` | Unit and regression tests. |
| `docs/PLAN.md` | Roadmap for the multi-GPU, network-focused extension. |

## Getting started

Requires Python 3.9 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # installs simfhe in editable mode

python -m experiments.benchmarks    # bootstrap cost as each algorithmic optimization is added
./run_test.sh                       # unit tests
```

Table values are in units of 10^9: modular operations for compute, bytes for DRAM traffic.

## Running experiments

```bash
python -m experiments.benchmarks --list                     # available experiments
python -m experiments.benchmarks mem-ladder                 # bootstrap cost vs cache size
python -m experiments.benchmarks low-level aux --preset gpu # single operations, GPU-like parameters
python -m experiments.benchmarks fft-sweep --out data       # parameter sweep, saved to data/fft.csv
```

Parameter presets (`--preset`) are defined in `simfhe/params.py`: `best`, `gpu`, `lattigo`, `huge`
and `alg-opt`. To profile any other function, use the runner directly:

```python
from simfhe import params, runner
from simfhe.runner import Target

p = params.BEST_PARAMS
runner.print_table(*runner.run_single(Target("bootstrap.bootstrap", 2, [p])))
```

The standalone scripts run directly, e.g. `python scripts/simplified/fft_cost_bsgs.py`.
