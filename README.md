# SimFHE-Net

SimFHE-Net models how encrypted arithmetic, GPU memory traffic and collective communication interact on the critical path of a CKKS program. It extends [SimFHE](https://github.com/bu-icsg/SimFHE) with multi-GPU scheduling, a packet simulator and distributed matrix products. This is a CPU-based performance model. It neither executes encrypted inference nor needs a cluster.

[CS 6457 report](acm-template/main.pdf) · [Artifact guide](ARTIFACT.md) · [Tested replay](docs/replay-summary.json) · [Attribution](THIRD_PARTY.md)

## Run a first experiment

From the repository root, create a Python environment. Python 3.9 or later is supported by the package. The recorded run used Python 3.14.6.

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/reproduce.py
~~~

The quick check compares a live CPU simulation against the supplied outputs. Look for 328 compiler descriptors matched, a 7,500 µs bootstrap under both protocol fits and a final PASS. A saved calibration is used here. Outputs go to build/smoke.

## Evaluate the report

~~~sh
python -m pytest -q
python scripts/reproduce.py --full --workers 2
python scripts/plot_results.py --results build/full
~~~

The full run refits both models, reruns the sweeps and checks 31 CSVs. On the test Mac it took about five minutes. The plot command writes 14 numerical figures and regenerates the switch-control table. It leaves the manuscript and its editable PowerPoint figures intact. Running the plot command without arguments uses the bundled reference data. [ARTIFACT.md](ARTIFACT.md) explains each result and the optional dependencies.

For one configurable run, use the installed entry point or the equivalent module.

~~~sh
simfhe-run bootstrap_p8.yaml --out build/bootstrap
python -m simfhe.run configs/keyswitch_p8.yaml --set system.gpus=4 --out build/keyswitch
~~~

The bootstrap preset uses the Simple protocol set. Its 60 collective calls inject 1,888 MiB, including forwarding. The 459 MiB quoted in the report counts the logical buffers. The metrics answer different questions.

## Repository guide

| Location | Contents |
|---|---|
| [simfhe](simfhe/) | Single-device arithmetic counters and GPU, collective, network and workload models |
| [configs](configs/) | YAML presets for baseline, switch and sweep runs |
| [experiments](experiments/) | Study drivers. Use the reproduction script to isolate their output |
| [scripts](scripts/) | Reproduction, plotting, data extraction, switch area and packaging tools |
| [results](results/) | Reference CSVs, compiler records and study metadata |
| [tests](tests/) | Unit tests, numerical checks and end-to-end regressions |
| [acm-template](acm-template/) | The named course report, independent paper sources, vector figures and editable deck |

The earlier SimFHE arithmetic studies remain available with `python -m experiments.benchmarks --list`. Reported simulated times, compiler descriptors, host execution times and published hardware measurements have separate provenance. See the guide for the comparison boundaries.
