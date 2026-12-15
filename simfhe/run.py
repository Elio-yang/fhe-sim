"""Run a simulation or sweep from a configuration file.

    simfhe-run bootstrap_p8.yaml --out data/bootstrap
    python -m simfhe.run configs/keyswitch_p8.yaml
    python -m simfhe.run configs/keyswitch_p8.yaml --set system.gpus=4 --out data/ks4
    python -m simfhe.run data/ks4/config.json --out data/replay

A config has three parts, as in ASTRA-sim: what runs (``workload``), on what machine
(``system``) and how (``run``). Missing keys take the defaults below; ``baseline:``
names a file in configs/ (``configs/baseline_<name>.yaml``) whose keys come first.
Order of precedence: defaults < baseline < the file < --set overrides < sweep point.

workload:
  type: keyswitch | rescale | modraise | mixed | bootstrap | suite (app: <name>)
  ...                                             builder parameters
system:
  gpus: 8                                         P
  gpu: b200_cerium | {preset: b200, ops_eff: 1.0, ...}   GpuModel (C0-calibrated
                                                presets end in _cerium)
  topology: b200x8                                Fabric preset
  fabric: {link_bw_GBps: 900, ...}                Fabric overrides
  collective_algorithm: {allgather: ring, reducescatter: ring, allreduce: ring}
  switch: {F1: false, F2: false, F3: false, F4: false}
  security: {cc_mode: false, ...}                 SecurityConfig
  net: {latency_model: nccl, protocol: simple, ...}   other NetConfig fields
  cerium: {L: 51, limb_placement: round_robin, ...}   CeriumParams (P = gpus)
  schedule: {serialize_collectives: true, staging_copies: false}
run:
  fidelity: L1
  out: results/<name>
  dump_trace: false                               write events.jsonl
  sweep: {system.gpus: [2, 4, 8], ...}            grid; see simfhe.obs.sweep
"""

import argparse
import copy
from dataclasses import replace
from pathlib import Path

import yaml

from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.events import write_jsonl
from simfhe.multigpu.gpu_model import gpu_model
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.analytic import NetConfig, SwitchFeatures
from simfhe.netsim.budget import SwitchBudget
from simfhe.netsim.scheduler import ScheduleConfig, schedule
from simfhe.netsim.security import SecurityConfig
from simfhe.netsim.switch_compute import SwitchCompute
from simfhe.netsim.topology import fabric
from simfhe.obs import export, metrics
from simfhe.workloads import bootstrap_cerium, keyswitch_mg, suite, traces

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
if not CONFIG_DIR.is_dir():  # Source checkout or editable installation.
    CONFIG_DIR = CONFIG_DIR.parent.parent / "configs"

WORKLOADS = {
    "keyswitch": keyswitch_mg.keyswitch,
    "rescale": keyswitch_mg.rescale_op,
    "modraise": keyswitch_mg.modraise_op,
    "mixed": keyswitch_mg.mixed,
    "bootstrap": bootstrap_cerium.bootstrap,
    "suite": suite.build_app,  # workload: {type: suite, app: <name in suite.SUITE>}
    # Trace replay: {type: optrace | colltrace | chakra, path: ...}
    "optrace": traces.optrace,
    "colltrace": traces.colltrace,
    "chakra": traces.chakra,
}

DEFAULTS = {
    "workload": {"type": "keyswitch"},
    "system": {
        "gpus": 8,
        "gpu": "b200_cerium",  # C0-calibrated preset
        "topology": "b200x8",
        "fabric": {},
        "collective_algorithm": {
            "allgather": "ring",
            "reducescatter": "ring",
            "allreduce": "ring",
        },
        "switch": {"F1": False, "F2": False, "F3": False, "F4": False},
        "security": {},
        "net": {},
        "cerium": {},
        "schedule": {},
    },
    "run": {"fidelity": "L1", "out": "data/run", "dump_trace": False, "sweep": {}},
}


# -- config handling ---------------------------------------------------------------------


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(cfg: dict, key: str, value):
    """cfg["a"]["b"]["c"] = value for key "a.b.c" (creating dicts as needed). A string
    on the way (e.g. gpu: b200_cerium) becomes {preset: <string>} so deeper keys such
    as system.gpu.kernel_fixed_us can be set."""
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        child = node.get(p)
        if isinstance(child, str):
            child = {"preset": child}
        elif not isinstance(child, dict):
            child = {}
        node[p] = child
        node = child
    node[parts[-1]] = value


def get_dotted(cfg: dict, key: str):
    """cfg["a"]["b"]["c"]; a string node answers ".preset" (see set_dotted)."""
    node = cfg
    for p in key.split("."):
        if isinstance(node, str):
            node = {"preset": node}
        node = node[p]
    return node


def load_config(path=None, overrides=(), base: dict = None) -> dict:
    """Merge defaults, the named baseline, the file and "key=value" overrides."""
    raw = {}
    if path is not None:
        path = Path(path)
        if (
            path.parent == Path(".")
            and not path.exists()
            and (CONFIG_DIR / path).is_file()
        ):
            path = CONFIG_DIR / path
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: expected a YAML mapping")
        if "input" in raw and "net" in raw:  # a recorded run's config.json
            raw = raw["input"]
    cfg = deep_merge(DEFAULTS, base or {})
    name = raw.get("baseline")
    if name:
        cfg = deep_merge(cfg, load_baseline(name))
    cfg = deep_merge(cfg, raw)
    for item in overrides:
        key, sep, value = item.partition("=")
        key = key.strip()
        if not sep or not all(key.split(".")) or not value.strip():
            raise ValueError(f"expected --set KEY=VALUE, got {item!r}")
        set_dotted(cfg, key, yaml.safe_load(value))
    return cfg


def load_baseline(name: str) -> dict:
    path = CONFIG_DIR / f"baseline_{name}.yaml"
    if not path.exists():
        known = sorted(
            p.stem[len("baseline_") :] for p in CONFIG_DIR.glob("baseline_*")
        )
        raise KeyError(f"unknown baseline {name!r}; known: {known}")
    data = yaml.safe_load(path.read_text()) or {}
    data.pop("description", None)
    return data


def build(cfg: dict):
    """(CeriumParams, NetConfig, GpuModel, ScheduleConfig) from a merged config."""
    sysc = cfg["system"]
    fidelity = cfg["run"].get("fidelity", "L1")
    if fidelity not in ("L1", "L1.5"):
        raise ValueError(
            "run.fidelity must be L1 or L1.5. Use simfhe.netsim.packet for packet replay."
        )
    cp = CeriumParams(P=int(sysc["gpus"]), **sysc.get("cerium", {}))
    g = sysc.get("gpu", "b200")
    if isinstance(g, str):
        gpu = gpu_model(g)
    else:
        g = dict(g)
        gpu = gpu_model(g.pop("preset", "b200"), **g)
    ca = sysc.get("collective_algorithm", {})
    budget = sysc.get("switch_budget")
    net = NetConfig(
        budget=SwitchBudget(**budget) if budget is not None else None,
        fabric=fabric(sysc.get("topology", "b200x8"), **sysc.get("fabric", {})),
        security=SecurityConfig(**sysc.get("security", {})),
        switch=SwitchFeatures(**sysc.get("switch", {})),
        switch_compute=SwitchCompute(**sysc.get("switch_compute", {})),
        **{k: ca[k] for k in ("allgather", "reducescatter", "allreduce") if k in ca},
        **sysc.get("net", {}),
    )
    sched = ScheduleConfig(**sysc.get("schedule", {}))
    if fidelity == "L1.5":
        sched = replace(sched, link_queues=True)
    # F5 needs the switch to see plaintext residues: like F1-F4 it is off under
    # confidential computing unless NVLS stays on or FHE flows are exempt (the
    # scheduler then records a warning).
    if net.security.switch_features_available():
        sw = net.switch
        cp = replace(
            cp,
            switch_bconv=sw.F5,
            switch_rescale=sw.F6,
            switch_accumulate=sw.F7 or sw.F7_stream,
            switch_accumulate_stream=sw.F7_stream,
        )
    return cp, net, gpu, sched


def build_trace(cfg: dict, cp: CeriumParams) -> Trace:
    w = dict(cfg["workload"])
    kind = w.pop("type")
    if kind not in WORKLOADS:
        raise KeyError(f"unknown workload {kind!r}; known: {sorted(WORKLOADS)}")
    tr = Trace(cp)
    WORKLOADS[kind](tr, **w)
    return tr


def run_config(cfg: dict, out=None, write=True):
    """Build and schedule one run; write its directory. Returns (result, out path)."""
    cp, net, gpu, sched = build(cfg)
    tr = build_trace(cfg, cp)
    res = schedule(tr, net, gpu, sched)
    out = Path(out or cfg["run"]["out"])
    if write:
        export.write_run(res, out, {"input": cfg})
        if cfg["run"].get("dump_trace"):
            write_jsonl(tr.events, out / "events.jsonl")
    return res, out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Run a multi-GPU CKKS simulation or sweep."
    )
    ap.add_argument(
        "config",
        help="YAML file, recorded config.json or bundled name such as bootstrap_p8.yaml",
    )
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config key, e.g. system.gpus=4 (repeatable)",
    )
    ap.add_argument("--out", help="output directory (default: run.out)")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config, args.set)
    except (OSError, KeyError, ValueError, yaml.YAMLError) as exc:
        ap.error(str(exc))
    if cfg["run"].get("sweep"):
        from simfhe.obs.sweep import run_sweep

        out = run_sweep(cfg, args.out)
        print(f"wrote sweep to {out}")
        return
    res, out = run_config(cfg, args.out)
    s = metrics.summary(res)
    # A trace can compress repeated calls into one node. Count each repetition
    # just as the byte totals do. Some programs also leave ranks idle.
    calls = sum(s["collectives"]["by_type"].values())
    active = s["gpus"]
    configured = int(cfg["system"]["gpus"])
    ranks = (
        f"{configured} GPUs"
        if active == configured
        else f"{active} active GPUs ({configured} configured)"
    )
    print(
        f"makespan {s['makespan_us']:.1f} us on {ranks}\n"
        f"{calls} collective calls ({s['events']['comm']} communication nodes), "
        f"{s['bytes']['wire'] / 2**20:.2f} MiB injected "
        f"({s['bytes']['padding'] / 2**20:.2f} MiB padding), "
        f"{s['comm_hidden_fraction']:.0%} of communication hidden"
    )
    print(f"wrote {out}")
    return res


def cli():
    """Console entry point. The Python API returns a result object, not an exit code."""
    main()


if __name__ == "__main__":
    cli()
