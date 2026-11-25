"""Run one simulation from a config file (PLAN Section 4.10).

    python -m simfhe.run configs/keyswitch_p8.yaml
    python -m simfhe.run configs/keyswitch_p8.yaml --set system.gpus=4 --out data/ks4
    python -m simfhe.run results/<run>/config.json      # rerun a recorded run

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
import warnings
from dataclasses import replace
from pathlib import Path

import yaml

from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.events import write_jsonl
from simfhe.multigpu.gpu_model import gpu_model
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.analytic import NetConfig, SwitchFeatures
from simfhe.netsim.p4 import P4Switch
from simfhe.netsim.scheduler import ScheduleConfig, schedule
from simfhe.netsim.security import SecurityConfig
from simfhe.netsim.switch_compute import SwitchCompute
from simfhe.netsim.topology import fabric
from simfhe.obs import export, metrics
from simfhe.workloads import bootstrap_cerium, keyswitch_mg, suite, traces

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"

WORKLOADS = {
    "keyswitch": keyswitch_mg.keyswitch,
    "rescale": keyswitch_mg.rescale_op,
    "modraise": keyswitch_mg.modraise_op,
    "mixed": keyswitch_mg.mixed,
    "bootstrap": bootstrap_cerium.bootstrap,
    "suite": suite.build_app,  # workload: {type: suite, app: <name in suite.SUITE>}
    # Milestone E: {type: optrace | colltrace | chakra, path: ...}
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
        raw = yaml.safe_load(Path(path).read_text()) or {}
        if "input" in raw and "net" in raw:  # a recorded run's config.json
            raw = raw["input"]
    cfg = deep_merge(DEFAULTS, base or {})
    name = raw.get("baseline")
    if name:
        cfg = deep_merge(cfg, load_baseline(name))
    cfg = deep_merge(cfg, raw)
    for item in overrides:
        key, _, value = item.partition("=")
        set_dotted(cfg, key.strip(), yaml.safe_load(value))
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
        raise ValueError("fidelity must be L1 or L1.5 (L2 is Milestone D)")
    cp = CeriumParams(P=int(sysc["gpus"]), **sysc.get("cerium", {}))
    g = sysc.get("gpu", "b200")
    if isinstance(g, str):
        gpu = gpu_model(g)
    else:
        g = dict(g)
        gpu = gpu_model(g.pop("preset", "b200"), **g)
    ca = sysc.get("collective_algorithm", {})
    net = NetConfig(
        fabric=fabric(sysc.get("topology", "b200x8"), **sysc.get("fabric", {})),
        security=SecurityConfig(**sysc.get("security", {})),
        switch=SwitchFeatures(**sysc.get("switch", {})),
        switch_compute=SwitchCompute(**sysc.get("switch_compute", {})),
        p4=P4Switch(**sysc.get("p4", {})),
        **{k: ca[k] for k in ("allgather", "reducescatter", "allreduce") if k in ca},
        **sysc.get("net", {}),
    )
    sched = ScheduleConfig(**sysc.get("schedule", {}))
    if fidelity == "L1.5":
        sched = replace(sched, link_queues=True)
    # F5 needs the switch to see plaintext residues: like F1-F4 it is off under
    # confidential computing unless NVLS stays on or FHE flows are exempt (the
    # scheduler then records a warning).
    if net.p4.scaleup and not net.p4.extern and (net.switch.F5 or net.switch.F6):
        # A2: pure RMT has no modular multiplier: F5 / F6 fall back to the GPUs
        warnings.warn(
            "P4-RMT switch has no modular multiplier: F5 / F6 fall back to the GPUs "
            "(set system.p4.mac_rate_per_s for the P4 + extern variant)",
            stacklevel=2,
        )
        net = replace(net, switch=replace(net.switch, F5=False, F6=False))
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
    ap = argparse.ArgumentParser(description="Run one simfhe multi-GPU simulation.")
    ap.add_argument("config", help="YAML (or a recorded config.json)")
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config key, e.g. system.gpus=4 (repeatable)",
    )
    ap.add_argument("--out", help="output directory (default: run.out)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    if cfg["run"].get("sweep"):
        from simfhe.obs.sweep import run_sweep

        out = run_sweep(cfg, args.out)
        print(f"wrote sweep to {out}")
        return
    res, out = run_config(cfg, args.out)
    s = metrics.summary(res)
    print(
        f"makespan {s['makespan_us']:.1f} us on {s['gpus']} GPUs; "
        f"{s['events']['comm']} collectives, {s['bytes']['wire'] / 2**20:.2f} MiB "
        f"on the wire ({s['bytes']['padding'] / 2**20:.2f} MiB padding); "
        f"comm hidden {s['comm_hidden_fraction']:.0%}"
    )
    print(f"wrote {out}")
    return res


if __name__ == "__main__":
    main()
