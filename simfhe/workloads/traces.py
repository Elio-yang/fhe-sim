"""Milestone E: workload inputs from traces, and cross-checks.

E1 op traces (``optrace``): JSON Lines of homomorphic operations, replayed through
   the FHE lowering. Each line is an operation in the inventory schema
   (simfhe/workloads/inventory.py), e.g. {"op": "rotate", "count": 8, "level": 13,
   "hoisting": "input_hoisted", "hoisted_group": 8}. A line {"step": name,
   "mapping": {...}} starts a new step with that GPU mapping (default: one stream
   over all P GPUs, i.e. limb-split). No Python code is needed to add a workload.
E2 collective traces (``colltrace``): JSON Lines replayed with no FHE lowering, for
   non-FHE or externally produced traffic. A line is either a collective
   {"collective": "allgather" | "reducescatter" | "allreduce", "group": [...],
   "bytes": S (the nccl-tests buffer) or "limbs": m, "deps": [line numbers]} or a
   compute gap {"compute_us": t, "gpu": g, "deps": [...]}; without "deps" a line
   depends on the previous line touching the same GPUs. CommEvent.to_dict lines
   (write_jsonl) also load.
E3 Chakra (``chakra_export`` / ``chakra``): one JSON file per rank with nodes in the
   schema of Chakra's execution trace (et_def.proto: id, name, type COMP_NODE /
   COMM_COLL_NODE, data_deps, duration_micros, attr comm_type / comm_size /
   pg_name). Computes keep their scheduled durations; collectives are retimed by the
   network model on import. Conversion to Chakra's protobuf is left to Chakra's own
   tools (the protobuf package is not a dependency).
E4 Cerium instruction files (``parse_ll_functions`` / ``import_cerium``): the
   ``<output>/<function>/partition_<j>/ll.functions`` text that Cerium's compiler
   writes (compiler_io.cc:141-150; FusedKernel::write_instruction,
   cuda_kernel.cc:1707-1900): blocks "function<i> { .id: .. .type: drm|ags|ard|...
   .comm_size: <GPUs> .comm_num_limbs: <m> ... }". Drm = AllGather, Ags =
   ReduceScatter, Ard = AllReduce (nccl_ops.cu). .comm_dests lists the slots of the
   collective's buffer with "Z" for a zero (padding) limb (write_value), so padding
   is measured, not inferred. ``compare_with_trace`` sets the
   imported collectives next to a simulated trace's. Built from reading the writer
   code only; no Cerium program is run here.
"""

import heapq
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

from simfhe.multigpu.events import Collective, CommEvent, ComputeEvent, Origin
from simfhe.workloads import inventory

# -- E1 ---------------------------------------------------------------------------------


def load_optrace(path) -> dict:
    """An inventory dict {"steps": [...]} from an op-trace JSON Lines file."""
    steps: List[dict] = []
    cur = None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        d = json.loads(line)
        if "op" not in d:  # a step header
            cur = {
                "name": d.get("step", f"step{len(steps)}"),
                "mapping": d.get("mapping", {"kind": "partition", "stream_size": "P"}),
                "ops": [],
            }
            steps.append(cur)
            continue
        if cur is None:
            cur = {
                "name": "step0",
                "mapping": {"kind": "partition", "stream_size": "P"},
                "ops": [],
            }
            steps.append(cur)
        cur["ops"].append(d)
    return {"steps": steps}


def optrace(tr, path, **options):
    """Workload: replay an op trace through the lowering (E1)."""
    return inventory.build(tr, load_optrace(path), **options)


# -- E2 ---------------------------------------------------------------------------------


def _delay(tr, gpu, us, deps):
    """A compute event that takes exactly ``us`` (GpuModel honors meta duration_us)."""
    ev = ComputeEvent(
        id=tr.new_id(),
        gpu=gpu,
        kind="trace_compute",
        limbs=0,
        deps=tuple(deps),
        scope=tr.scope_path,
        meta={"duration_us": float(us)},
    )
    tr.events.append(ev)
    return ev.id


def colltrace(tr, path):
    """Workload: replay a collective trace with no FHE lowering (E2)."""
    lines = [
        json.loads(x)
        for x in Path(path).read_text().splitlines()
        if x.strip() and not x.strip().startswith("#")
    ]
    ids: List[tuple] = []
    last: Dict[int, tuple] = {}
    for d in lines:
        if "id" in d and "slots" in d:  # a CommEvent.to_dict line
            gpus = tuple(d["group"])
        else:
            gpus = tuple(d.get("group", [d.get("gpu", 0)]))
        if "deps" in d and "slots" not in d:
            deps = tuple(i for k in d["deps"] for i in ids[k])
        else:
            deps = tuple(dict.fromkeys(i for g in gpus for i in last.get(g, ())))
        if "compute_us" in d:
            out = (_delay(tr, d.get("gpu", gpus[0]), d["compute_us"], deps),)
        else:
            coll = Collective(d["collective"])
            P = len(gpus)
            if "slots" in d:
                ev = CommEvent.from_dict({**d, "id": tr.new_id(), "deps": list(deps)})
                tr.events.append(ev)
                out = (ev.id,)
            else:
                if "limbs" in d:
                    m, lb = int(d["limbs"]), tr.cp.limb_bytes
                else:
                    S = int(d["bytes"])
                    m, lb = 1, max(1, S // (P if coll != Collective.ALLREDUCE else 1))
                if coll == Collective.ALLREDUCE:
                    rl = [list(range(m))] * P
                else:
                    rl = [list(range(r * m, (r + 1) * m)) for r in range(P)]
                (ev,) = CommEvent.from_rank_limbs(
                    tr.new_id(),
                    gpus,
                    coll,
                    [rl],
                    lb,
                    Origin(d.get("origin", "cross_partition")),
                    fusion=True,
                    deps=deps,
                    scope=tr.scope_path,
                )
                tr.events.append(ev)
                out = (ev.id,)
        ids.append(out)
        for g in gpus:
            last[g] = out
    return {"lines": len(lines)}


# -- E3 ---------------------------------------------------------------------------------

CHAKRA_COMM = {
    Collective.ALLGATHER: "ALL_GATHER",
    Collective.REDUCESCATTER: "REDUCE_SCATTER",
    Collective.ALLREDUCE: "ALL_REDUCE",
}


def chakra_export(res, out_dir) -> List[Path]:
    """Write one Chakra-schema JSON file per rank of a scheduled run (E3)."""
    tr = res.trace
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for g in res.gpus:
        nodes = []
        for e in tr.events:
            if isinstance(e, ComputeEvent) and e.gpu == g:
                nodes.append(
                    {
                        "id": e.id,
                        "name": f"{e.kind}:{e.scope}",
                        "type": "COMP_NODE",
                        "data_deps": list(e.deps),
                        "duration_micros": res.end[e.id] - res.start[e.id],
                    }
                )
            elif isinstance(e, CommEvent) and g in e.group:
                nodes.append(
                    {
                        "id": e.id,
                        "name": f"{e.collective.value}:{e.scope}",
                        "type": "COMM_COLL_NODE",
                        "data_deps": list(e.deps),
                        "attr": {
                            "comm_type": CHAKRA_COMM[e.collective],
                            "comm_size": e.buffer_bytes,
                            "pg_name": ",".join(map(str, e.group)),
                            "simfhe": e.to_dict(),
                        },
                    }
                )
        p = out / f"et.{g}.json"
        p.write_text(json.dumps({"rank": g, "nodes": nodes}))
        paths.append(p)
    return paths


def _dep_order(nodes: Dict[int, dict]) -> List[int]:
    """Node ids so that each follows its data deps, smallest id first among the
    ready ones (horizontal fusion can make a call depend on later ids)."""
    users: Dict[int, List[int]] = {i: [] for i in nodes}
    need = {}
    for i, n in nodes.items():
        deps = {d for d in n["data_deps"] if d in nodes and d != i}
        need[i] = len(deps)
        for d in deps:
            users[d].append(i)
    ready = [i for i, k in need.items() if k == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        i = heapq.heappop(ready)
        order.append(i)
        for u in users[i]:
            need[u] -= 1
            if need[u] == 0:
                heapq.heappush(ready, u)
    if len(order) != len(nodes):
        raise ValueError("Chakra trace has a dependency cycle")
    return order


def chakra(tr, path):
    """Workload: import per-rank Chakra-schema JSON files (E3). Computes keep their
    durations; collectives are rebuilt (one per id across ranks) and retimed."""
    nodes: Dict[int, dict] = {}
    for f in sorted(Path(path).glob("et.*.json")):
        doc = json.loads(f.read_text())
        for n in doc["nodes"]:
            n = dict(n)
            n["_rank"] = doc["rank"]
            nodes.setdefault(n["id"], n)
    remap: Dict[int, int] = {}
    for old in _dep_order(nodes):
        n = nodes[old]
        deps = tuple(remap[d] for d in n["data_deps"] if d in remap)
        if n["type"] == "COMP_NODE":
            remap[old] = _delay(tr, n["_rank"], n["duration_micros"], deps)
        else:
            d = dict(n["attr"]["simfhe"])
            d.update(id=tr.new_id(), deps=list(deps))
            ev = CommEvent.from_dict(d)
            tr.events.append(ev)
            remap[old] = ev.id
    return {"nodes": len(nodes)}


# -- E4 ---------------------------------------------------------------------------------

CERIUM_TYPES = {"drm": "allgather", "ags": "reducescatter", "ard": "allreduce"}
_BLOCK = re.compile(r"function\d+\s*\{(.*?)\n\}", re.S)
# [ \t] (not \s): Cerium writes many fields empty (".rsv: " then a newline); \s would
# match the newline and swallow the next field.
_FIELD = re.compile(r"^[ \t]*\.(\w+):[ \t]*(.*)$", re.M)


def parse_ll_functions(text: str) -> List[dict]:
    """The collective instructions of one Cerium ll.functions file, in order."""
    out = []
    for block in _BLOCK.findall(text):
        f = dict(_FIELD.findall(block))
        kind = f.get("type", "").strip()
        if kind not in CERIUM_TYPES:
            continue
        srcs = [x.strip() for x in f.get("comm_srcs", "").split(",") if x.strip()]
        dests = [x.strip() for x in f.get("comm_dests", "").split(",") if x.strip()]
        out.append(
            {
                "id": int(f.get("id", "-1").strip() or -1),
                "collective": CERIUM_TYPES[kind],
                "comm_size": int(f.get("comm_size", "0").strip() or 0),
                "comm_num_limbs": int(f.get("comm_num_limbs", "0").strip() or 0),
                # after register allocation sources print as registers; the
                # destination slots keep "Z" for a zero (padding) limb
                # (FusedKernel::write_value, cuda_kernel.cc:1688-1705)
                "srcs": len(srcs),
                "dests": len(dests),
                "dests_zero": sum(1 for x in dests if x == "Z"),
            }
        )
    return out


def extract_cerium(function_dir) -> Dict[str, List[dict]]:
    """A compact copy of a compiled function's collectives, per partition (JSON
    keys are strings): id, collective, comm_size, comm_num_limbs and ``mask``, one
    character per .comm_dests slot ("Z" a zero limb, "R" a real one)."""
    d = Path(function_dir)
    colls = import_cerium(d)
    out = {}
    for p, cs in colls.items():
        text = (d / f"partition_{p}" / "ll.functions").read_text()
        rows = []
        for block in _BLOCK.findall(text):
            f = dict(_FIELD.findall(block))
            if f.get("type", "").strip() in CERIUM_TYPES:
                ds = [
                    x.strip() for x in f.get("comm_dests", "").split(",") if x.strip()
                ]
                rows.append("".join("Z" if x == "Z" else "R" for x in ds))
        out[str(p)] = [
            {k: c[k] for k in ("id", "collective", "comm_size", "comm_num_limbs")}
            | {"mask": m}
            for c, m in zip(cs, rows)
        ]
    return out


def measure_cerium(source) -> List[dict]:
    """Each collective of a compiled Cerium function ONCE, with its measured padding.

    ``source`` is a compiled function directory or an ``extract_cerium`` dict. The
    k-th collective of group size s on every partition of an aligned block of s
    partitions is one NCCL call. A buffer slot is real if any member's .comm_dests
    holds a limb there ("Z" on every member = a zero limb); ``useful_slots`` counts,
    per member, the real slots it keeps that another member sent, i.e. the bytes of a
    ring or direct AllGather's (s - 1) m slots per receiver that someone needs."""
    ext = source if isinstance(source, dict) else extract_cerium(source)
    colls = {int(p): v for p, v in ext.items()}
    seqs: Dict[tuple, Dict[int, List[int]]] = {}
    for p, cs in colls.items():
        for i, c in enumerate(cs):
            s = c["comm_size"]
            seqs.setdefault((s, p // s), {}).setdefault(p, []).append(i)
    out = []
    for (s, blk), members in sorted(seqs.items()):
        n = {len(v) for v in members.values()}
        if len(members) != s or len(n) != 1:
            raise ValueError(f"group {blk} of size {s} does not align: {n}")
        for k in range(n.pop()):
            idx = {p: members[p][k] for p in members}
            c = colls[blk * s][idx[blk * s]]
            m, kind = c["comm_num_limbs"], c["collective"]
            if any(colls[p][i]["comm_num_limbs"] != m for p, i in idx.items()):
                raise ValueError(f"collective {k} of group {blk} differs in size")
            rows = {p - blk * s: colls[p][i]["mask"] for p, i in idx.items()}
            width = len(next(iter(rows.values())))
            real = [any(r[j] == "R" for r in rows.values()) for j in range(width)]

            def owner(j, m=m, width=width, s=s):
                return j // m if width == s * m else -1

            out.append(
                {
                    "collective": kind,
                    "comm_size": s,
                    "group": tuple(range(blk * s, blk * s + s)),
                    "chunk_limbs": m,
                    "slots": width,
                    "real_slots": sum(real),
                    "senders": len({owner(j) for j in range(width) if real[j]}),
                    "receivers": sum(
                        1
                        for q, r in rows.items()
                        if any(r[j] == "R" and owner(j) != q for j in range(width))
                    ),
                    "useful_slots": sum(
                        1
                        for q, r in rows.items()
                        for j in range(width)
                        if r[j] == "R" and owner(j) != q
                    ),
                    "first_id": c["id"],
                }
            )
    return out


CERIUM_INPUT_KINDS = {
    "k": "keys",
    "p": "plaintexts",
    "s": "scalars",
    "i": "ciphertexts",
    "v": "ciphertexts",
}


def cerium_inputs(function_dir) -> Dict[int, Dict[str, int]]:
    """Per partition, the limbs of each kind of input a compiled Cerium function
    loads (branch simai-scale, memory ground truth): partition_<j>/inputs<j>
    ("<name> | <descriptor> | [limbs held]") and inputs_remapable<j> (weights
    streamed from the host). Keys "keys", "plaintexts", "scalars" (one word per
    limb), "ciphertexts", "remapable", and "distinct_keys"."""
    out = {}
    for d in sorted(Path(function_dir).glob("partition_*")):
        j = int(d.name.split("_")[1])
        tally: Dict[str, int] = Counter()
        keys = set()
        for fname, kind_of in (
            (f"inputs{j}", None),
            (f"inputs_remapable{j}", "remapable"),
        ):
            f = d / fname
            if not f.exists():
                continue
            for line in f.read_text().splitlines()[1:]:
                parts = [x.strip() for x in line.split("|")]
                if len(parts) < 3:
                    continue
                n = len([x for x in parts[2].strip("[]").split(",") if x.strip()])
                kind = kind_of or CERIUM_INPUT_KINDS.get(parts[0][:1], "other")
                tally[kind] += n
                if kind == "keys":
                    keys.add(parts[1].rsplit(":", 1)[0])
        tally["distinct_keys"] = len(keys)
        out[j] = dict(tally)
    return out


def import_cerium(function_dir) -> Dict[int, List[dict]]:
    """{partition: collectives} from <output>/<function>/partition_<j>/ll.functions.

    Raises ValueError if a collective has no group size or chunk (a format drift
    must not pass silently)."""
    out = {}
    for d in sorted(Path(function_dir).glob("partition_*")):
        f = d / "ll.functions"
        if f.exists():
            colls = parse_ll_functions(f.read_text())
            bad = [c for c in colls if c["comm_size"] <= 0 or c["comm_num_limbs"] <= 0]
            if bad:
                raise ValueError(
                    f"{f}: {len(bad)} collective(s) without .comm_size / "
                    f".comm_num_limbs (first: function {bad[0]['id']}); format drift?"
                )
            out[int(d.name.split("_")[1])] = colls
    return out


def compare_with_trace(imported: Dict[int, List[dict]], tr, partition=0) -> List[dict]:
    """Per (collective, group size, chunk limbs): Cerium's count on one partition vs
    the simulated trace's count of calls that include that GPU."""
    cer = Counter(
        (c["collective"], c["comm_size"], c["comm_num_limbs"])
        for c in imported.get(partition, [])
    )
    sim = Counter(
        (e.collective.value, e.P, e.chunk_limbs)
        for e in tr.comm_events
        if partition in e.group
        for _ in range(e.count)
    )
    rows = []
    for k in sorted(set(cer) | set(sim)):
        rows.append(
            {
                "collective": k[0],
                "comm_size": k[1],
                "chunk_limbs": k[2],
                "cerium": cer.get(k, 0),
                "simulated": sim.get(k, 0),
            }
        )
    return rows
