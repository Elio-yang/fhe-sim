"""Build a workload from an operation inventory (closed-form counts, PLAN 6.3).

An inventory (JSON in simfhe/workloads/inventories/, extracted from Cerium's model
programs with file:line references) lists, per step of one block in program order,
the GPU mapping and the homomorphic operations with counts and levels. This module
turns it into events on the multi-GPU lowering. Three schemas are read (llama3_8b_block,
bert_base_layer, resnet20); their synonyms are listed where they are used.

Mapping. A step (or each of its phases) runs ``num_streams`` CeriumStreams of
``stream_size`` GPUs (both may be expressions in P, e.g. "min(P,7)", or per-P values
under ``by_P``). Streams map to aligned GPU groups: G = P // stream_size groups,
stream k on group k mod G; streams sharing a group run one after another.
stream_size "P" is one limb-split group of all GPUs. ``arith_gpus`` and
``bootstrap_gpus`` (per P) run the arithmetic on the first GPUs of the group and the
bootstraps on more (BERT at P = 8: arithmetic on 1 GPU, bootstraps on 2). Ops without
a phase tag use the step's first phase; ops with a "P" key apply only at that P;
``count_scale_by_P`` scales a step's counts (BERT's duplicated calls at P = 2, 4).

Operations (each emitted once per group as a representative inside Trace.repeat(n),
n = the group's share of the count; a stream's ops form an in-order chain):
- bootstrap: the variant's own CtS / StC structure (bootstrap_variants below), on the
  stream's bootstrap group, then mod-switched to level_out;
- ct_mult (tensor + relinearize; relin false or "lazy": tensor only), relinearize,
  rescale (levels_dropped 1 or 2);
- rotate / conjugate by key-switch style:
  - none: one key switch each ("none", "single", "vector");
  - input hoisted: groups sharing one ModUp and AllGather ("input_hoisted",
    "hoisted_input", "hoisted");
  - output aggregated: aggregation key switch over the group's giant steps
    ("output_aggregated", "aggregated_output", "rot_acc_many"; default 15).
  The group size is count / calls when calls or groups are given, else the stated
  hoisted_group / aggregated_group. keyswitch2 (variant "...2" or ks "ks2") uses
  one-limb digits;
- bsgs (baby x giant, nonzero counts, rescale_levels; weights read at
  ``pt_limb_fraction``);
- pt_mult and add: FUSED (see _fused). A plaintext multiply entry and the add entry
  right after it that accumulates it (same level, c_pt / 2 <= c_add < c_pt) form
  c_pt - c_add multiply-accumulate chains, one kernel each, as bsgs() does per giant
  step. Every product reads its own ciphertext; plaintext reads use
  ``pt_limb_fraction`` of a limb each (compressed periodic plaintexts; our assumption
  from Cerium's about 119x weight compression). Other pt_mult / add entries are one
  kernel per entry and stream doing all of their (independent) ops;
- host weights (``host_weights``; Llama streams its plaintext weights from host
  memory, PLAN 2.6): the plaintexts of every multiply-accumulate chain entry are
  copied over the host link on each GPU's copy stream before their kernels;
- receive: a cross-partition move (Cerium ReceiveInstruction, a Drm: one AllGather of
  ct0 + ct1 over the larger partition). A source partition smaller than the group
  holds all limbs on its ranks and the others pad. A move whose larger partition
  spans all P GPUs carries one stream's ciphertexts (into the stream if it leads the
  phase's ops, out of it otherwise), so it waits only for that stream and the stream
  only for its own inputs (Cerium's graph); multicast inputs and moves of a phase run
  by one all-GPU group are barriers. Smaller moves run inside the stream, over the
  aligned block that holds it.
  Receives tagged ``modeled_in`` (a bootstrap's internal EvalMod moves, which
  bootstrap() emits) are skipped;
- modswitch: free.
"""

import json
from pathlib import Path

from simfhe import poly
from simfhe.multigpu.events import Collective, Origin
from simfhe.multigpu.lowering import (
    ROTATION,
    MgCiphertext,
    agg_ks,
    bcast_ks,
    bsgs,
    relinearize,
    rescale,
    tensor,
)
from simfhe.workloads.bootstrap_cerium import bootstrap

INVENTORY_DIR = Path(__file__).resolve().parent / "inventories"
DEFAULT_LEVEL = 14
PT_LIMB_FRACTION = 1 / 119
DEFAULT_GIANT = 15
# Memory model (branch simai-scale): distinct keys of a non-hoisted rotation entry
# (rotate-and-sum steps, masks), at most this many (our assumption).
ROTATION_KEYS_PER_ENTRY = 16

OPTIONS = {
    "mac_fusion": "chain",  # "chain" | "entry"
    "pt_limb_fraction": PT_LIMB_FRACTION,
    "b35_pruned": False,  # single-output bootstraps skip the second StC output
    # Host weight streaming (C3): None = the inventory's simfhe_host_weights ("off"
    # if absent); "off"; "prefetch" (copies on the host stream ahead of use, no
    # compute dependency); "exposed" (each copy waits for its consumer's inputs).
    "host_weights": None,
    # Bytes per plaintext limb over the host link (the weights travel compressed,
    # Cerium's 119x). Separate from pt_limb_fraction (what a MAC product reads from
    # HBM), so the HBM sensitivity row does not also inflate the transfer.
    "host_pt_fraction": PT_LIMB_FRACTION,
    # Cut each stream into up to this many sequential chunks so its receives overlap
    # its other chunks' compute (see _phase); 1 = whole streams (no pipelining).
    "pipeline_chunks": 8,
    # GPU mapping (C2; see remap): "cerium" (Cerium's per-function stream tables),
    # "limb_only" (every step limb-split over all P GPUs), "task_only" (whole
    # ciphertexts per GPU).
    "mapping": "cerium",
    # Bootstrap AllReduce merge (bootstrap_cerium.MERGE_MODES): None = the
    # inventory's simfhe_allreduce_merge ("off" if absent). Cerium enables it only
    # where a benchmark sets CERIUM_CROSS_CHIP_OPTIMIZE=1 (resnet.py:828).
    "allreduce_merge": None,
    # Branch simai-scale (big encrypted LLMs, simfhe/workloads/big_llm.py): {step
    # name: factor, {op name: factor, "*": default} or a function of the op} multiplies the
    # step's op counts (receives and bootstraps included) on the same mapping, e.g.
    # a wider model's matmul with more ciphertext pairs. Counts round to integers.
    "step_scale": None,
}

HOISTED = ("input_hoisted", "hoisted_input", "hoisted")
AGGREGATED = ("output_aggregated", "aggregated_output", "rot_acc_many")


def load(name: str) -> dict:
    return json.loads((INVENTORY_DIR / f"{name}.json").read_text())


# ---------------------------------------------------------------- expressions


def _eval(expr, P):
    if isinstance(expr, (int, float)):
        return expr
    try:
        return eval(str(expr), {"__builtins__": {}}, {"P": P, "min": min, "max": max})
    except Exception:
        return None


def _int(x, default):
    if isinstance(x, (int, float)):
        return int(x)
    if isinstance(x, (list, tuple)) and x:
        return round(sum(x) / len(x))
    if isinstance(x, str):
        digits = "".join(ch if ch.isdigit() else " " for ch in x).split()
        return int(digits[0]) if digits else default
    return default


def _size(x, P, default=None):
    """A partition or stream size: "P", an expression in P, or a number."""
    if x in ("P", None):
        return P if default is None else default
    v = _eval(x, P)
    if v is None:
        v = _int(x, P if default is None else default)
    return max(1, min(int(v), P))


def count_of(op, P):
    by = op.get("count_by_P") or {}
    f = op.get("_scale", 1.0)  # step_scale (big_llm.py)
    if str(P) in by:
        return int(round(int(by[str(P)]) * f))
    c = _eval(op.get("count", 1), P)
    if c is None and by:
        c = by[min(by, key=lambda k: abs(int(k) - P))]
    return int(round((c or 0) * f))


def level_groups(op, P, default=DEFAULT_LEVEL, scale=1.0):
    """[(level, count)] for op: by_level / levels / level_out_by_count, or one level."""
    total = count_of(op, P)
    by = op.get("by_level") or op.get("levels") or op.get("level_out_by_count")
    if by:
        pairs = [(int(k), int(v)) for k, v in by.items()]
        s = sum(v for _, v in pairs)
        if s and s != total and total:
            pairs = [(lv, v * total / s) for lv, v in pairs]
    else:
        lv = op.get("level", op.get("level_out", default))
        lv = int(lv) if isinstance(lv, (int, float)) else default
        pairs = [(lv, total)]
    return [(lv, int(round(v * scale))) for lv, v in pairs if round(v * scale) > 0]


def applies(op, P):
    if "P" in op and int(op["P"]) != P:
        return False
    cond = op.get("only_if")
    return bool(_eval(cond, P)) if cond else True


# ---------------------------------------------------------------- mapping


def mapping_at(mapping: dict, P: int) -> dict:
    """The mapping with its per-P entry (by_P) merged in."""
    m = {k: v for k, v in mapping.items() if k != "by_P"}
    by = mapping.get("by_P") or {}
    if str(P) in by:
        m.update(by[str(P)])
    for k in ("stream_size", "num_streams"):
        if m.get(k) == "by_P":
            m[k] = 1
    return m


def roles(mapping: dict, P: int):
    """(stream size, arithmetic GPUs, bootstrap GPUs) per stream at P GPUs."""
    m = mapping_at(mapping, P)
    s = _size(m.get("stream_size", "P"), P)
    a = _size(m.get("arith_gpus"), P, s)
    b = _size(m.get("bootstrap_gpus"), P, s)
    return max(s, a, b), a, b


def groups_for(mapping: dict, P: int):
    """[(gpu group, streams on it)] for a mapping at P GPUs."""
    m = mapping_at(mapping, P)
    size, _, _ = roles(mapping, P)
    n = max(1, int(_eval(m.get("num_streams", 1), P) or 1))
    if size == P:
        return [(tuple(range(P)), n)]
    G = P // size
    groups = [tuple(range(g * size, (g + 1) * size)) for g in range(G)]
    per = [0] * G
    for k in range(n):
        per[k % G] += 1
    return [(g, m) for g, m in zip(groups, per) if m]


def split(count, streams_here, total_streams, first_stream):
    """This group's share of `count` spread round-robin over all streams."""
    share = 0
    for k in range(first_stream, first_stream + streams_here):
        share += count // total_streams + (1 if k < count % total_streams else 0)
    return share


# ---------------------------------------------------------------- bootstrap variants


def _bsgs_rows(obj):
    if isinstance(obj, dict):
        if "baby" in obj and "giant" in obj:
            yield obj
        else:
            for v in obj.values():
                yield from _bsgs_rows(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _bsgs_rows(v)


def _stage(row):
    nb, ng = int(row["baby"]), int(row["giant"])
    zb = row.get("nonzero_baby", row.get("baby_nonzero"))
    zg = row.get("nonzero_giant", row.get("giant_nonzero"))
    if zb is None and "baby_steps" in row:
        zb = sum(1 for x in row["baby_steps"] if x)
    if zg is None and "giant_steps" in row:
        zg = sum(1 for x in row["giant_steps"] if x)
    zb = nb - 1 if zb is None else int(zb)
    zg = ng - 1 if zg is None else int(zg)
    return (nb, ng, zb, zg)


def _structure_from(obj):
    """{cts, stc, twice_last} from the BSGS rows in obj (CtS: 2 rescale levels, StC:
    1). A repeated StC row (count 2, or two rows at one level) is cp and cp_im."""
    rows = list(_bsgs_rows(obj))

    def rl(r):
        return r.get("rescale_levels", r.get("rescale_levels_fused"))

    cts = [_stage(r) for r in rows if rl(r) == 2]
    stc, twice, prev = [], False, object()
    for r in (r for r in rows if rl(r) == 1):
        if r.get("level") is not None and r.get("level") == prev:
            twice = True
            continue
        twice = twice or int(r.get("count", 1)) == 2
        stc.append(_stage(r))
        prev = r.get("level")
    return {"cts": cts or None, "stc": stc or None, "twice_last": twice}


def bootstrap_variants(inv: dict) -> dict:
    """{variant: structure for bootstrap(structure=...)} from an inventory.

    A variant's own table (structure / internal) is used where present, else the
    inventory's per-call bootstrap_internals (resnet20), else a sibling variant of
    the same family (b35 <- b35_2; b33_2's StC <- b35_2, as its inventory states)."""
    bv = {
        k: v
        for k, v in inv.get("bootstrap_variants", {}).items()
        if isinstance(v, dict)
    }
    own = {}
    for name, v in bv.items():
        src = v.get("structure", v.get("internal"))
        own[name] = (
            _structure_from(src)
            if isinstance(src, (dict, list))
            else {"cts": None, "stc": None, "twice_last": False}
        )
        if own[name]["cts"] is None and inv.get("bootstrap_internals"):
            own[name] = _structure_from(inv["bootstrap_internals"])
    out = {}
    for name, v in bv.items():
        st = dict(own[name])
        fam = name.split("_")[0]
        sibs = [k for k in own if k != name and own[k]["stc"] and own[k]["cts"]]
        sibs.sort(key=lambda k: k.split("_")[0] != fam)
        for part in ("cts", "stc"):
            if st[part] is None:
                for k in sibs:
                    if k.split("_")[0] == fam or part == "stc":
                        st[part] = own[k][part]
                        st["twice_last"] = st["twice_last"] or own[k]["twice_last"]
                        break
        if st["cts"] is None or st["stc"] is None or not v.get("modraise_level"):
            continue
        st["modraise"] = int(v["modraise_level"])
        st["paired"] = bool(v.get("paired", False))
        st["to_ephemeral"] = True
        out[name] = st
    return out


def _variant(variants, name):
    if name in variants:
        return variants[name]
    cands = [k for k in variants if name.startswith(k)]
    return variants[max(cands, key=len)] if cands else None


# ---------------------------------------------------------------- emitters


class _Stats(dict):
    def add(self, key, n):
        self[key] = self.get(key, 0) + n


def _is_plaintext(op):
    if "plaintext" in (op.get("kind"), op.get("operand")):
        return True
    return str(op.get("note", "")).startswith(("periodic_pt", "full_pt"))


def _has_level(op):
    return any(k in op for k in ("level", "by_level", "levels"))


def mac_pairs(body, P, default=DEFAULT_LEVEL):
    """Pair plaintext multiplies with their accumulation adds.

    A matmul accumulates chains of products; its inventory lists the plaintext
    multiply entry and, right after it, the add entry that accumulates it. c_pt
    products and c_add adds at one level give c_pt - c_add chains when
    c_pt / 2 <= c_add < c_pt. Returns {(id(pt op), level): add count} and the set
    of absorbed (id(add op), level).
    """
    pairs, absorbed = {}, set()
    for i, o in enumerate(body[:-1]):
        a = body[i + 1]
        if o["op"] != "pt_mult" or not _is_plaintext(o):
            continue
        if a["op"] != "add" or not _has_level(a):
            continue
        adds = dict(level_groups(a, P, default))
        for lv, c in level_groups(o, P, default):
            ca = adds.get(lv)
            if ca and c / 2 <= ca < c and (id(a), lv) not in absorbed:
                pairs[(id(o), lv)] = ca
                absorbed.add((id(a), lv))
    return pairs, absorbed


def _weight_copies(tr, g, lv, n, deps, opts, mode):
    """Host-to-GPU copies of the plaintexts of n products on group g (each GPU its
    own limbs, compressed to host_pt_fraction). Returns {rank: copy id}."""
    if mode in (None, "off"):
        return {}
    if mode not in ("prefetch", "exposed"):
        raise ValueError(f"host_weights must be off, prefetch or exposed, not {mode!r}")
    layout = tr.layout(lv, len(g))
    f = opts["host_pt_fraction"]
    out = {}
    for r, gpu in enumerate(g):
        nbytes = n * len(layout.limbs_of(r)) * tr.cp.limb_bytes * f
        out[r] = tr.host_copy(gpu, nbytes, () if mode == "prefetch" else deps)
    return out


def _fused(tr, g, lv, kind, n, deps, opts, pt=False, n_add=None, host=None):
    """Fused elementwise work on group g: n ops of ``kind`` in as few kernels as the
    fusion rule allows. Every op reads and writes its own ciphertexts (2 polys).

    - pt_mult with ``n_add`` accumulation adds: n - n_add multiply-accumulate chains,
      one kernel each (mac_fusion "chain"; "entry": one kernel for all). Each product
      reads its ciphertext (2 polys) and its plaintext (pt_limb_fraction of a limb
      per limb); the chain writes 2 polys. As bsgs()'s pt_mac. These plaintexts are
      the weights: with ``host`` (a host_weights mode) they are copied from the host
      first (_weight_copies).
    - pt_mult alone: n independent products, rd (2 + f) and wr 2 limbs-per-limb each.
    - scalar pt_mult: rd 2, wr 2 each; add: rd 4, wr 2 each. One kernel per entry.
    """
    layout = tr.layout(lv, len(g))
    f = opts["pt_limb_fraction"] if pt else 0.0
    mac = n_add is not None
    chains = max(1, n - n_add) if mac and opts["mac_fusion"] == "chain" else 1
    per = n / chains  # ops per kernel
    if mac:
        rd_op, wr_k, name = 2 + f, 2, "pt_mac"
    elif kind == "pt_mult":
        rd_op, wr_k, name = 2 + f, 2 * per, f"fused_{kind}"
    else:
        rd_op, wr_k, name = 4, 2 * per, f"fused_{kind}"
    copies = _weight_copies(tr, g, lv, n, deps, opts, host) if mac else {}
    if mac:  # the weights: n distinct plaintexts per call (memory accounting)
        for r, gpu in enumerate(g):
            own = max(1, len(layout.limbs_of(r)))
            tr.note_const(gpu, ("weights", tr.scope_path), n * own * f, True)
    ready = {}
    a = tr.arch
    with tr.repeat(chains):
        for r, gpu in enumerate(g):
            own = max(1, len(layout.limbs_of(r)))

            def fn(own=own):
                for _ in range(2):
                    if kind == "pt_mult":
                        poly.mult(tr.ctx(own), a)
                    if kind == "add" or mac:
                        poly.add(tr.ctx(own), a)

            ready[r] = (
                tr.compute(
                    gpu,
                    name,
                    own,
                    (name, own, mac),
                    fn,
                    rd=int(round(per * rd_op * own)),
                    wr=int(round(wr_k * own)),
                    deps=tuple(deps) + ((copies[r],) if r in copies else ()),
                    op_scale=per,
                ),
            )
    return MgCiphertext(lv, g, ready)


def _move(tr, group, from_size, lv, deps, polys=2, one_way=False):
    """Cross-partition move over ``group``: one AllGather of ct0 + ct1; a source
    partition of ``from_size`` < len(group) GPUs holds the limbs, the others pad."""
    n = len(group)
    if n == 1:
        return deps
    lv = max(lv, 1)
    if from_size >= n:
        rank_limbs = tr.layout(lv, n).rank_limbs()
    else:
        lay = tr.layout(lv, from_size)
        rank_limbs = tuple(
            lay.rank_limbs()[r] if r < from_size else () for r in range(n)
        )
    return tr.comm(
        Collective.ALLGATHER,
        group,
        [rank_limbs] * polys,
        Origin.CROSS_PARTITION,
        deps=deps,
        one_way=one_way,
    )


def _ks2(op):
    return "2" in str(op.get("variant", "")) or op.get("ks") == "ks2"


def _ct(lv, g, cur):
    return MgCiphertext(lv, g, {r: cur[gpu] for r, gpu in enumerate(g)})


def _store(cur, ct):
    for r, gpu in enumerate(ct.group):
        cur[gpu] = tuple(ct.deps(r))


class _Ctx:
    def __init__(self, tr, inv, opts, stats):
        self.tr, self.opts, self.stats = tr, opts, stats
        self.P = tr.cp.P
        self.variants = bootstrap_variants(inv)
        self.host = opts["host_weights"] or inv.get("simfhe_host_weights", "off")
        self.merge = opts["allreduce_merge"] or inv.get("simfhe_allreduce_merge", "off")


def _bootstrap_op(c, op, g_arith, g_boot, cur, n, lv):
    tr, stats = c.tr, c.stats
    variant = str(op.get("variant", ""))
    st = _variant(c.variants, variant)
    if st is not None and c.opts["b35_pruned"] and not st["paired"]:
        st = dict(st, twice_last=False)
    stats.add("bootstraps", n)
    stats.add(f"bootstraps_{variant or 'default'}", n)
    with tr.repeat(n):
        deps = tuple(i for gpu in g_arith for i in cur[gpu])
        if len(g_boot) > len(g_arith):  # into the bootstrap partition and back
            deps = _move(tr, g_boot, len(g_arith), 2, deps)
        ct = MgCiphertext(3, g_boot, {r: deps for r in range(len(g_boot))})
        if st is not None:
            out = bootstrap(
                tr, ct=ct, refresh_level=lv, structure=st, allreduce_merge=c.merge
            )
        else:
            out = bootstrap(
                tr,
                ct=ct,
                refresh_level=lv,
                cts_stages=3 if variant.startswith("b33") else None,
                allreduce_merge=c.merge,
            )
        if len(g_boot) > len(g_arith):
            outs = 2 if st is not None and st["twice_last"] else 1
            deps = tuple(i for r in range(len(g_boot)) for i in out.deps(r))
            for _ in range(outs):
                deps = _move(tr, g_boot, len(g_boot), out.level, deps)
            for gpu in g_boot:
                cur[gpu] = deps
        else:
            _store(cur, out)


def _emit(c, op, g, cur, n, lv, n_add=None, calls=None):
    """Emit n copies of op on group g (arithmetic); updates cur {gpu: deps}. ``calls``
    fixes the key-switch calls of a grouped rotation entry (pipeline chunks)."""
    tr, stats, opts = c.tr, c.stats, c.opts
    kind = op["op"]
    ct = _ct(lv, g, cur)
    if kind in ("pt_mult", "add"):
        deps = tuple(i for gpu in g for i in cur[gpu])
        pt = _is_plaintext(op)
        _store(cur, _fused(tr, g, lv, kind, n, deps, opts, pt, n_add, c.host))
        return
    if kind in ("rotate", "conjugate"):
        _emit_rotations(c, op, g, cur, n, lv, calls)
        return
    with tr.repeat(n):
        if kind == "ct_mult":
            t = tensor(tr, ct, _ct(lv, g, cur))
            out = relinearize(tr, t) if op.get("relin", True) is True else t
        elif kind == "relinearize":
            out = relinearize(tr, MgCiphertext(lv, g, ct.ready, polys=3), _ks2(op))
        elif kind == "rescale":
            d = int(op.get("levels_dropped", 1))
            out = rescale(tr, MgCiphertext(max(lv, d + 1), g, ct.ready), drop=d)
        elif kind == "bsgs":
            b, gs = int(op.get("baby", 1)), int(op.get("giant", 1))
            zb = op.get(
                "baby_nonzero", op.get("rotations_input_hoisted_per_call", b - 1)
            )
            zg = op.get(
                "giant_nonzero", op.get("rotations_output_aggregated_per_call", gs - 1)
            )
            zb, zg = int(zb), max(1, int(zg))
            stats.add("rotations", n * (zb + zg))
            out = bsgs(
                tr,
                ct,
                (0,) * (b - zb) + tuple(range(1, zb + 1)),
                (0,) * max(0, gs - zg) + tuple(range(1, zg + 1)),
                int(op.get("rescale_levels", 0)),
                pt_fraction=opts["pt_limb_fraction"],
            )
        else:
            raise ValueError(f"unknown op {kind!r}")
    _store(cur, out)


def _group_size(op, P, default):
    """Rotations per hoisted / aggregated call: count / calls when the inventory
    gives the number of calls (calls, groups, groups_by_P), else the stated group."""
    by = op.get("groups_by_P") or {}
    calls = by.get(str(P)) or op.get("calls") or op.get("groups")
    calls = _eval(calls, P) if calls is not None else None
    if calls:
        return max(1.0, count_of(op, P) / calls)
    return max(1, _int(op.get("hoisted_group", op.get("aggregated_group")), default))


def _style(op):
    return (
        op.get("hoisting") or op.get("keyswitch_structure") or op.get("kind") or "none"
    )


def _grouped(op):
    """A rotation entry whose rotations share key-switch calls (hoisted / aggregated)."""
    return op["op"] == "rotate" and _style(op) in HOISTED + AGGREGATED


def _group_default(op):
    return 15 if _style(op) in HOISTED else DEFAULT_GIANT


def _chunk_calls(op, P, stream_n, K, k):
    """(rotations, calls) of a grouped rotation entry in pipeline chunk k of K, when
    the stream does stream_n of them: the stream's calls (as unchunked) are dealt to
    the chunks, so chunking never splits a hoisted or aggregated call (E4: Cerium's
    compiled K/V streams have one ReduceScatter per RotateAccumulateMany)."""
    if stream_n <= 0:
        return 0, 0
    calls = max(1, round(stream_n / _group_size(op, P, _group_default(op))))
    before = sum(split(calls, 1, K, j) for j in range(k))
    ck = split(calls, 1, K, k)
    rot = round(stream_n * (before + ck) / calls) - round(stream_n * before / calls)
    return rot, ck


def _emit_rotations(c, op, g, cur, n, lv, calls=None):
    tr, stats, P = c.tr, c.stats, c.P
    style = _style(op)
    ks2 = _ks2(op)
    key = "rotations" if op["op"] == "rotate" else "conjugates"
    ct = _ct(lv, g, cur)
    # memory accounting: the rotations of one inventory entry use their own keys
    # (identified by the entry); a non-hoisted entry emitted once under repeat()
    # stands for min(n, ROTATION_KEYS_PER_ENTRY) distinct keys (our assumption)
    tag = [("entry", tr.scope_path.split("/")[0], id(op), i) for i in range(64)]
    if op["op"] == "conjugate" or style not in HOISTED + AGGREGATED:
        stats.add(key, n)
        copies = 1 if op["op"] == "conjugate" else min(n, ROTATION_KEYS_PER_ENTRY)
        with tr.repeat(n), tr.key_steps(tag), tr.key_copies(copies):
            out = bcast_ks(tr, ct, kind=ROTATION, digit_size_one=ks2)[-1]
    else:
        hf = _group_size(op, P, _group_default(op))
        k = calls if calls else max(1, round(n / hf))
        h = max(1, round(n / k))
        stats.add(key, k * h)
        with tr.repeat(k), tr.key_steps(tag):
            if style in HOISTED:
                out = bcast_ks(tr, ct, rotations=h, digit_size_one=ks2)[-1]
            else:
                out = agg_ks(tr, ct, giant_steps=h)
    _store(cur, out)


def _receive_span(op, P):
    f = _size(op.get("from_partition_size", "P"), P)
    t = _size(op.get("to_partition_size", "P"), P)
    return f, max(f, t)


def _global_receive(c, op, cur, scale):
    """A move whose larger partition is all P GPUs: a barrier on every GPU."""
    tr, P = c.tr, c.P
    if P == 1:
        return
    f, _ = _receive_span(op, P)
    deps = _uniq(i for v in cur.values() for i in v)
    for lv, cnt in level_groups(op, P, scale=scale):
        with tr.repeat(cnt):
            deps = _move(tr, tuple(range(P)), f, lv, deps)
    for gpu in range(P):
        cur[gpu] = deps


def _uniq(ids):
    """Dependency ids without repeats (order kept), so tuples do not grow across
    phases."""
    return tuple(dict.fromkeys(ids))


def _multicast(op, P):
    """A receive whose ciphertexts each go to several destinations (one AllGather
    serves all of them)."""
    if int(op.get("destinations_per_ct", 1) or 1) > 1:
        return True
    d = (op.get("deliveries_by_P") or {}).get(str(P), op.get("deliveries"))
    d = _eval(d, P) if d is not None else None
    return d is not None and d > count_of(op, P)


def _stream_moves(c, op, deps, n, lv, g=(0,)):
    """n moves of one stream's ciphertexts (into or out of the stream on group g),
    chained in program order; returns the last id (or deps when P = 1). All-GPU
    moves (Cerium's Drm over the P-partition), or point-to-point ones (op "p2p",
    task_only mapping) between g's first GPU and the next."""
    tr, P = c.tr, c.P
    if P == 1 or n <= 0:
        return deps
    p2p = bool(op.get("p2p"))
    if p2p:
        group, f = (g[0], (g[0] + 1) % P), 1
    else:
        group, f = tuple(range(P)), _receive_span(op, P)[0]
    with tr.repeat(n):
        return tuple(_move(tr, group, f, lv, deps, one_way=p2p))


def _local_receive(c, op, g, cur, n, lv):
    """A move inside a stream, over the aligned block of its larger partition."""
    tr, P = c.tr, c.P
    f, m = _receive_span(op, P)
    start = (g[0] // m) * m
    block = tuple(range(start, min(P, start + m)))
    deps = tuple(i for gpu in block for i in cur.get(gpu, ()))
    with tr.repeat(n):
        deps = _move(tr, block, f, lv, deps)
    for gpu in block:
        cur[gpu] = deps


# ---------------------------------------------------------------- build


MAPPINGS = ("cerium", "limb_only", "task_only")


def remap(ph: dict, ops: list, P: int, mode: str):
    """A phase's mapping and ops under another GPU mapping (C2, PLAN 6.3).

    - limb_only: one stream of all P GPUs (every op limb-split, bootstraps on all
      GPUs, Cerium's multi-GPU bootstrap); the streams' work runs one after another,
      and no ciphertext changes partition, so there are no receives.
    - task_only: every stream on one GPU (whole ciphertexts). Cerium's streams keep
      their count; a phase Cerium limb-splits over all GPUs is spread over
      min(P, its widest op count) single-GPU streams (independent ciphertexts; one
      ciphertext, e.g. a ResNet-20 bootstrap, stays on one GPU). Every move of a
      ciphertext (each delivery of a multicast) becomes a point-to-point transfer
      (p2p): it keeps Cerium's dependencies (an input waits for the phase's inputs,
      an output for its stream) and is a one-way send from the stream's GPU to the
      next one (a 2-rank AllGather whose empty rank sends nothing, CommEvent.one_way).
    Our assumptions; Cerium itself only implements its own tables.
    """
    if mode not in MAPPINGS:
        raise ValueError(f"mapping must be one of {MAPPINGS}")
    m = mapping_at(ph, P)
    name = ph.get("phase")
    if mode == "limb_only":
        new = {"stream_size": "P", "num_streams": 1, "phase": name}
        return new, [o for o in ops if o["op"] != "receive"]
    s = _size(m.get("stream_size", "P"), P)
    n = max(1, int(_eval(m.get("num_streams", 1), P) or 1))
    if s >= P and n == 1:
        width = max((count_of(o, P) for o in ops if o["op"] != "receive"), default=1)
        n = max(1, min(P, width))
    new = {"stream_size": 1, "num_streams": n, "phase": name}
    out = []
    for o in ops:
        if o["op"] == "receive":
            cnt = count_of(o, P)
            if _multicast(o, P):
                d = (o.get("deliveries_by_P") or {}).get(str(P), o.get("deliveries"))
                d = _eval(d, P) if d is not None else None
                per = int(o.get("destinations_per_ct", 1) or 1)
                cnt = int(d) if d is not None else cnt * per
            o = {
                k: v
                for k, v in o.items()
                if k not in ("count_by_P", "deliveries", "deliveries_by_P")
            }
            o.update(count=cnt, p2p=True)
            o.pop("destinations_per_ct", None)
        out.append(o)
    return new, out


def _chunks_for(c, pre, post, plan, scale):
    """Pipeline chunks per stream: the most receives any stream takes or sends in
    this phase, capped at the pipeline_chunks option."""
    P = c.P
    total = sum(n for _, n in plan)
    most = 1
    for o in pre + post:
        cnt = sum(n for _, n in level_groups(o, P, scale=scale))
        per = cnt if _multicast(o, P) else -(-cnt // total)
        most = max(most, per)
    return max(1, min(int(c.opts["pipeline_chunks"]), most))


def _phase(c, ph, plan, pre, body, post, cur, scale, default_level):
    """One phase: its streams' receives and work.

    A move between the P-partition and the streams carries each stream's own
    ciphertexts, so it waits only for that stream and the stream only for its own
    inputs, as in Cerium's graph (a Drm node depends on its producer). Each stream is
    cut into K sequential chunks (pipeline_chunks): chunk k waits for its share of
    the inputs (multicast inputs: the first k+1 K-ths, shared by every stream) and
    its outputs leave as soon as it ends, so moves overlap other chunks' compute.
    Moves of a phase run by one all-GPU group, and their multicast outputs, are
    barriers. Program order interleaves the streams chunk by chunk."""
    P = c.P
    per_stream = len(plan) > 1 or plan[0][0] != tuple(range(P))
    multi_pre = [o for o in pre if per_stream and _multicast(o, P)]
    own_pre = [o for o in pre if per_stream and not _multicast(o, P)]
    own_post = [o for o in post if per_stream and not _multicast(o, P)]
    for o in pre:
        if not per_stream:
            _global_receive(c, o, cur, scale)
    K = _chunks_for(c, multi_pre + own_pre, own_post, plan, scale) if per_stream else 1
    if P == 1:
        K = 1
    pairs, absorbed = mac_pairs(body, P, default_level)
    _, n_arith, n_boot = roles(ph, P)
    total = sum(n for _, n in plan)
    first = [sum(n for _, n in plan[:i]) for i in range(len(plan))]
    snapshot = _uniq(i for v in cur.values() for i in v)

    def share(cnt, gi, k):
        return split(split(cnt, plan[gi][1], total, first[gi]), 1, K, k)

    # multicast inputs: K chained chunks, shared by every stream
    mc, deps = [], snapshot
    for k in range(K):
        for o in multi_pre:
            for lv, cnt in level_groups(o, P, default_level, scale):
                deps = _stream_moves(c, o, deps, split(cnt, 1, K, k), lv)
        mc.append(deps if deps is not snapshot else ())
    # each stream's own inputs, chunked
    own_in = []
    for gi in range(len(plan)):
        per, deps = [], snapshot
        for k in range(K):
            before = deps
            for o in own_pre:
                for lv, cnt in level_groups(o, P, default_level, scale):
                    n = share(cnt, gi, k)
                    deps = _stream_moves(c, o, deps, n, lv, plan[gi][0])
            per.append(deps if deps is not before else ())
        own_in.append(per)
    for g, _ in plan:
        base = _uniq(i for gpu in g for i in cur[gpu])
        for gpu in g:
            cur[gpu] = base
    out_ids, covered = (), set()
    for k in range(K):
        for gi, (g, _n) in enumerate(plan):
            ga, gb = g[:n_arith], g[:n_boot]
            extra = own_in[gi][k] + mc[k]
            if extra:
                for gpu in g:
                    cur[gpu] = _uniq(tuple(cur[gpu]) + extra)
            for o in body:
                for lv, cnt in level_groups(o, P, default_level, scale):
                    if (id(o), lv) in absorbed:
                        continue
                    n, calls = share(cnt, gi, k), None
                    if _grouped(o) and K > 1:
                        stream_n = split(cnt, plan[gi][1], total, first[gi])
                        n, calls = _chunk_calls(o, P, stream_n, K, k)
                    if n <= 0:
                        continue
                    if o["op"] == "receive":
                        _local_receive(c, o, g, cur, n, lv)
                    elif o["op"] == "bootstrap":
                        _bootstrap_op(c, o, ga, gb, cur, n, lv)
                    else:
                        ca = pairs.get((id(o), lv))
                        na = (
                            None if ca is None else share(int(round(ca * scale)), gi, k)
                        )
                        _emit(c, o, ga, cur, n, lv, na, calls)
        for gi, (g, _n) in enumerate(plan):  # this chunk's outputs
            end = tuple(i for gpu in g for i in cur[gpu])
            ids = end
            for o in own_post:
                for lv, cnt in level_groups(o, P, default_level, scale):
                    ids = _stream_moves(c, o, ids, share(cnt, gi, k), lv, g)
            if ids is not end:
                out_ids += ids
                if k == K - 1:  # its final state is an ancestor of these moves
                    covered.update(g)
    if out_ids:
        # a covered GPU's state is an ancestor of its output moves
        rest = (i for gpu in range(P) if gpu not in covered for i in cur[gpu])
        everything = _uniq(out_ids + tuple(rest))
        for gpu in range(P):
            cur[gpu] = everything
    for o in post:
        if o not in own_post:
            _global_receive(c, o, cur, scale)


def build(tr, inv: dict, steps=None, default_level=DEFAULT_LEVEL, **options):
    """Append one block of `inv` to tr; returns op statistics (bootstraps, rotations,
    conjugates, per-variant bootstrap counts). ``options`` override OPTIONS."""
    unknown = set(options) - set(OPTIONS)
    if unknown:
        raise ValueError(f"unknown inventory options {sorted(unknown)}")
    opts = {**OPTIONS, **options}
    stats = _Stats()
    c = _Ctx(tr, inv, opts, stats)
    P = c.P
    cur = {gpu: () for gpu in range(P)}
    for step in inv["steps"]:
        if steps is not None and step["name"] not in steps:
            continue
        scale = float((step.get("count_scale_by_P") or {}).get(str(P), 1.0))
        m = step.get("mapping", {})
        phases = m.get("phases") or [dict(m, phase=None)]
        names = [ph.get("phase") for ph in phases]
        f = (opts["step_scale"] or {}).get(step["name"])
        if f is not None:
            step = {**step, "ops": [_scaled(o, f) for o in step.get("ops", [])]}
        with tr.scope(step["name"]):
            for ph in phases:
                ops = [
                    o
                    for o in step.get("ops", [])
                    if o.get("phase", names[0]) == ph.get("phase")
                    and "modeled_in" not in o
                    and applies(o, P)
                    and o["op"] != "modswitch"
                ]
                if not ops:
                    continue
                if opts["mapping"] != "cerium":
                    ph, ops = remap(ph, ops, P, opts["mapping"])

                def is_global(o):
                    return o["op"] == "receive" and (
                        o.get("p2p") or _receive_span(o, P)[1] >= P
                    )

                first = next(
                    (i for i, o in enumerate(ops) if o["op"] != "receive"), len(ops)
                )
                pre = [o for o in ops[:first] if is_global(o)]
                rest = [o for o in ops if o not in pre]
                body = [o for o in rest if not is_global(o)]
                post = [o for o in rest if is_global(o)]
                plan = groups_for(ph, P)
                _phase(c, ph, plan, pre, body, post, cur, scale, default_level)
    return dict(stats)


def _scaled(op, f):
    """A copy of op whose counts are multiplied (count_of honors ``_scale``); f is a
    number, {op name: number, "*": default} or a function of the op."""
    if callable(f):
        k = f(op)
    elif isinstance(f, dict):
        k = f.get(op["op"], f.get("*", 1.0))
    else:
        k = f
    return {**op, "_scale": op.get("_scale", 1.0) * float(k)}


def block_builder(name: str, steps=None):
    """A suite builder for one block of inventory `name`."""

    def fn(tr, **options):
        return build(tr, load(name), steps, **options)

    fn.__name__ = f"block_{name}"
    return fn


def model_builder(name: str, blocks: int, tail: str = None):
    """A suite builder for a whole model: ``blocks`` repeats of one block (Trace.repeat;
    blocks are identical, see tests/test_transformer.py) plus the inventory's
    ``tail`` step (e.g. BERT's pooler) once."""

    def fn(tr, **options):
        inv = load(name)
        with tr.repeat(blocks):
            st = build(tr, inv, **options)
        out = {k: v * blocks for k, v in st.items()}
        if tail:
            for k, v in build(tr, {**inv, "steps": [inv[tail]]}, **options).items():
                out[k] = out.get(k, 0) + v
        return out

    fn.__name__ = f"model_{name}"
    return fn
