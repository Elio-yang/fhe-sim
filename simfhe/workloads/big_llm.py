"""Encrypted big LLMs on many servers (branch simai-scale; WHAT-IF).

Ground truth: Cerium's Llama-3-8B prefill block (inventories/llama3_8b_block.json, read
from Cerium's source at 6b48704; 128 tokens; ciphertext = 128 tokens x 256 columns).
Cerium has no larger model. Wider models are what-ifs: the same block program and GPU
mapping with op counts scaled by the ciphertext counts each op touches
(``step_scale``, applied through inventory.build's step_scale option). With
a = d_model / 4096, f = d_ffn / 14336 and h = query heads / 32 (8 KV heads, head
dim 128 in all three models):

- RMSNorm: the per-ciphertext phases (A: paired bootstraps and squares; B: the
  gather; D: the hand-off) and the final 16-ciphertext product of phase C scale by a;
  the inverse square root of the one mean ciphertext (rest of phase C) does not;
- QKV: Q's multiply-accumulates (input x output ciphertext pairs) by a^2, the
  rest of Q (hoisted input rotations, per-output aggregation, RoPE, rescales,
  receives) by a; K / V (4 output ciphertexts, 8 KV heads): multiply-accumulates
  and input rotations / receives by a, per-output work unchanged;
- QK^T, softmax, SV: by h (score ciphertexts per head pair);
- attention O: multiply-accumulates by a^2, everything else by a;
- FFN up / gate: multiply-accumulates by a f, input rotations and receives by a,
  per-output work by f; SiLU by f; FFN down: multiply-accumulates by a f, input
  side (56 f receives, hoisted rotations) by f, per-output work by a;
- residuals by a.

Whole models: ``layers`` identical blocks (Trace.repeat). Pipeline parallelism over
``servers`` servers of ``gpus_per_server`` GPUs: stage s runs layers/servers blocks on
server s with Cerium's mapping for P = gpus_per_server; between stages each GPU sends
its share of the block output (16 a ciphertexts at level 2) to the same local rank of
the next server (one-way, rail-aligned). ``requests`` prompts enter back to back
(each a 128-token prefill), so up to ``servers`` are in flight.
"""

from dataclasses import dataclass, replace
from typing import Dict, List

from simfhe.multigpu.events import Collective, CommEvent, HostCopyEvent, Origin
from simfhe.multigpu.lowering import Trace
from simfhe.workloads import inventory

BLOCK = "llama3_8b_block"
# In the matmul steps of this inventory, counts this large are MAC chains (65536
# and up); every other op there is at most 1792.
BIG = 3e4


@dataclass(frozen=True)
class LlamaShape:
    name: str
    d_model: int
    d_ffn: int
    heads: int
    kv_heads: int
    layers: int

    @property
    def a(self) -> float:
        return self.d_model / 4096

    @property
    def f(self) -> float:
        return self.d_ffn / 14336

    @property
    def h(self) -> float:
        return self.heads / 32


MODELS = {
    "llama3_8b": LlamaShape("llama3_8b", 4096, 14336, 32, 8, 32),
    "llama3_70b": LlamaShape("llama3_70b", 8192, 28672, 64, 8, 80),
    "llama3_405b": LlamaShape("llama3_405b", 16384, 53248, 128, 8, 126),
}


def _big(o):
    c = o.get("count")
    return isinstance(c, (int, float)) and c >= BIG


def step_scale(m: LlamaShape) -> Dict[str, object]:
    a, f, h = m.a, m.f, m.h

    def rmsnorm(o):
        if o.get("phase") in ("A", "B", "D"):
            return a
        return a if o.get("count") == 16 else 1.0  # phase C: the final product

    def qkv(o):
        if o.get("phase") == "Q":
            return a * a if _big(o) else a
        if _big(o) or o["op"] == "receive" or isinstance(o.get("count"), str):
            return a  # K / V multiply-accumulates, input receives and rotations
        return 1.0

    def att_o(o):
        return a * a if _big(o) else a

    def ffn_vw(o):
        if _big(o):
            return a * f
        if o["op"] == "receive" or isinstance(o.get("count"), str):
            return a
        return f

    def ffn_o(o):
        if _big(o):
            return a * f
        if isinstance(o.get("count"), str) or (
            o["op"] == "receive" and o.get("count") == 56
        ):
            return f
        return a

    return {
        "rmsnorm_att": rmsnorm,
        "rmsnorm_ffn": rmsnorm,
        "attention_qkv": qkv,
        "attention_qk": h,
        "attention_softmax": h,
        "attention_sv": h,
        "attention_o": att_o,
        "residual_att": a,
        "residual_ffn": a,
        "ffn_vw": ffn_vw,
        "ffn_silu": f,
        "ffn_o": ffn_o,
    }


def block(tr, model="llama3_8b", layers=1, steps=None, **options) -> dict:
    """``layers`` blocks of ``model`` on the trace's P GPUs (one server); ``steps``
    limits the block to some of its steps (tests)."""
    m = MODELS[model]
    opts = dict(options)
    if m.name != "llama3_8b":
        opts["step_scale"] = step_scale(m)
    with tr.repeat(layers):
        st = inventory.build(tr, inventory.load(BLOCK), steps, **opts)
    return {k: v * layers for k, v in st.items()}


def _sinks(events) -> Dict[int, List[int]]:
    used = {d for e in events for d in e.deps}
    out: Dict[int, List[int]] = {}
    for e in events:
        if e.id not in used:
            for g in _on(e):
                out.setdefault(g, []).append(e.id)
    return out


def _on(e):
    return (e.gpu,) if hasattr(e, "gpu") else tuple(getattr(e, "group", ()))


def pipeline(
    cp,
    model="llama3_8b",
    servers=1,
    gpus_per_server=8,
    requests=1,
    layers=None,
    limb_bytes=None,
    **options,
):
    """(trace, info): ``requests`` prefills of ``model`` pipelined over ``servers``."""
    m = MODELS[model]
    L = layers or m.layers
    per = [L // servers + (1 if s < L % servers else 0) for s in range(servers)]
    P = gpus_per_server
    lb = limb_bytes or cp.limb_bytes
    out = Trace(cp)
    stats = {}
    stage_tr = {}
    for n in sorted(set(per)):
        t = Trace(cp)
        stats[n] = block(t, model, n, **options)
        stage_tr[n] = t
    cts = round(16 * m.a)  # block output ciphertexts, level 2
    limbs = max(1, round(cts * 2 * 2 / P))  # per GPU: its share, 2 polys x 2 limbs
    for r in range(requests):
        prev: Dict[int, tuple] = {}
        for s in range(servers):
            t = stage_tr[per[s]]
            off = s * P
            remap = {}
            copies = []
            for e in t.events:
                ne = replace(e, id=out.new_id())
                remap[e.id] = ne.id
                deps = tuple(remap[d] for d in e.deps if d in remap)
                if not e.deps and not isinstance(e, HostCopyEvent):
                    deps += tuple(i for g in _on(e) for i in prev.get(g, ()))
                ne.deps = deps
                if hasattr(ne, "group"):
                    ne.group = tuple(g + off for g in e.group)
                if hasattr(ne, "gpu"):
                    ne.gpu = e.gpu + off
                out.events.append(ne)
                copies.append(ne)
            sinks = _sinks(copies)
            prev = {}
            if s + 1 < servers:
                for i in range(P):
                    src, dst = off + i, off + P + i
                    deps = tuple(sinks.get(src, ())) or tuple(
                        x for v in sinks.values() for x in v
                    )
                    (ev,) = CommEvent.from_rank_limbs(
                        out.new_id(),
                        (src, dst),
                        Collective.ALLGATHER,
                        [[list(range(limbs)), []]],
                        lb,
                        Origin.CROSS_PARTITION,
                        fusion=True,
                        deps=deps,
                        scope=f"pp/r{r}/s{s}",
                    )
                    ev.one_way = True
                    out.events.append(ev)
                    prev[i] = (ev.id,)
    info = {
        "layers_per_stage": per,
        "block_stats": stats,
        "handoff_limbs_per_gpu": limbs,
    }
    return out, info
