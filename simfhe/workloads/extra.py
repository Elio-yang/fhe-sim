"""Workloads beyond Cerium's benchmarks: more diverse kernels and applications.

Each is marked by ``kind`` in the suite (simfhe/workloads/suite.py):
- "cerium": a step of a Cerium-derived inventory, run standalone (GEMM ct x pt and
  ct x ct from BERT-base);
- "extrapolation": built from Cerium's code paths with sizes of our choosing (GEMV,
  encrypted statistics, GPT-2 small from the BERT-base layer);
- "what-if": a program Cerium does not have (Llama-3-8B decode with an encrypted KV
  cache, scripts/gen_llama_decode.py);
- "non-FHE": SimplePIR (Henzinger et al., USENIX Security 2023), a lattice-based PIR
  whose server work is a plain matrix-vector product mod 2^32.

Every assumption is an argument with a default.
"""

import copy
from math import ceil, isqrt, log2

from simfhe.multigpu.events import Collective, CommEvent, ComputeEvent, Origin
from simfhe.multigpu.lowering import (
    ROTATION,
    bcast_ks,
    bsgs,
    combine,
    elementwise,
    relinearize,
    rescale,
    tensor,
)
from simfhe.workloads import inventory

# -- GEMV ---------------------------------------------------------------------------


def gemv(tr, d=4096, level=13, rescale_levels=2, pt_fraction=None):
    """Encrypted vector times a plaintext d x d matrix (diagonal method with BSGS): the
    vector fills one ciphertext (d <= N/2 slots, replicated), baby steps 0..b-1 and
    giant steps 0, b, 2b, .. with b = sqrt(d). The d diagonals are read as compressed
    plaintexts (inventory.PT_LIMB_FRACTION, Cerium's encoded weights) unless
    ``pt_fraction`` says otherwise."""
    b = 1 << ceil(log2(isqrt(d)))
    g = ceil(d / b)
    pf = inventory.PT_LIMB_FRACTION if pt_fraction is None else pt_fraction
    with tr.scope("gemv"):
        return bsgs(
            tr,
            tr.ciphertext(level),
            tuple(range(b)),
            tuple(range(0, g * b, b)),
            rescale_levels,
            pt_fraction=pf,
        )


# -- encrypted statistics -----------------------------------------------------------


def enc_stats(tr, n_cts=64, level=12, slots=1 << 15):
    """Mean and variance of n_cts x slots encrypted values: sum and sum of squares
    over the ciphertexts (adds; one HMult + rescale per ciphertext), then
    rotate-and-sum over the slots (log2(slots) rotations each, serial), the mean
    (scalar multiply) and var = E[x^2] - E[x]^2 (one HMult)."""
    x = tr.ciphertext(level)
    with tr.scope("stats"):
        with tr.scope("squares"), tr.repeat(n_cts):
            sq = rescale(tr, relinearize(tr, tensor(tr, x)), drop=1)
        with tr.scope("sums"), tr.repeat(max(1, n_cts - 1)):
            s1 = combine(tr, x, x)
            s2 = combine(tr, sq, sq)
        outs = []
        for name, s in (("sum", s1), ("sum_sq", s2)):
            with tr.scope(f"rotate_sum_{name}"):
                for _ in range(int(log2(slots))):
                    (r,) = bcast_ks(tr, s, kind=ROTATION)
                    s = combine(tr, s, r)
            outs.append(elementwise(tr, s, "scalar_mult", mults=1))  # / count
        mean, mean_sq = outs
        with tr.scope("variance"):
            m2 = rescale(tr, relinearize(tr, tensor(tr, mean)), drop=1)
            lv = min(m2.level, mean_sq.level)
            from simfhe.multigpu.lowering import modswitch

            a = (
                modswitch(mean_sq, mean_sq.level - lv)
                if mean_sq.level > lv
                else mean_sq
            )
            b = modswitch(m2, m2.level - lv) if m2.level > lv else m2
            return combine(tr, a, b, "sub")


# -- GPT-2 small (from the BERT-base layer) -------------------------------------------


def _scaled_step(step, f, name):
    """A copy of an inventory step with every operation count scaled by f."""
    s = copy.deepcopy(step)
    s["name"] = name
    for o in s["ops"]:
        if isinstance(o.get("count"), (int, float)):
            o["count"] = max(1, round(o["count"] * f))
        for key in ("count_by_P", "by_level", "level_out_by_count", "deliveries_by_P"):
            if isinstance(o.get(key), dict):
                o[key] = {k: max(1, round(v * f)) for k, v in o[key].items()}
        if isinstance(o.get("count"), (int, float)) and isinstance(
            o.get("by_level"), dict
        ):
            o["count"] = sum(o["by_level"].values())
    return s


def gpt2_small(tr, layers=12, vocab=50257, ffn=3072, **options):
    """GPT-2 small (124M) prefill of 128 tokens, extrapolated from Cerium's BERT-base
    layer: the same width (768), heads (12), FFN (3072) and layer count, so a GPT-2
    block is a BERT layer (the causal mask is one plaintext multiply per score
    ciphertext, negligible next to the softmax), plus a final LayerNorm and the LM
    head (768 -> 50257, the FFN-up projection scaled by vocab / ffn)."""
    inv = inventory.load("bert_base_layer")
    steps = {s["name"]: s for s in inv["steps"]}
    with tr.repeat(layers):
        st = inventory.build(tr, inv, **options)
    out = {k: v * layers for k, v in st.items()}
    tail = [
        _scaled_step(steps["layernorm_ffn"], 1.0, "ln_f"),
        _scaled_step(steps["ffn_up"], vocab / ffn, "lm_head"),
    ]
    for k, v in inventory.build(tr, {**inv, "steps": tail}, **options).items():
        out[k] = out.get(k, 0) + v
    return out


# -- SimplePIR (non-FHE) ---------------------------------------------------------------


def simplepir(tr, db_gib=1.0, batch=1, entry_bytes=1, int_op_fraction=0.25):
    """SimplePIR's online server step (Henzinger et al. 2023): answer = D . q mod 2^32
    for a sqrt(N) x sqrt(N) database D of ``entry_bytes`` entries and ``batch``
    queries. The rows of D are split over the P GPUs: every GPU gets the queries
    from the host (sqrt(N) x 4 bytes each), multiplies its block (memory-bound: D is
    read once per batch) and the answer slices are AllGathered (sqrt(N) x 4 bytes per
    query). A 32-bit multiply-add counts as ``int_op_fraction`` of a modular
    operation of the GPU model (our assumption)."""
    P = tr.cp.P
    entries = db_gib * (1 << 30) / entry_bytes
    side = isqrt(int(entries))
    rows = ceil(side / P)
    q_bytes = side * 4 * batch
    with tr.scope("simplepir"):
        done = []
        for g in range(P):
            h = tr.host_copy(g, q_bytes)
            macs = rows * side * batch
            ev = ComputeEvent(
                id=tr.new_id(),
                gpu=g,
                kind="pir_matvec",
                limbs=0,
                mults=macs * int_op_fraction,
                adds=macs * int_op_fraction,
                dram_bytes=rows * side * entry_bytes + q_bytes + rows * 4 * batch,
                deps=(h,),
                scope=tr.scope_path,
            )
            tr.events.append(ev)
            done.append(ev.id)
        if P > 1:
            per_rank = rows * 4 * batch
            rl = [list(range(r, r + 1)) for r in range(P)]
            (ev,) = CommEvent.from_rank_limbs(
                tr.new_id(),
                tuple(range(P)),
                Collective.ALLGATHER,
                [rl],
                per_rank,
                Origin.CROSS_PARTITION,
                fusion=True,
                deps=tuple(done),
                scope=tr.scope_path + "/answer",
            )
            tr.events.append(ev)
    return {"side": side, "query_bytes": q_bytes, "answer_bytes": side * 4 * batch}
