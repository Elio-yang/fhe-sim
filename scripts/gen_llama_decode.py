"""Generate simfhe/workloads/inventories/llama3_8b_decode.json: a WHAT-IF inventory of
one Llama-3-8B decoder layer generating ONE token with an encrypted KV cache.

Cerium has no decode program (its Discussion names an encrypted KV cache as future
work), so every count here is derived from the prefill inventory
(llama3_8b_block.json, extracted from Cerium's code) under the assumptions listed in
the output's "assumptions" field. Run:

    python scripts/gen_llama_decode.py
"""

import copy
import json
from pathlib import Path

INV = Path(__file__).resolve().parent.parent / "simfhe/workloads/inventories"
PREFILL = json.loads((INV / "llama3_8b_block.json").read_text())
STEPS = {s["name"]: s for s in PREFILL["steps"]}
PARTITION = {"kind": "partition", "stream_size": "P", "num_streams": 1}

ASSUMPTIONS = [
    "One new token attends to T = 128 cached tokens; K and V caches stay encrypted in "
    "Cerium's prefill layout (4 + 4 ciphertexts of 128 tokens x 256 columns).",
    "The token's 4096-dim activation is packed in ONE ciphertext (32768 slots, 8 "
    "copies); FFN activations (14336 values) also fit in one.",
    "Projections are GEMVs by the diagonal method with BSGS on 4096 x 4096 blocks: "
    "64 baby x 64 giant per block; QKV (4096 -> 6144) is 64 x 96, FFN up / gate "
    "(4096 -> 14336) 64 x 224 each, FFN down (14336 -> 4096) 64 x 224. Weights are "
    "read as compressed plaintexts (inventory pt_limb_fraction) and are resident: 16 "
    "GB of fp16 weights for the model fit in HBM and are encoded on the GPU, so no "
    "host streaming (unlike prefill).",
    "q.K^T: q is replicated over the 128 token rows (7 rotate-adds), multiplied with "
    "the 16 GQA-expanded K products (16 ct x ct), reduced over 128 dims (7 rotate-adds "
    "each) and packed into one score ciphertext (16 masks, 15 rotations). scores.V "
    "mirrors it (16 ct x ct, 7 rotate-adds each, 15 rotations to pack).",
    "Softmax runs on the one score ciphertext: the prefill softmax ops scaled by 1/16 "
    "(it handled 16 score ciphertexts), with its 8 bootstraps per ciphertext as single "
    "b35 bootstraps (nothing to pair).",
    "RMSNorm: prefill phase A for one ciphertext (1 b35 bootstrap, its square) and "
    "phase C as is (the inverse square root on one ciphertext, 6 bootstraps), with the "
    "16 output products reduced to 1.",
    "SiLU on one ciphertext: the prefill SiLU ops scaled by 1/56 (it handled 56 "
    "ciphertexts), with one b33_2-structured bootstrap.",
    "Every step is limb-split over all P GPUs (one token leaves no stream "
    "parallelism), so there are no cross-partition receives.",
]


def scaled(op, f, min_one=True):
    o = {k: v for k, v in copy.deepcopy(op).items() if k not in ("phase", "count_by_P")}
    if isinstance(o.get("count"), str):
        o["count"] = 16
    c = o.get("count", 1)
    n = c * f
    o["count"] = max(1, round(n)) if (min_one and n > 0) else round(n)
    for key in ("by_level", "level_out_by_count"):
        if key in o:
            o[key] = {k: max(1, round(v * f)) for k, v in o[key].items()}
            o["count"] = sum(o[key].values())
    return o


def bsgs(baby, giant, level, rescale=2, count=1):
    return {
        "op": "bsgs",
        "count": count,
        "baby": baby,
        "giant": giant,
        "baby_nonzero": baby - 1,
        "giant_nonzero": giant - 1,
        "level": level,
        "rescale_levels": rescale,
    }


def rmsnorm(name):
    ops = [
        {
            "op": "bootstrap",
            "variant": "b35",
            "count": 1,
            "level_in": 2,
            "level_out": 16,
        },
        {"op": "pt_mult", "kind": "scalar", "count": 1, "level": 16},
        {"op": "ct_mult", "count": 1, "level": 16, "relin": True},
        {"op": "relinearize", "count": 1, "level": 16},
    ]
    for o in STEPS["rmsnorm_att"]["ops"]:
        if o.get("phase") != "C" or o["op"] in ("receive", "modswitch"):
            continue
        o = {k: v for k, v in o.items() if k != "phase"}
        if o.get("count") == 16:  # the 16 per-ciphertext output products -> 1
            o["count"] = 1
        ops.append(o)
    return {"name": name, "mapping": PARTITION, "ops": ops}


def softmax():
    ops = []
    for o in STEPS["attention_softmax"]["ops"]:
        if o["op"] in ("receive", "modswitch"):
            continue
        if o["op"] == "bootstrap":
            s = scaled(o, 1 / 16)
            s["variant"] = "b35"
            ops.append(s)
            continue
        if o["op"] == "add" and o.get("level") == 2:
            continue  # packing adds of paired bootstraps
        ops.append(scaled(o, 1 / 16))
    return {"name": "attention_softmax", "mapping": PARTITION, "ops": ops}


def silu():
    ops = []
    for o in STEPS["ffn_silu"]["ops"]:
        if o["op"] in ("receive", "modswitch"):
            continue
        if o["op"] == "bootstrap":
            ops.append(
                {
                    "op": "bootstrap",
                    "variant": "b33_2",
                    "count": 1,
                    "level_in": 2,
                    "level_out": 21,
                }
            )
            continue
        if o["op"] == "add" and o.get("level") == 2:
            continue
        ops.append(scaled(o, 1 / 56))
    return {"name": "ffn_silu", "mapping": PARTITION, "ops": ops}


def main():
    steps = [
        rmsnorm("rmsnorm_att"),
        {
            "name": "attention_qkv",
            "mapping": PARTITION,
            "ops": [
                bsgs(64, 96, 13),
                {"op": "pt_mult", "kind": "plaintext", "count": 18, "level": 11},
                {
                    "op": "rotate",
                    "hoisting": "output_aggregated",
                    "count": 16,
                    "level": 11,
                    "hoisted_group": 8,
                },
                {"op": "conjugate", "count": 2, "level": 11},
                {"op": "add", "count": 2, "level": 11},
                {"op": "rescale", "levels_dropped": 1, "count": 3, "level": 11},
            ],
        },
        {
            "name": "attention_qk",
            "mapping": PARTITION,
            "ops": [
                {"op": "rotate", "hoisting": "none", "count": 7, "level": 9},
                {"op": "add", "count": 7, "level": 9},
                {"op": "ct_mult", "count": 16, "level": 9, "relin": True},
                {"op": "relinearize", "count": 16, "level": 9},
                {"op": "rotate", "hoisting": "none", "count": 112, "level": 9},
                {"op": "add", "count": 112, "level": 9},
                {"op": "pt_mult", "kind": "plaintext", "count": 16, "level": 9},
                {
                    "op": "rotate",
                    "hoisting": "output_aggregated",
                    "count": 15,
                    "level": 8,
                    "hoisted_group": 15,
                },
                {"op": "rescale", "levels_dropped": 1, "count": 2, "level": 8},
            ],
        },
        softmax(),
        {
            "name": "attention_sv",
            "mapping": PARTITION,
            "ops": [
                {"op": "rotate", "hoisting": "none", "count": 7, "level": 9},
                {"op": "add", "count": 7, "level": 9},
                {"op": "ct_mult", "count": 16, "level": 9, "relin": True},
                {"op": "relinearize", "count": 16, "level": 9},
                {"op": "rotate", "hoisting": "none", "count": 112, "level": 8},
                {"op": "add", "count": 112, "level": 8},
                {"op": "pt_mult", "kind": "plaintext", "count": 16, "level": 8},
                {
                    "op": "rotate",
                    "hoisting": "output_aggregated",
                    "count": 15,
                    "level": 7,
                    "hoisted_group": 15,
                },
                {"op": "rescale", "levels_dropped": 1, "count": 2, "level": 7},
            ],
        },
        {"name": "attention_o", "mapping": PARTITION, "ops": [bsgs(64, 64, 6)]},
        {
            "name": "residual_att",
            "mapping": PARTITION,
            "ops": [{"op": "add", "count": 1, "level": 2}],
        },
        rmsnorm("rmsnorm_ffn"),
        {
            "name": "ffn_vw",
            "mapping": PARTITION,
            "ops": [bsgs(64, 224, 12), bsgs(64, 224, 6)],
        },
        silu(),
        {"name": "ffn_o", "mapping": PARTITION, "ops": [bsgs(64, 224, 6)]},
        {
            "name": "residual_ffn",
            "mapping": PARTITION,
            "ops": [{"op": "add", "count": 1, "level": 2}],
        },
    ]
    out = {
        "model": "Llama-3-8B decoder layer, ONE generated token (what-if)",
        "what_if": True,
        "derived_from": "llama3_8b_block.json (Cerium 6b48704 prefill inventory)",
        "generator": "scripts/gen_llama_decode.py",
        "assumptions": ASSUMPTIONS,
        "bootstrap_variants": PREFILL["bootstrap_variants"],
        "steps": steps,
        "simfhe_host_weights": "off",
        "simfhe_allreduce_merge": "off",  # as the prefill (Llama never sets it)
        "license_note": PREFILL.get("license_note", ""),
    }
    path = INV / "llama3_8b_decode.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    boots = sum(o["count"] for s in steps for o in s["ops"] if o["op"] == "bootstrap")
    print(f"wrote {path}: {len(steps)} steps, {boots} bootstraps per layer")


if __name__ == "__main__":
    main()
