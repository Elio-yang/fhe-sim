"""The application suite: every experiment loops over these workloads.

Tiers:
- "op": single CKKS operations (the T1 table);
- "kernel": FHE kernels (linear transform, EvalMod, bootstrap, transformer kernels);
- "app": applications (HELR training, ResNet-20, BERT-base, Llama3-8B).

``published_ms`` holds Cerium's measured times on B200 where they exist (Table 1);
they are validation points, never fitted (only the 1- and 8-GPU bootstrap is). A full
model that repeats one structurally identical block is simulated once and scaled by
``repeat`` (see the C milestone notes in docs/STATUS.md).
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

from simfhe.workloads import bootstrap_cerium, fhe_ops, helr_mg, inventory


def evalmod_op(tr, level=42, streams=None):
    """EvalMod alone (Cerium's 2 streams of P/2 GPUs), from the CTS output level."""
    cp = tr.cp
    s = cp.evalmod_streams if streams is None else streams
    with tr.scope("EvalMod"):
        return bootstrap_cerium.evalmod(tr, tr.ciphertext(level), s, merge_next=False)


@dataclass(frozen=True)
class App:
    name: str
    tier: str  # "op", "kernel" or "app"
    label: str  # short label for figures
    builder: Callable
    kwargs: Dict = field(default_factory=dict)
    published_ms: Optional[Dict[int, float]] = None  # Cerium B200, P -> ms
    repeat: int = 1  # the full model is `repeat` copies of this trace
    note: str = ""


SUITE: Dict[str, App] = {}


def register(app: App):
    SUITE[app.name] = app
    return app


for _a in (
    App("pt_mult", "op", "PtMult", fhe_ops.pt_mult),
    App("ct_add", "op", "Add", fhe_ops.ct_add),
    App("hmult", "op", "HMult", fhe_ops.hmult),
    App("hrot", "op", "HRot", fhe_ops.hrot),
    App(
        "hoisted_rot8", "op", "HRot x8 (hoisted)", fhe_ops.hoisted_rot, {"rotations": 8}
    ),
    App("giant_steps8", "op", "Giant steps x8", fhe_ops.giant_steps, {"giant": 8}),
    App("rescale", "op", "Rescale", fhe_ops.rescale_op, {"drop": 1}),
    App("double_rescale", "op", "DoubleRescale", fhe_ops.rescale_op, {"drop": 2}),
    App("modraise", "op", "ModRaise", fhe_ops.modraise_op),
    App("linear_transform", "kernel", "LinTrans", fhe_ops.linear_transform),
    App("evalmod", "kernel", "EvalMod", evalmod_op),
    App(
        "bootstrap",
        "kernel",
        "Bootstrap",
        bootstrap_cerium.bootstrap,
        published_ms={1: 14.5, 2: 9.9, 4: 8.2, 8: 7.5},
        note="Cerium Table 1; P = 1 and 8 are the calibration points",
    ),
    # T2 transformer kernels: single steps of the Cerium inventories, standalone
    # (inputs arrive through the step's own receives).
    App(
        "llama_matmul",
        "kernel",
        "Matmul (QKV)",
        inventory.block_builder("llama3_8b_block", ["attention_qkv"]),
        note="Llama-3-8B QKV projection: 16 x 4096 -> Q, K, V (BSGS diagonal method)",
    ),
    App(
        "llama_softmax",
        "kernel",
        "Softmax",
        inventory.block_builder("llama3_8b_block", ["attention_softmax"]),
        note="Llama-3-8B attention softmax, 8 streams, 128 bootstraps",
    ),
    App(
        "llama_rmsnorm",
        "kernel",
        "RMSNorm",
        inventory.block_builder("llama3_8b_block", ["rmsnorm_att"]),
        note="Llama-3-8B RMSNorm, 14 bootstraps (6 serial on GPU 0)",
    ),
    App(
        "llama_silu",
        "kernel",
        "SiLU",
        inventory.block_builder("llama3_8b_block", ["ffn_silu"]),
        note="Llama-3-8B SiLU gate on min(P, 7) GPUs, 28 bootstraps",
    ),
    App(
        "bert_gelu",
        "kernel",
        "GELU",
        inventory.block_builder("bert_base_layer", ["gelu"]),
        note="BERT-base GELU (sign-based), no bootstraps",
    ),
    App(
        "bert_layernorm",
        "kernel",
        "LayerNorm",
        inventory.block_builder("bert_base_layer", ["layernorm_att"]),
        note="BERT-base LayerNorm on GPU 0, 4 bootstraps",
    ),
    App(
        "llama_block",
        "app",
        "Llama-3-8B",
        inventory.block_builder("llama3_8b_block"),
        published_ms={1: 241e3, 2: 147e3, 4: 71e3, 8: 43e3},
        repeat=32,
        note="one block of the 32-block prefill (128 tokens); published = full "
        "prefill (Cerium Table 1), compared as 32 x block",
    ),
    App(
        "bert",
        "app",
        "BERT-base",
        inventory.model_builder("bert_base_layer", 12, "pooler"),
        published_ms={1: 28.3e3, 2: 19.6e3, 4: 10.8e3, 8: 8.8e3},
        note="12 identical layers (Trace.repeat) + pooler, 128 tokens; 997 "
        "bootstraps (1189 at P = 2: Cerium's 2-GPU program repeats a softmax call)",
    ),
    App(
        "resnet20",
        "app",
        "ResNet-20",
        inventory.block_builder("resnet20"),
        note="CIFAR-10 inference, 20 bootstraps; only the bootstraps use more than "
        "one GPU in Cerium's program; prediction only (no published time)",
    ),
    App(
        "helr",
        "app",
        "HELR",
        helr_mg.helr,
        note="1 bootstrap + 3 iterations, 1024 x 196; prediction only",
    ),
):
    register(_a)


def apps(tier: Optional[str] = None):
    return [a for a in SUITE.values() if tier is None or a.tier == tier]


def build_app(tr, app: str, **overrides):
    """Workload entry point for the runner: workload: {type: suite, app: <name>}."""
    a = SUITE[app]
    return a.builder(tr, **{**a.kwargs, **overrides})
