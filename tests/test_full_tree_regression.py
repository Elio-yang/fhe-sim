"""Guard against any change to existing single-GPU results.

Profiles every target under every preset, writes the full call trees (all depths, all
report columns) as text, and compares its SHA-256 with the value recorded when the
codebase was restructured. That baseline was verified identical to the original code.
If this fails, either a change altered existing numbers by mistake, or the change is an
intended fix: then explain it in the commit and update EXPECTED_SHA256.
"""

import hashlib

from simfhe import params, runner
from simfhe.runner import Target

EXPECTED_SHA256 = "7a6aa2604ffa45a4c01da2f8b4d3f5cf0718ea67cd41a8b5d0ba68e0414b1808"

MICRO = [
    "mod_up",
    "mod_down",
    "decomp",
    "inner_product",
    "automorph",
    "pt_add",
    "add",
    "pt_mult",
    "mult",
    "rotate",
    "hoisted_rotate",
]
LADDER_NAMES = [
    "Alg_benchmark_baseline",
    "Alg_benchmark_mod_down_merge",
    "Alg_benchmark_mod_down_hoist",
]


def _presets():
    presets = {
        "GPU": params.GPU_PARAMS,
        "LATTIGO": params.LATTIGO_PARAMS,
        "BEST": params.BEST_PARAMS,
        "HUGE": params.HUGE_PARAMS,
        "ALG_OPT": params.ALG_OPT_PARAMS,
    }
    for i, p in enumerate(params.memory_ladder()):
        presets[f"MEM{i}"] = p
    for name, p in zip(LADDER_NAMES, params.algorithm_ladder()):
        presets[name] = p
    return presets


def _targets(presets):
    for pname, p in presets.items():
        yield pname, "bootstrap.bootstrap", [p]
        yield pname, "fft.fft", [p.mod_raise_ctxt, p]
        yield pname, "eval_sine.eval_sine", [p.cts_ctxt, p]
        for m in MICRO:
            yield pname, f"micro_benchmarks.{m}", [p.mod_raise_ctxt, p]
    p = params.BEST_PARAMS
    a, m, f = p.arch_param, p.mod_raise_ctxt, p.fresh_ctxt
    yield "BEST", "poly_eval.poly_eval", [m, a, 63, 2]
    yield "BEST", "fft.fft_inner_hoisted_unrolled", [m, a, 7]
    yield "BEST", "fft.fft_inner_bsgs", [m, a, 63]
    yield "BEST", "fft.fft_inner_bsgs_hoisted", [m, a, 63, 2]
    yield "BEST", "logistic_regression.inner_product", [f, a, 256]
    yield "BEST", "logistic_regression.sigmoid_product", [f, a]
    yield "BEST", "logistic_regression.iteration", [f, a, 256]
    yield "BEST", "logistic_regression.logistic_regression", [f, a]
    yield "BEST", "logistic_regression.bootstrap_regression", [p]


def full_tree_text():
    presets = _presets()
    lines = [f"PRESET {name}: {p}" for name, p in presets.items()]
    for pname, tname, args in _targets(presets):
        _, rows = runner.run_single(Target(tname, 0, args))
        lines.append(f"### {pname} {tname}")
        lines += ["\t".join(str(x) for x in row) for row in rows]
    return "\n".join(lines) + "\n"


def test_full_call_trees_unchanged():
    digest = hashlib.sha256(full_tree_text().encode()).hexdigest()
    assert digest == EXPECTED_SHA256
