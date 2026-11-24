import pytest

import evaluator
import experiment
import params
import profiler


def bootstrap_totals(scheme_params):
    """(total ops, total DRAM) for one bootstrap, both in units of 1e9."""
    target = experiment.Target("bootstrap.bootstrap", 1, [scheme_params])
    _, data = experiment.run_single(target)
    _, ops, _, dram, *_ = data[0]
    return ops, dram


def test_best_params_bootstrap_cost():
    ops, dram = bootstrap_totals(params.BEST_PARAMS)
    assert ops == pytest.approx(79.240101888)
    assert dram == pytest.approx(35.4172928)


def test_algorithmic_optimizations_never_increase_cost():
    ladder = [
        params.Alg_benchmark_baseline,
        params.Alg_benchmark_mod_down_merge,
        params.Alg_benchmark_mod_down_hoist,
        params.BEST_PARAMS,
    ]
    ops, dram = zip(*(bootstrap_totals(p) for p in ladder))
    assert all(a >= b for a, b in zip(ops, ops[1:]))
    assert all(a >= b for a, b in zip(dram, dram[1:]))
    assert ops[-1] < ops[0] and dram[-1] < dram[0]


def test_memory_optimizations_reduce_dram_only():
    ops, dram = zip(*(bootstrap_totals(p) for p in params.get_mem_params()))
    assert ops == pytest.approx([ops[0]] * len(ops))
    assert all(a > b for a, b in zip(dram, dram[1:]))


@pytest.mark.parametrize(
    "name",
    [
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
    ],
)
def test_micro_benchmarks_run(name):
    p = params.BEST_PARAMS
    target = experiment.Target(f"micro_benchmarks.{name}", 1, [p.mod_raise_ctxt, p])
    _, data = experiment.run_single(target)
    assert data[0][0] == name


def test_profilers_do_not_stack_wrappers():
    for _ in range(3):
        profiler.Profiler("test")
    f, depth = evaluator.add, 0
    while hasattr(f, "__wrapped__"):
        f, depth = f.__wrapped__, depth + 1
    assert depth == 1


def test_save_csv_creates_dir_and_keeps_headers(tmp_path):
    path = tmp_path / "out" / "table.csv"
    experiment.save_csv(["fn", "total ops"], [["add", 1.5]], str(path))
    assert path.read_text().splitlines() == ["fn,total ops", "add,1.5"]
