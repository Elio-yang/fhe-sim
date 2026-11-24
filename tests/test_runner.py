import pytest

from experiments import benchmarks
from simfhe import evaluator, params, profiler, report, runner
from simfhe.runner import Target


def bootstrap_totals(scheme_params):
    """(total ops, total DRAM) for one bootstrap, both in units of 1e9."""
    _, data = runner.run_single(Target("bootstrap.bootstrap", 1, [scheme_params]))
    _, ops, _, dram, *_ = data[0]
    return ops, dram


def non_increasing(values):
    return all(a >= b for a, b in zip(values, values[1:]))


def test_best_params_bootstrap_cost():
    ops, dram = bootstrap_totals(params.BEST_PARAMS)
    assert ops == pytest.approx(79.240101888)
    assert dram == pytest.approx(35.4172928)


def test_algorithmic_optimizations_never_increase_cost():
    ops, dram = zip(*(bootstrap_totals(p) for p in params.algorithm_ladder()))
    assert non_increasing(ops) and non_increasing(dram)
    assert ops[-1] < ops[0] and dram[-1] < dram[0]


def test_memory_optimizations_reduce_dram_only():
    ops, dram = zip(*(bootstrap_totals(p) for p in params.memory_ladder()))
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
    target = Target(f"micro_benchmarks.{name}", 1, [p.mod_raise_ctxt, p])
    _, data = runner.run_single(target)
    assert data[0][0] == name


def test_cycle_counts_are_summed_up_the_tree():
    profile = runner.generate_profile(
        Target("bootstrap.bootstrap", 1, [params.BEST_PARAMS])
    )
    root = report.accumulate(profile.data)
    assert root.stats.arch.ntt_cyc_fm > 0
    assert root.stats.arch.auto_cyc_fm_wc > 0


def test_profilers_do_not_stack_wrappers():
    for _ in range(3):
        profiler.Profiler("test")
    f, depth = evaluator.add, 0
    while hasattr(f, "__wrapped__"):
        f, depth = f.__wrapped__, depth + 1
    assert depth == 1


def test_calls_outside_a_profile_are_not_recorded():
    prof = profiler.Profiler("test")
    evaluator.add(params.BEST_PARAMS.mod_raise_ctxt, params.BEST_ARCH_PARAMS)
    assert prof.data is None and prof.stack == []


def test_save_csv_creates_dir_and_keeps_headers(tmp_path):
    path = tmp_path / "out" / "table.csv"
    runner.save_csv(["fn", "total ops"], [["add", 1.5]], str(path))
    assert path.read_text().splitlines() == ["fn,total ops", "add,1.5"]


@pytest.mark.parametrize("name", sorted(set(benchmarks.EXPERIMENTS) - {"fft-sweep"}))
def test_benchmark_experiments_run(name, tmp_path, capsys):
    benchmarks.main([name, "--out", str(tmp_path)])
    assert capsys.readouterr().out.strip()
