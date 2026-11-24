"""Named benchmark experiments.

Usage (from the repository root):

    python -m experiments.benchmarks                 # the default: alg-ladder
    python -m experiments.benchmarks low-level aux --preset gpu
    python -m experiments.benchmarks --list

Experiments that save results write CSV files to ``--out`` (default ``data/``).
Table values are in units of 1e9 (operations, or bytes of DRAM traffic).
"""

import argparse
import os
from math import ceil

import tqdm

from simfhe import params, report, runner
from simfhe.runner import Target


def algorithm_ladder(args):
    """Bootstrap cost as each algorithmic optimization is added."""
    targets = []
    for scheme_params in params.algorithm_ladder():
        print(scheme_params)
        targets.append(Target("bootstrap.bootstrap", 1, [scheme_params]))
    runner.print_table(*runner.run_multiple(targets))
    print()


def memory_ladder(args):
    """Bootstrap cost as the on-chip cache grows (GPU-like parameters)."""
    schemes = params.memory_ladder()
    for scheme_params in schemes:
        print(scheme_params)
    runner.print_table(*runner.compare_bootstrap(schemes))


def bootstrap_breakdown(args):
    """Bootstrap cost broken down three levels deep."""
    targets = [Target("bootstrap.bootstrap", 3, [args.scheme])]
    _print_and_save(targets, args, "bootstrap.csv")


def low_level(args):
    """Basic ciphertext operations at the modulus-raised level."""
    names = ["pt_add", "add", "pt_mult", "mult", "rotate", "hoisted_rotate"]
    _print_and_save(_micro_targets(names, args.scheme), args, "low_level.csv")


def aux_subroutines(args):
    """Key-switching building blocks at the modulus-raised level."""
    names = ["mod_up", "mod_down", "decomp", "inner_product", "automorph"]
    _print_and_save(_micro_targets(names, args.scheme), args, "aux_subroutine.csv")


def high_level(args):
    """Homomorphic FFT and EvalMod."""
    p = args.scheme
    targets = [
        Target("fft.fft", 2, [p.mod_raise_ctxt, p]),
        Target("eval_sine.eval_sine", 2, [p.cts_ctxt, p]),
    ]
    _print_and_save(targets, args, "high_level.csv")


def fft_variants(args):
    """The FFT inner-loop implementations side by side."""
    p = args.scheme
    ctxt, arch = p.mod_raise_ctxt, p.arch_param
    variants = [
        ("fft_inner_hoisted_unrolled", [7]),
        ("fft_inner_bsgs_hoisted", [7, 1]),
        ("fft_inner_hoisted_unrolled", [63]),
        ("fft_inner_bsgs", [63]),
        ("fft_inner_bsgs_hoisted", [63, 1]),
        ("fft_inner_bsgs_hoisted", [63, 2]),
        ("fft_inner_bsgs_hoisted", [63, 4]),
        ("fft_inner_bsgs_hoisted", [63]),
    ]
    targets = [
        Target(f"fft.{name}", 1, [ctxt, arch, *extra]) for name, extra in variants
    ]
    runner.print_table(*runner.run_multiple(targets))


def poly_eval(args):
    """Degree-63 polynomial evaluation followed by two squarings."""
    p = args.scheme
    targets = [
        Target("poly_eval.poly_eval", 1, [p.mod_raise_ctxt, p.arch_param, 63, 2])
    ]
    runner.print_table(*runner.run_multiple(targets))


def logistic_regression(args):
    """Logistic-regression training steps, with and without bootstrapping."""
    p = args.scheme
    fresh, arch = p.fresh_ctxt, p.arch_param
    targets = [
        Target("logistic_regression.inner_product", 1, [fresh, arch, 256]),
        Target("logistic_regression.sigmoid_product", 1, [fresh, arch]),
        Target("logistic_regression.iteration", 1, [fresh, arch, 256]),
        Target("logistic_regression.logistic_regression", 2, [fresh, arch]),
        Target("logistic_regression.bootstrap_regression", 1, [p]),
    ]
    runner.print_table(*runner.run_multiple(targets))


def fft_sweep(args):
    """Bootstrap cost over logN in {16, 17}, dnum in 1..6 and six FFT iteration counts.

    The iteration counts are ceil((logN - 1) / s) for s = 1..6 (how many FFT levels
    are merged per iteration). Configurations without enough fresh limbs are skipped.
    """
    logN_vals = [16, 17]
    dnum_vals = range(1, 7)
    merge_vals = range(1, 7)

    table = []
    with tqdm.tqdm(total=len(logN_vals) * len(dnum_vals) * len(merge_vals)) as pbar:
        for logN in logN_vals:
            for dnum in dnum_vals:
                for fft_iters in [int(ceil((logN - 1) / s)) for s in merge_vals]:
                    pbar.update(1)
                    scheme_params = params.SchemeParams(
                        logN=logN,
                        dnum=dnum,
                        fft_iters=fft_iters,
                        fft_style=params.FFTStyle.UNROLLED_HOISTED,
                        arch_param=params.BEST_ARCH_PARAMS,
                    )
                    try:  # raises if there are not enough fresh limbs
                        _ = scheme_params.bootstrapping_Q0_limbs
                    except ValueError:
                        continue
                    profile = runner.generate_profile(
                        Target("bootstrap.bootstrap", 1, [scheme_params])
                    )
                    tree = report.accumulate(profile.data)
                    table.append(
                        [
                            logN,
                            dnum,
                            fft_iters,
                            scheme_params.fresh_limbs,
                            report.get_attr(tree, "sw.total_ops"),
                            report.get_attr(tree, "arch.dram_total_rdwr_small"),
                        ]
                    )

    headers = ["logN", "dnum", "fft_iters", "fresh_limbs", "op_count", "total_mem"]
    runner.print_table(headers, table)
    runner.save_csv(headers, table, os.path.join(args.out, "fft.csv"))


EXPERIMENTS = {
    "alg-ladder": algorithm_ladder,
    "mem-ladder": memory_ladder,
    "bootstrap": bootstrap_breakdown,
    "low-level": low_level,
    "aux": aux_subroutines,
    "high-level": high_level,
    "fft-variants": fft_variants,
    "poly-eval": poly_eval,
    "logreg": logistic_regression,
    "fft-sweep": fft_sweep,
}


def _micro_targets(names, scheme_params):
    micro_args = [scheme_params.mod_raise_ctxt, scheme_params]
    return [Target(f"micro_benchmarks.{name}", 1, micro_args) for name in names]


def _print_and_save(targets, args, filename):
    headers, data = runner.run_multiple(targets)
    runner.print_table(headers, data)
    runner.save_csv(headers, data, os.path.join(args.out, filename))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "experiments",
        nargs="*",
        default=["alg-ladder"],
        help="experiments to run, in order (default: alg-ladder)",
    )
    parser.add_argument(
        "--preset",
        default="best",
        choices=sorted(params.PRESETS),
        help="parameter preset for experiments that take one",
    )
    parser.add_argument("--out", default="data", help="directory for CSV output")
    parser.add_argument("--list", action="store_true", help="list experiments and exit")
    args = parser.parse_args(argv)

    if args.list:
        for name, fn in EXPERIMENTS.items():
            print(f"{name:14} {fn.__doc__.splitlines()[0]}")
        return
    unknown = [name for name in args.experiments if name not in EXPERIMENTS]
    if unknown:
        parser.error(f"unknown experiment(s): {', '.join(unknown)}; see --list")

    args.scheme = params.PRESETS[args.preset]
    for name in args.experiments:
        EXPERIMENTS[name](args)


if __name__ == "__main__":
    main()
