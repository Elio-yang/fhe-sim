"""Encrypted logistic-regression training (HELR-style), on the multi-GPU lowering.

A port of simfhe/workloads/logistic_regression.py (Nesterov gradient descent, as in
HELR): one bootstrap, then ``n_iter`` iterations on the refreshed weights. Every
operation runs limb-split on all GPUs (there is no published multi-GPU mapping).

One iteration over a batch of ``batch`` samples with ``n_features`` features:
- per data ciphertext (batch / samples_per_ct of them): an inner product (multiply,
  rotate-and-sum over the features in 4 hoisted rounds, a puncturing plaintext
  multiply, rotate-and-sum back), then the depth-2 sigmoid approximation;
- then a rotate-and-sum over the samples of a ciphertext and the Nesterov update.
Each iteration consumes 5 levels, as in the single-GPU model.
"""

from math import ceil, log2

from simfhe.multigpu.lowering import (
    bcast_ks,
    combine,
    elementwise,
    modswitch,
    relinearize,
    rescale,
    tensor,
)
from simfhe.workloads.bootstrap_cerium import bootstrap


def _rounds(n, n_rounds=4):
    """log2(n) doublings split into n_rounds hoisted rounds (rotate_sum)."""
    depth = int(log2(n))
    res = [depth // n_rounds] * n_rounds
    for i in range(depth - sum(res)):
        res[i] += 1
    return [2**r for r in res if r > 0]


def _hmult(tr, a, b):
    return rescale(tr, relinearize(tr, tensor(tr, a, b)), drop=1)


def rotate_sum(tr, ct, n, n_rounds=4):
    """Sum n slots: each round is a hoisted group of (k - 1) rotations plus adds."""
    for k in _rounds(n, n_rounds):
        rots = bcast_ks(tr, ct, rotations=k - 1) if k > 1 else []
        acc = ct
        for r in rots:
            acc = combine(tr, acc, r)
        ct = acc
    return ct


def iteration(tr, w, n_features=196, batch=1024):
    """One iteration; consumes 5 levels (inner product 2, sigmoid 3)."""
    n_eff = 2 ** int(ceil(log2(n_features + 1)))
    samples_per_ct = tr.cp.N // (2 * n_eff)  # N/2 slots, 2 * n_eff slots per sample
    n_ct = max(1, batch // samples_per_ct)
    L = w.level
    grads = []
    for c in range(n_ct):
        with tr.scope(f"sample_ct{c}"):
            x = tr.ciphertext(L, w.group)
            # inner product <x, w> (L - 1), puncture (L - 2), replicated to all slots
            y = _hmult(tr, w, x)
            y = rotate_sum(tr, y, n_eff)
            y = rescale(tr, elementwise(tr, y, "pt_mult", mults=1), drop=1)
            y = rotate_sum(tr, y, n_eff)
            # sigmoid (a y^3 + b y + c), then times x
            sq = _hmult(tr, y, y)  # L - 3
            ay = rescale(tr, elementwise(tr, y, "pt_mult", mults=1), drop=1)  # L - 3
            y3 = _hmult(tr, sq, ay)  # L - 4
            lin = modswitch(elementwise(tr, y, "pt_mult", mults=1, adds=1), 2)
            poly = combine(tr, y3, lin)  # L - 4
            g = _hmult(tr, poly, modswitch(x, 4))  # L - 5
            grads.append(g)
    acc = grads[0]
    for g in grads[1:]:
        acc = combine(tr, acc, g)
    with tr.scope("nesterov"):
        acc = rotate_sum(tr, acc, samples_per_ct)
        # w' = w + lr * grad and the momentum update, at the gradient's level
        return elementwise(tr, acc, "pt_mult", mults=2, adds=2)


def helr(tr, n_iter=3, n_features=196, batch=1024, with_bootstrap=True):
    """One bootstrap, then n_iter training iterations (as bootstrap_regression)."""
    if with_bootstrap:
        with tr.scope("bootstrap"):
            w = bootstrap(tr)
    else:
        w = tr.ciphertext(18)
    for it in range(n_iter):
        with tr.scope(f"iter{it}"):
            w = iteration(tr, w, n_features, batch)
    return w
