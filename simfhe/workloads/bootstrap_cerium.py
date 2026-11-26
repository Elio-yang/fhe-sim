"""Cerium's CKKS bootstrap, replayed on the multi-GPU lowering (PLAN 4.3, A6).

Follows benchmarks/bootstrap_32K/bootstrap.py in Cerium (commit 6b48704):
- ModRaise from level 2 to refreshLevel + 33 = 51, then a scalar multiply (:372-382);
- CoeffToSlot: 4 BsgsMultiplyAccumulate stages with rescaleLevels = 2, then a rescale
  (:384-404 multi-GPU; :318-336 single GPU, whose step lists differ);
- EvalMod: conjugate-and-add, a degree-30 Chebyshev evaluation and 3 double-angle steps
  (compute_homomorphic_mod_multi_gpu, :157-185, and its Chebyshev at :187-262), on
  2 streams of P/2 GPUs (CeriumStream(max(1, P//2), 2, ...), :184-186); the result
  z = z0 + z1 is summed back onto all P GPUs;
- SlotToCoeff: 3 stages with rescaleLevels = 1, then a rescale (:408-422), ending
  at level 18.

Simplifications (our assumptions):
- On one GPU Cerium evaluates EvalMod on a 2-ciphertext vector; we run the two stream
  computations one after the other on GPU 0 (the same operations).
- The plaintext multiply-accumulate of each giant step counts full (uncompressed)
  plaintexts, and the zero giant step's ct1 sum is folded into the Pmu.
- ``evalmod_streams = 1`` (a what-if, the "single stream" baseline) runs both stream
  computations one after the other on the full group, with no sub-group traffic.
- ``allreduce_merge`` selects where Cerium's AllReduce rewrite applies (Cerium turns
  the pass on for bootstrap, CERIUM_CROSS_CHIP_OPTIMIZE=1, :367):
  - "all" (default; Cerium as compiled): at all six stage boundaries, i.e. between
    CTS stages, between STC stages and at the EvalMod exit. E4 compiled
    bootstrap_32K at P = 8 (compile only) and its ll.functions hold 6 Ard per
    partition whose sizes (m = 49, 47, 45 | 22 | 21, 20) match ours exactly.
  - "cross_partition" (what-if): only at the EvalMod exit. This was our reading of
    compiler_fusion.cc (the pass skips Ags with more than one destination, :508,
    :568), which the compiled output contradicts.
  - "off": no AllReduce (CERIUM_CROSS_CHIP_OPTIMIZE unset, its default 0,
    compiler_fusion.cc:444: the BERT and Llama benchmarks).
"""

MERGE_MODES = ("off", "cross_partition", "all")

from simfhe.multigpu.lowering import (
    ROTATION,
    bcast_ks,
    bsgs,
    combine,
    elementwise,
    fused,
    horizontal_fuse,
    modraise,
    modswitch,
    receive,
    reduce,
    relinearize,
    rescale,
    tensor,
)

REFRESH_LEVEL = 18
MODRAISE_EXTRA = 33
INPUT_LEVEL = 2  # CiphertextInput("x", 56, 2), bootstrap.py:372

# (baby steps, giant steps) per stage.
CTS_MULTI = [  # bootstrap.py:387-405
    ((0, 2048, 4096, 6144), (-16384, -8192, 0, 8192)),
    ((0, 128, 256, 384), (-1920, -1408, -896, -384, 128, 640, 1152, 1664)),
    ((0, 8, 16, 24), (-120, -88, -56, -24, 8, 40, 72, 104)),
    ((0, 1, 2), (-7, -4, -1, 2, 5)),
]
CTS_SINGLE = [  # bootstrap.py:318-336
    ((0, 2048, 4096, 6144), (-16384, -8192, 0, 8192)),
    ((0, 128, 256, 384, 512, 640, 768, 896), (-1920, -896, 128, 1152)),
    ((0, 8, 16, 24, 32, 40, 48, 56), (-120, -56, 8, 72)),
    ((0, 1, 2, 3, 4), (-7, -2, 3)),
]
STC = [  # bootstrap.py:342-355 and 410-423 (the same on 1 and many GPUs)
    ((0, 1, 2, 3, 4, 5, 6, 7), (-32, -24, -16, -8, 0, 8, 16, 24)),
    ((0, 32, 64, 96, 128, 160, 192, 224), (-1024, -768, -512, -256, 0, 256, 512, 768)),
    ((0, 1024, 2048, 3072), (-16384, -12288, -8192, -4096, 0, 4096, 8192, 12288)),
]
CTS_RESCALE_LEVELS = 2
STC_RESCALE_LEVELS = 1
DOUBLE_ANGLE_STEPS = 3  # HK_r


def _dr(tr, ct):
    return rescale(tr, ct, drop=2)


def chebyshev(tr, x):
    """compute_homomorphic_mod_chebyshev_multi_gpu (bootstrap.py:187-262), degree 30."""
    cheby = {1: x}
    raw = {}
    needs_relin = {i: True for i in range(31)}
    needs_relin[1] = False
    val0 = elementwise(tr, x, "scalar_mult", mults=1)
    val1 = elementwise(tr, x, "scalar_mult", mults=1)

    def relin_dr(i):
        if needs_relin[i]:
            cheby[i] = _dr(tr, relinearize(tr, cheby[i]))
            needs_relin[i] = False

    for i in range(2, 17, 2):
        if i == 2 or i % 4 == 0:
            relin_dr(i // 2)
            product = tensor(tr, cheby[i // 2])
            cheby[i] = elementwise(tr, product, "add", adds=2)  # 2 * p - 1
        else:
            a, b = i // 2 - 1, i // 2 + 1
            relin_dr(a)
            relin_dr(b)
            c0 = modswitch(cheby[a], cheby[a].level - cheby[b].level)
            product = tensor(tr, c0, cheby[b])
            c0x = modswitch(cheby[2], cheby[2].level - product.level)
            c0x = elementwise(tr, c0x, "scalar_mult", mults=1)
            twice = elementwise(tr, product, "add", adds=1)
            cheby[i] = combine(tr, twice, c0x, "sub")  # 2 * p - T_2 * rf
        raw[i] = cheby[i]

    for i in range(2, 16, 2):
        p0 = elementwise(tr, raw[i], "scalar_mult", mults=1)
        p1 = elementwise(tr, raw[i], "scalar_mult", mults=1)
        if val0.level > raw[i].level:
            val0 = modswitch(val0, val0.level - raw[i].level)
            val1 = modswitch(val1, val1.level - raw[i].level)
        val0 = combine(tr, p0, val0)
        val1 = combine(tr, p1, val1)

    val0 = _dr(tr, relinearize(tr, val0))
    val1 = _dr(tr, relinearize(tr, val1))
    val0 = elementwise(tr, val0, "scalar_add", adds=1)
    val1 = elementwise(tr, val1, "scalar_add", adds=1)
    needs_relin[16] = True
    relin_dr(16)
    val1 = tensor(tr, cheby[16], val1)
    val1 = _dr(tr, relinearize(tr, val1))
    val0 = modswitch(val0, 2)
    return _dr(tr, combine(tr, val0, val1))


def evalmod_stream(tr, x):
    """One stream of compute_homomorphic_mod_multi_gpu (bootstrap.py:159-180)."""
    x = elementwise(tr, x, "pt_mult", mults=1)  # x * f
    with tr.key_steps([("conj",)]):  # one conjugation key (memory accounting)
        (conj,) = bcast_ks(tr, x, kind=ROTATION)  # conjugation is a key switch
    x = _dr(tr, combine(tr, conj, x))
    x = elementwise(tr, x, "scalar_add", adds=1, polys=1)  # + f1by4K
    val = chebyshev(tr, x)
    for _ in range(DOUBLE_ANGLE_STEPS):
        val = _dr(tr, relinearize(tr, tensor(tr, val)))
        val = elementwise(tr, val, "add", adds=2)  # (v + v) - 1
    return elementwise(tr, val, "pt_mult", mults=1)  # * piqx


def evalmod(tr, x, streams=2, merge_next=False):
    """EvalMod on ``streams`` (1 or 2) streams; returns z = z0 + z1 on x's group."""
    P = x.P
    if streams == 2:
        if P == 1:
            groups = [x.group, x.group]
        else:
            half = max(1, P // 2)
            groups = [x.group[:half], x.group[half:]]
        with tr.scope("receive"):
            subs = receive(tr, x, groups, per_poly=tr.cp.evalmod_receive_per_poly)
    elif streams == 1:
        subs = [x, x]
    else:
        raise ValueError("evalmod_streams must be 1 or 2")
    zs = []
    for sid, sub in enumerate(subs):
        with tr.scope(f"stream{sid}"):
            zs.append(evalmod_stream(tr, sub))
    with tr.scope("reduce"):
        return reduce(tr, zs, x.group, merge_ct1=merge_next and streams == 2 and P > 1)


def bootstrap(
    tr,
    evalmod_streams=None,
    allreduce_merge="all",
    refresh_level=None,
    ct=None,
    group=None,
    cts_stages=None,
    structure=None,
):
    """One Cerium bootstrap; returns the output ciphertext.

    By default a fresh input on all of the trace's GPUs. ``ct`` bootstraps a given
    ciphertext (first mod-switched down to level 2, as Cerium does before ModRaise);
    ``group`` runs it on a GPU sub-group (e.g. one stream of a transformer function).
    ``refresh_level`` sets the output level (ModRaise to refresh_level + 33, or + 31
    with ``cts_stages`` = 3 as in Cerium's b33_2 variant: one CTS stage, 2 levels, less).
    Phases are scoped ModRaise, CTS (CTS.1-4), EvalMod (receive, stream0/1, reduce)
    and STC (STC.1-3).

    ``structure`` replays a transformer / CNN bootstrap variant instead (Cerium's
    b35, b35_2, b33 in the llama, bert and resnet20 benchmarks; see
    simfhe/workloads/inventory.py:bootstrap_variants): a dict with
    - "modraise": the ModRaise level (49 for b35, 52 for b33);
    - "cts", "stc": [(baby, giant, nonzero baby, nonzero giant)] per BSGS stage;
    - "twice_last": the last StC stage runs twice from the same input (cp and cp_im,
      the second output of a paired bootstrap, computed even when it is dropped);
    - "to_ephemeral": a keyswitch2 to the sparse ephemeral key at level 2.
    It ends with z + conj(z) per output and a rescale; the output is then
    mod-switched down to ``refresh_level`` if that is lower.
    """
    cp = tr.cp
    if ct is not None:
        group = ct.group
    group = tuple(range(cp.P)) if group is None else tuple(group)
    P = len(group)
    streams = cp.evalmod_streams if evalmod_streams is None else evalmod_streams
    refresh = REFRESH_LEVEL if refresh_level is None else refresh_level
    if structure is not None:
        return _bootstrap_structure(
            tr, structure, group, streams, ct, refresh_level, allreduce_merge
        )
    stages_all = CTS_SINGLE if P == 1 else CTS_MULTI
    n_cts = len(stages_all) if cts_stages is None else int(cts_stages)
    top = refresh + MODRAISE_EXTRA - CTS_RESCALE_LEVELS * (len(stages_all) - n_cts)
    if allreduce_merge is True or allreduce_merge is False:  # legacy booleans
        allreduce_merge = "all" if allreduce_merge else "off"
    if allreduce_merge not in MERGE_MODES:
        raise ValueError(f"allreduce_merge must be one of {MERGE_MODES}")
    merge_ks = allreduce_merge == "all" and P > 1
    merge_exit = allreduce_merge in ("cross_partition", "all") and P > 1

    if ct is None:
        ct = tr.ciphertext(INPUT_LEVEL, group)
    elif ct.level > INPUT_LEVEL:
        ct = modswitch(ct, ct.level - INPUT_LEVEL)
    start = len(tr.events)
    with tr.scope("ModRaise"):
        if cp.bootstrap_to_ephemeral:  # x.toEphemeral(), bootstrap.py:376
            with tr.key_steps([("ephemeral",)]):
                (ct,) = bcast_ks(tr, ct, kind=ROTATION, digit_size_one=True)
        ct = modraise(tr, ct, top)
        ct = elementwise(tr, ct, "scalar_mult", mults=1)  # x * sf
    stages = stages_all[:n_cts]
    with tr.scope("CTS"):
        for k, (bs, gs) in enumerate(stages):
            with tr.scope(f"CTS.{k + 1}"):
                last = k == len(stages) - 1
                ct = bsgs(tr, ct, bs, gs, CTS_RESCALE_LEVELS, merge_ks and not last)
        ct = rescale(tr, ct, drop=1)
    with tr.scope("EvalMod"):
        z = evalmod(tr, ct, streams, merge_next=merge_exit)
    with tr.scope("STC"):
        for k, (bs, gs) in enumerate(STC):
            with tr.scope(f"STC.{k + 1}"):
                last = k == len(STC) - 1
                z = bsgs(tr, z, bs, gs, STC_RESCALE_LEVELS, merge_ks and not last)
        z = rescale(tr, z, drop=1)
    if cp.bootstrap_horizontal_fusion:
        z = fused(z, horizontal_fuse(tr, start))
    return z


def _steps(n, nonzero):
    """A step list with ``n`` entries of which ``nonzero`` are rotations."""
    zeros = max(0, n - nonzero)
    return (0,) * zeros + tuple(range(1, nonzero + 1))


def _bootstrap_structure(tr, st, group, streams, ct, refresh_level, allreduce_merge):
    """A bootstrap variant given by its BSGS stage table (see bootstrap())."""
    P = len(group)
    if allreduce_merge not in MERGE_MODES:
        raise ValueError(f"allreduce_merge must be one of {MERGE_MODES}")
    merge_ks = allreduce_merge == "all" and P > 1
    merge_exit = allreduce_merge in ("cross_partition", "all") and P > 1
    if ct is None:
        ct = tr.ciphertext(INPUT_LEVEL, group)
    elif ct.level > INPUT_LEVEL:
        ct = modswitch(ct, ct.level - INPUT_LEVEL)
    start = len(tr.events)
    with tr.scope("ModRaise"):
        if st.get("to_ephemeral", True):
            with tr.key_steps([("ephemeral",)]):
                (ct,) = bcast_ks(tr, ct, kind=ROTATION, digit_size_one=True)
        ct = modraise(tr, ct, int(st["modraise"]))
        ct = elementwise(tr, ct, "scalar_mult", mults=1)
    with tr.scope("CTS"):
        cts = list(st["cts"])
        for k, (nb, ng, zb, zg) in enumerate(cts):
            with tr.scope(f"CTS.{k + 1}"):
                more = merge_ks and k < len(cts) - 1
                ct = bsgs(
                    tr, ct, _steps(nb, zb), _steps(ng, zg), CTS_RESCALE_LEVELS, more
                )
        ct = rescale(tr, ct, drop=1)
    with tr.scope("EvalMod"):
        z = evalmod(tr, ct, streams, merge_next=merge_exit)
    outs = []
    with tr.scope("STC"):
        stc = list(st["stc"])
        for k, (nb, ng, zb, zg) in enumerate(stc):
            with tr.scope(f"STC.{k + 1}"):
                last = k == len(stc) - 1
                if last and st.get("twice_last"):
                    outs.append(bsgs(tr, z, _steps(nb, zb), _steps(ng, zg), 1))
                more = merge_ks and not last
                z = bsgs(
                    tr, z, _steps(nb, zb), _steps(ng, zg), STC_RESCALE_LEVELS, more
                )
        outs.insert(0, z)
        done = []
        for o in outs:
            with tr.key_steps([("conj",)]):
                (conj,) = bcast_ks(tr, o, kind=ROTATION)
            done.append(rescale(tr, combine(tr, conj, o), drop=1))
    z = done[0]
    if tr.cp.bootstrap_horizontal_fusion:
        z = fused(z, horizontal_fuse(tr, start))
    if refresh_level is not None and z.level > refresh_level:
        z = modswitch(z, z.level - refresh_level)
    return z
