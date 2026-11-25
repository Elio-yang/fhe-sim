"""Lower CKKS operations into per-GPU compute and collectives (PLAN Section 4.3).

A ``Trace`` collects the events of one workload. The lowering functions take a
``MgCiphertext`` (a ciphertext split by limb over a group of GPUs), append the
ComputeEvents each GPU runs and the CommEvents the group runs, and return the
resulting ciphertext. The kernel sequence follows Cerium's compiler (commit 6b48704):

- broadcast key switch: CeriumCompiler::keyswitch_ciphertext_impl
  (compiler/backend/compiler_keyswitch.cc:253-432);
- aggregation key switch: bsgs_giantstep_accumulate_keyswitch_iterations
  (compiler/backend/compiler.cc:2458-2820, the "#if 1" path: ModDown, then
  ReduceScatter);
- limb sets: compiler/backend/terms.h:625-745 (Par = own limbs, Usp = all Q limbs,
  Ext = the K special limbs, which every GPU holds, PaE / ExC = ModUp targets).

Cost model of a ComputeEvent (our assumption, PLAN 4.4):
- modular multiplications and additions come from SimFHE's own primitives
  (``poly.ntt``, ``evaluator.basis_convert``, ``evaluator.mod_down``, ...), evaluated
  at the limb counts this GPU works on;
- HBM bytes follow a kernel IO model: each kernel reads its input limbs and writes its
  output limbs once, and key-multiply kernels also read their key limbs. SimFHE's own
  DRAM counters (built for its cache styles) are not used here.
- Automorphisms (0 modular ops) are placed by assumption, since Cerium's key-switch
  code has none: a plain rotation permutes its input before the key switch, a hoisted
  rotation permutes the raised digits. Only HBM bytes depend on this choice.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
from math import ceil
from typing import Dict, List, Optional, Sequence, Tuple

from simfhe import evaluator, poly, profiler, report
from simfhe import params as simfhe_params
from simfhe.multigpu.cerium_params import (
    AGGREGATION,
    BLOCKED,
    BROADCAST,
    CeriumParams,
    aggregation_digits,
    digit_split,
    special_limbs,
)
from simfhe.multigpu.events import Collective, CommEvent, ComputeEvent, Origin
from simfhe.multigpu.limbs import LimbLayout, apply_cap, cerium_limit_warnings
from simfhe.perf_counter import PerfCounter

ROTATION = "rotation"
RELIN = "relin"
KS_INPUTS = (ROTATION, RELIN)


def measure(fn) -> PerfCounter:
    """Inclusive SimFHE cost of everything ``fn()`` calls.

    Records the calls with SimFHE's call-tree profiler (``Profiler.record``, the same
    mechanism ``runner`` uses), then sums the tree.
    """
    root = profiler.Profiler("multigpu").record(fn, name="kernel")
    return report.accumulate(root).stats


@dataclass
class MgCiphertext:
    """A ciphertext split by limb over ``group``; rank r is group[r].

    ``ready[r]`` holds the ids of the events that produced rank r's part, i.e. what
    the next operation on rank r depends on.
    """

    level: int
    group: Tuple[int, ...]
    ready: Dict[int, Tuple[int, ...]] = field(default_factory=dict)

    @property
    def P(self) -> int:
        return len(self.group)

    def deps(self, rank: int) -> Tuple[int, ...]:
        return self.ready.get(rank, ())


class Trace:
    """The event graph of one workload, built by the lowering functions."""

    def __init__(self, cp: Optional[CeriumParams] = None, arch=None):
        self.cp = cp or CeriumParams()
        self.arch = arch or simfhe_params.GPU_ARCH_PARAMS
        self.events: List = []
        self.warnings: List[str] = []
        self._next_id = 0
        self._scope: List[str] = []
        self._costs: Dict = {}

    # -- bookkeeping -------------------------------------------------------------

    def new_id(self) -> int:
        self._next_id += 1
        return self._next_id - 1

    @contextmanager
    def scope(self, name: str):
        """Hierarchical label for the events created inside, e.g. "CTS.2"."""
        self._scope.append(name)
        try:
            yield
        finally:
            self._scope.pop()

    @property
    def scope_path(self) -> str:
        return "/".join(self._scope)

    @property
    def compute_events(self) -> List[ComputeEvent]:
        return [e for e in self.events if isinstance(e, ComputeEvent)]

    @property
    def comm_events(self) -> List[CommEvent]:
        return [e for e in self.events if isinstance(e, CommEvent)]

    def ciphertext(self, level: int, group: Sequence[int] = None) -> MgCiphertext:
        """A fresh input ciphertext with no dependencies."""
        group = tuple(range(self.cp.P)) if group is None else tuple(group)
        return MgCiphertext(level, group)

    def layout(self, level: int, group_size: int) -> LimbLayout:
        """Limb ownership for a ciphertext at ``level`` on ``group_size`` GPUs.

        A blocked layout keeps the block size of the top level cp.L, since limbs do
        not move when the level drops.
        """
        block = None
        if self.cp.limb_placement == BLOCKED:
            block = ceil(self.cp.L / group_size)
        return LimbLayout(level, group_size, self.cp.limb_placement, block)

    def ctx(self, limbs: int, dnum: int = 1):
        return self.cp.poly_ctxt(limbs, dnum)

    # -- events --------------------------------------------------------------------

    def compute(
        self,
        gpu: int,
        kind: str,
        limbs: int,
        cost_key: tuple,
        fn,
        rd: int,
        wr: int,
        key_rd: int = 0,
        deps: Sequence[int] = (),
        kernels: int = 1,
    ) -> int:
        """Append one ComputeEvent; ``fn`` calls the SimFHE primitives it costs.

        rd, wr and key_rd are limb counts (input, output and key limbs) for the
        kernel IO model. Costs are cached by ``cost_key``.
        """
        if cost_key not in self._costs:
            self._costs[cost_key] = measure(fn)
        c = self._costs[cost_key]
        ev = ComputeEvent(
            id=self.new_id(),
            gpu=gpu,
            kind=kind,
            limbs=limbs,
            mults=c.sw.mult,
            adds=c.sw.add,
            dram_bytes=(rd + wr + key_rd) * self.cp.limb_bytes,
            deps=tuple(deps),
            scope=self.scope_path,
            kernels=kernels,
        )
        self.events.append(ev)
        return ev.id

    def comm(
        self,
        collective: Collective,
        group: Sequence[int],
        rank_limbs: Sequence[Sequence[Sequence[int]]],
        origin: Origin,
        deps: Sequence[int] = (),
    ) -> Tuple[int, ...]:
        """Append the collective call(s) for ``rank_limbs`` (one entry per polynomial).

        Applies collective_fusion and the limb cap from the CeriumParams knobs and
        records Cerium limit warnings for the unsplit calls. Returns the ids that
        later work must depend on (the last piece of each call). A group of one GPU
        needs no collective, so ``deps`` is returned unchanged.
        """
        group = tuple(group)
        if len(group) == 1:
            return tuple(deps)
        polys = [rank_limbs] if self.cp.collective_fusion else [[p] for p in rank_limbs]
        out = []
        for chunk in polys:
            (ev,) = CommEvent.from_rank_limbs(
                self.new_id(),
                group,
                collective,
                chunk,
                self.cp.limb_bytes,
                origin,
                fusion=True,
                deps=tuple(deps),
                scope=self.scope_path,
            )
            self.warnings += cerium_limit_warnings(ev)
            pieces = apply_cap(
                ev, self.cp.max_limbs_per_collective, self.cp.cap_policy, self.new_id
            )
            self.events += pieces
            out.append(pieces[-1].id)
        return tuple(out)


# -- shared kernels ----------------------------------------------------------------


def _mod_down(tr: Trace, gpu, ext_limbs: int, out_limbs: int, polys: int, deps):
    """ModDown of `polys` polynomials from out_limbs + K to out_limbs limbs.

    Cerium: INTT of the K extension limbs, BConv K -> out_limbs, then NTT and
    subtract-divide (kg_intt, kg_bconv, kg_sud). Costed with evaluator.mod_down.
    """
    a = tr.arch

    def fn():
        for _ in range(polys):
            evaluator.mod_down(tr.ctx(out_limbs + ext_limbs), tr.ctx(out_limbs), a)

    return tr.compute(
        gpu,
        "mod_down",
        out_limbs,
        ("mod_down", out_limbs, ext_limbs, polys),
        fn,
        rd=polys * (out_limbs + ext_limbs),
        wr=polys * out_limbs,
        deps=deps,
        kernels=3,
    )


def _pmul(tr: Trace, gpu, limbs: int, polys: int, deps):
    """Fold the input's ct0 (and ct1 for relinearization) in, times P (Cerium Pmu).

    Charged over all `limbs`. For aggregation (L + K) this is an upper bound: ct0 is
    only nonzero on the GPU's own limbs.
    """
    a = tr.arch

    def fn():
        for _ in range(polys):
            poly.mult(tr.ctx(limbs), a)
            poly.add(tr.ctx(limbs), a)

    return tr.compute(
        gpu,
        "pmul",
        limbs,
        ("pmul", limbs, polys),
        fn,
        rd=2 * polys * limbs,
        wr=polys * limbs,
        deps=deps,
    )


def _key_mult(tr: Trace, gpu, digits: int, limbs: int, accumulate: bool, deps):
    """Multiply `digits` raised digits by their keys and sum them (Cerium Mad).

    Both key polynomials, over `limbs` limbs each (own + special for broadcast, all
    Q + special for aggregation). With ``accumulate`` the sum is also added into a
    running total (aggregation over giant steps).
    """
    a = tr.arch

    def fn():
        evaluator.key_switch_inner_product(
            tr.ctx(limbs, dnum=digits), tr.ctx(limbs), a, rd_in=False, key_cached=True
        )
        if accumulate:
            evaluator.add(tr.ctx(limbs), a)

    return tr.compute(
        gpu,
        "key_mult",
        limbs,
        ("key_mult", digits, limbs, accumulate),
        fn,
        rd=digits * limbs + (2 * limbs if accumulate else 0),
        wr=2 * limbs,
        key_rd=2 * digits * limbs,
        deps=deps,
        kernels=2,
    )


def _automorph(tr: Trace, gpu, limbs: int, polys: int, adds: int, deps):
    """Rotate `polys` polynomials of `limbs` limbs; `adds` polynomial additions."""
    a = tr.arch

    def fn():
        for _ in range(polys):
            poly.automorph(tr.ctx(limbs), a)
        for _ in range(adds):
            poly.add(tr.ctx(limbs), a)

    return tr.compute(
        gpu,
        "automorph",
        limbs,
        ("automorph", limbs, polys, adds),
        fn,
        rd=(polys + adds) * limbs,
        wr=polys * limbs,
        deps=deps,
    )


def _intt(tr: Trace, gpu, limbs: int, polys: int, deps):
    a = tr.arch

    def fn():
        for _ in range(polys):
            poly.intt(tr.ctx(limbs), a)

    return tr.compute(
        gpu,
        "intt",
        limbs,
        ("intt", limbs, polys),
        fn,
        rd=polys * limbs,
        wr=polys * limbs,
        deps=deps,
    )


def _mod_up(tr: Trace, gpu, digit_sizes, target_sizes, rd: int, deps):
    """ModUp: BConv each digit to its targets, then NTT the new limbs (Cerium
    kg_bconv0 + kg_ntt0). Costed with evaluator.basis_convert and poly.ntt."""
    a = tr.arch

    def fn():
        for d, t in zip(digit_sizes, target_sizes):
            evaluator.basis_convert(tr.ctx(d), tr.ctx(t), a)
            poly.ntt(tr.ctx(t), a)

    return tr.compute(
        gpu,
        "mod_up",
        sum(target_sizes),
        ("mod_up", tuple(digit_sizes), tuple(target_sizes)),
        fn,
        rd=rd,
        wr=sum(target_sizes),
        deps=deps,
        kernels=2,
    )


# -- key switching -------------------------------------------------------------------


def bcast_ks(
    tr: Trace, ct: MgCiphertext, kind: str = ROTATION, rotations: int = 1
) -> List[MgCiphertext]:
    """Broadcast key switch (rotation or relinearization) of ``ct``, PLAN 4.3.

    Per GPU: INTT of its own limbs of the input polynomial; AllGather of that
    polynomial (one CommEvent, m = ceil(L / P)); for each strided digit d, BConv d to
    (own limbs + K special limbs) minus d, and NTT; key multiply over own + K limbs;
    fold in ct0 (Pmu); ModDown of both polynomials. The K special limbs are
    computed redundantly on every GPU.

    ``rotations > 1`` is a hoisted group (baby steps): INTT, AllGather and ModUp run
    once, then every rotation permutes the raised digits and does its own key
    multiply, Pmu and ModDown. Returns one ciphertext per rotation.
    """
    if kind not in KS_INPUTS:
        raise ValueError(f"kind must be one of {KS_INPUTS}")
    if kind == RELIN and rotations != 1:
        raise ValueError("hoisting applies to rotations only")
    cp, L, P = tr.cp, ct.level, ct.P
    K = special_limbs(BROADCAST, L, cp.P, P)
    digits = digit_split(BROADCAST, L, cp.P, P)
    layout = tr.layout(L, P)
    own = [set(layout.limbs_of(r)) for r in range(P)]
    # Relinearization folds in ct0 and ct1, a rotation only ct0 (compiler_keyswitch.cc
    # pmul_instr operands).
    pmul_polys = 2 if kind == RELIN else 1
    hoisted = rotations > 1

    with tr.scope("bcast_ks"):
        pre = {}
        for r, g in enumerate(ct.group):
            deps = ct.deps(r)
            if kind == ROTATION and not hoisted:
                deps = (_automorph(tr, g, len(own[r]), 2, 0, deps),)
            pre[r] = (_intt(tr, g, len(own[r]), 1, deps),)
        gathered = tr.comm(
            Collective.ALLGATHER,
            ct.group,
            [layout.rank_limbs()],
            Origin.BCAST_KS,
            deps=[i for r in range(P) for i in pre[r]],
        )
        raised = {}
        for r, g in enumerate(ct.group):
            deps = gathered if P > 1 else pre[r]
            sizes = [len(d) for d in digits]
            targets = [len(own[r] - set(d)) + K for d in digits]
            raised[r] = (_mod_up(tr, g, sizes, targets, rd=L, deps=deps),)

        outs = []
        for _ in range(rotations):
            ready = {}
            for r, g in enumerate(ct.group):
                ext = len(own[r]) + K
                deps = raised[r]
                if hoisted:
                    # Permute the raised digits (the input's ct0 is permuted too, at
                    # 0 modular ops; its HBM bytes are not counted here).
                    deps = (_automorph(tr, g, ext, len(digits), 0, deps),)
                deps = (_key_mult(tr, g, len(digits), ext, False, deps),)
                deps = (_pmul(tr, g, ext, pmul_polys, deps),)
                ready[r] = (_mod_down(tr, g, K, len(own[r]), 2, deps),)
            outs.append(MgCiphertext(L, ct.group, ready))
    return outs


def agg_ks(tr: Trace, ct: MgCiphertext, giant_steps: int = 1) -> MgCiphertext:
    """Aggregation key switch over ``giant_steps`` rotated inputs, PLAN 4.3.

    ``ct`` stands for the giant-step inputs (baby-step sums at the same level and on
    the same GPUs). Per GPU and giant step: rotate both polynomials (and add into the
    ct0 sum); INTT its own limbs; ModUp each of its digits (a Cerium range
    intersected with its own limbs) to all other Q limbs plus K special limbs; key
    multiply and accumulate over the full Q + K basis. Then once: Pmu, ModDown of both
    polynomials over all L limbs on every GPU, and one ReduceScatter of ct0 + ct1
    (m = ceil(L / P) per polynomial), which leaves each GPU its own limbs.
    """
    cp, L, P = tr.cp, ct.level, ct.P
    K = special_limbs(AGGREGATION, L, cp.P, P)
    layout = tr.layout(L, P)
    digits = aggregation_digits(L, cp.P, P, layout)

    with tr.scope("agg_ks"):
        partial = {}
        for r, g in enumerate(ct.group):
            nown = len(layout.limbs_of(r))
            sizes = [len(d) for d in digits[r]]
            targets = [L - s + K for s in sizes]
            deps = ct.deps(r)
            for j in range(giant_steps):
                deps = (_automorph(tr, g, nown, 2, 1 if j else 0, deps),)
                deps = (_intt(tr, g, nown, 1, deps),)
                deps = (_mod_up(tr, g, sizes, targets, rd=nown, deps=deps),)
                deps = (_key_mult(tr, g, len(sizes), L + K, j > 0, deps),)
            deps = (_pmul(tr, g, L + K, 1, deps),)
            partial[r] = (_mod_down(tr, g, K, L, 2, deps),)
        done = tr.comm(
            Collective.REDUCESCATTER,
            ct.group,
            [layout.rank_limbs()] * 2,
            Origin.AGG_KS,
            deps=[i for r in range(P) for i in partial[r]],
        )
        ready = {r: done if P > 1 else partial[r] for r in range(P)}
    return MgCiphertext(L, ct.group, ready)


# -- rescale and ModRaise ------------------------------------------------------------


def rescale(tr: Trace, ct: MgCiphertext, drop: int = 1) -> MgCiphertext:
    """Rescale (drop = 1) or DoubleRescale (drop = 2) of both polynomials, PLAN 4.3.

    The owner of each dropped limb runs its INTT; one AllGather of the dropped limbs
    of ct0 + ct1 (only owners send real data); then every GPU brings the dropped
    limb(s) into each of its remaining limbs (NTT; BConv first when drop = 2) and
    subtracts and scales, as in SimFHE's mod_reduce_rescale.
    """
    if drop not in (1, 2):
        raise ValueError("drop must be 1 or 2")
    L, P = ct.level, ct.P
    layout = tr.layout(L, P)
    dropped = layout.dropped_limbs(drop)
    a = tr.arch

    with tr.scope("rescale" if drop == 1 else "double_rescale"):
        pre = {}
        for r, g in enumerate(ct.group):
            n = len(dropped[r])
            pre[r] = (_intt(tr, g, n, 2, ct.deps(r)),) if n else ct.deps(r)
        gathered = tr.comm(
            Collective.ALLGATHER,
            ct.group,
            [dropped] * 2,
            Origin.RESCALE,
            deps=[i for r in range(P) for i in pre[r]],
        )
        ready = {}
        for r, g in enumerate(ct.group):
            rest = len(layout.limbs_of(r)) - len(dropped[r])

            def fn(rest=rest):
                for _ in range(2):
                    if drop == 2:
                        evaluator.basis_convert(tr.ctx(2), tr.ctx(rest), a)
                    poly.ntt(tr.ctx(rest), a)
                    poly.add(tr.ctx(rest), a)
                    poly.mult(tr.ctx(rest), a)

            ready[r] = (
                tr.compute(
                    g,
                    "rescale",
                    rest,
                    ("rescale", rest, drop),
                    fn,
                    rd=2 * (rest + drop),
                    wr=2 * rest,
                    deps=gathered if P > 1 else pre[r],
                ),
            )
    return MgCiphertext(L - drop, ct.group, ready)


def modraise(tr: Trace, ct: MgCiphertext, to_level: int) -> MgCiphertext:
    """Bootstrap ModRaise of both polynomials from ct.level to ``to_level``, PLAN 4.3.

    Owners INTT their input limbs; one AllGather of all input limbs of ct0 + ct1;
    then every GPU computes its new limbs (BConv from the input limbs, then NTT).
    """
    l0, P = ct.level, ct.P
    if to_level <= l0:
        raise ValueError("ModRaise must raise the level")
    low, high = tr.layout(l0, P), tr.layout(to_level, P)
    a = tr.arch

    with tr.scope("modraise"):
        pre = {}
        for r, g in enumerate(ct.group):
            n = len(low.limbs_of(r))
            pre[r] = (_intt(tr, g, n, 2, ct.deps(r)),) if n else ct.deps(r)
        gathered = tr.comm(
            Collective.ALLGATHER,
            ct.group,
            [low.rank_limbs()] * 2,
            Origin.MODRAISE,
            deps=[i for r in range(P) for i in pre[r]],
        )
        ready = {}
        for r, g in enumerate(ct.group):
            new = len(high.limbs_of(r)) - len(low.limbs_of(r))

            def fn(new=new):
                for _ in range(2):
                    evaluator.basis_convert(tr.ctx(l0), tr.ctx(new), a)
                    poly.ntt(tr.ctx(new), a)

            ready[r] = (
                tr.compute(
                    g,
                    "modraise",
                    new,
                    ("modraise", l0, new),
                    fn,
                    rd=2 * l0,
                    wr=2 * new,
                    deps=gathered if P > 1 else pre[r],
                ),
            )
    return MgCiphertext(to_level, ct.group, ready)
