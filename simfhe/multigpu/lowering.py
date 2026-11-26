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

import heapq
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
from simfhe.multigpu.events import (
    Collective,
    CommEvent,
    ComputeEvent,
    HostCopyEvent,
    Origin,
    SwitchOpEvent,
)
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
    the next operation on rank r depends on. ``polys`` is 3 after a tensor product
    (before relinearization). ``ct1_full`` marks a ct1 that an AllReduce left whole
    on every GPU (the AllReduce merge), so the next broadcast key switch needs no
    AllGather.
    """

    level: int
    group: Tuple[int, ...]
    ready: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    polys: int = 2
    ct1_full: bool = False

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
        # Memory accounting (simfhe/obs/memory.py; branch simai-scale). Keys and
        # plaintext constants each GPU must hold, in limbs: {(identity, gpu): limbs}.
        self.keys: Dict[tuple, int] = {}
        self.consts: Dict[tuple, int] = {}
        self._key_steps: List[tuple] = []  # stack of rotation-amount contexts
        self._key_copies = 1  # distinct keys per noted key (key_copies context)
        self._mult = 1  # product of the enclosing repeat() counts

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

    @property
    def host_events(self) -> List[HostCopyEvent]:
        return [e for e in self.events if isinstance(e, HostCopyEvent)]

    @contextmanager
    def repeat(self, n: int):
        """Everything appended inside stands for ``n`` identical back-to-back
        repetitions: each new event's count is multiplied by n (the scheduler runs an
        event with count n for n times its duration, and metrics count its bytes n
        times). Use it for repeated identical work, e.g. the 32 blocks of a model or
        the per-head loop of a kernel, to keep traces small."""
        start = len(self.events)
        self._mult *= n
        try:
            yield
        finally:
            self._mult //= n
            for e in self.events[start:]:
                e.count *= n

    # -- memory accounting ---------------------------------------------------------

    @contextmanager
    def key_steps(self, steps):
        """Rotation amounts of the key switches emitted inside (in order), so that
        their keys get identities and repeated uses share one copy."""
        self._key_steps.append(tuple(steps))
        try:
            yield
        finally:
            self._key_steps.pop()

    def key_ident(self, kind: str, i: int, level: int, digits: int, K: int, P: int):
        """Identity of the key of the i-th rotation (or the relinearization key) of a
        key switch at ``level`` with ``digits`` digits and K special limbs on a group
        of P. Without known rotation amounts the i-th rotation of a call is assumed
        to reuse key i of its top-level scope (e.g. one inventory step)."""
        if kind == RELIN:
            step = "relin"
        elif self._key_steps and i < len(self._key_steps[-1]):
            step = self._key_steps[-1][i]
        else:
            step = ("anon", self._scope[0] if self._scope else "", i)
        return (kind, step, level, digits, K, P)

    @contextmanager
    def key_copies(self, n: int):
        """Each key noted inside stands for ``n`` distinct keys of the same size (e.g.
        a rotation entry emitted once under repeat() with different amounts)."""
        prev, self._key_copies = self._key_copies, max(1, int(n))
        try:
            yield
        finally:
            self._key_copies = prev

    def note_key(self, gpu: int, ident, limbs: int):
        for j in range(self._key_copies):
            k = ((ident, j) if self._key_copies > 1 else ident, gpu)
            self.keys[k] = max(self.keys.get(k, 0), int(limbs))

    def note_const(self, gpu: int, ident, limbs: float, distinct: bool = False):
        """Plaintext constants of ``limbs`` limbs on ``gpu``. ``distinct``: every
        repetition holds different data (weights of different layers), so the
        enclosing repeat() counts multiply it."""
        k = (ident, gpu)
        v = float(limbs) * (self._mult if distinct else 1)
        self.consts[k] = (
            self.consts.get(k, 0.0) + v if distinct else max(self.consts.get(k, 0.0), v)
        )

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
        meta: Optional[dict] = None,
        op_scale: float = 1.0,
    ) -> int:
        """Append one ComputeEvent; ``fn`` calls the SimFHE primitives it costs.

        rd, wr and key_rd are limb counts (input, output and key limbs) for the
        kernel IO model. Costs are cached by ``cost_key``. ``op_scale`` multiplies the
        op counts (one fused kernel doing op_scale times the work of ``fn``).
        """
        if cost_key not in self._costs:
            self._costs[cost_key] = measure(fn)
        c = self._costs[cost_key]
        ev = ComputeEvent(
            id=self.new_id(),
            gpu=gpu,
            kind=kind,
            limbs=limbs,
            mults=c.sw.mult * op_scale,
            adds=c.sw.add * op_scale,
            dram_bytes=(rd + wr + key_rd) * self.cp.limb_bytes,
            deps=tuple(deps),
            scope=self.scope_path,
            kernels=kernels,
            meta={"out_limbs": wr, **(meta or {})},
        )
        self.events.append(ev)
        return ev.id

    def switch_op(
        self,
        group: Sequence[int],
        kind: str,
        up_limbs: Sequence[int],
        down_limbs: Sequence[int],
        macs: float,
        in_limbs: int,
        deps: Sequence[int] = (),
    ) -> int:
        """Append one basis conversion computed in the switch (F5)."""
        ev = SwitchOpEvent(
            id=self.new_id(),
            group=tuple(group),
            kind=kind,
            up_limbs=tuple(int(x) for x in up_limbs),
            down_limbs=tuple(int(x) for x in down_limbs),
            macs=float(macs),
            in_limbs=int(in_limbs),
            limb_bytes=self.cp.limb_bytes,
            N=self.cp.N,
            word_bytes=self.cp.word_bytes,
            deps=tuple(deps),
            scope=self.scope_path,
        )
        self.events.append(ev)
        return ev.id

    @property
    def switch_events(self) -> List[SwitchOpEvent]:
        return [e for e in self.events if isinstance(e, SwitchOpEvent)]

    def host_copy(self, gpu: int, nbytes: float, deps: Sequence[int] = ()) -> int:
        """Append one host-to-GPU copy of ``nbytes`` to ``gpu``'s copy stream."""
        ev = HostCopyEvent(
            id=self.new_id(),
            gpu=gpu,
            nbytes=float(nbytes),
            deps=tuple(deps),
            scope=self.scope_path,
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
        one_way: bool = False,
    ) -> Tuple[int, ...]:
        """Append the collective call(s) for ``rank_limbs`` (one entry per polynomial).
        ``one_way`` marks a point-to-point send (CommEvent.one_way).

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
            ev.one_way = one_way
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
        meta={
            "bconv": [[ext_limbs, out_limbs]] * polys,
            "intt_limbs": polys * ext_limbs,
            "ntt_limbs": polys * out_limbs,
        },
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


def _key_mult(
    tr: Trace, gpu, digits: int, limbs: int, accumulate: bool, deps, key=None
):
    """Multiply `digits` raised digits by their keys and sum them (Cerium Mad).

    Both key polynomials, over `limbs` limbs each (own + special for broadcast, all
    Q + special for aggregation). With ``accumulate`` the sum is also added into a
    running total (aggregation over giant steps).
    """
    a = tr.arch
    if key is not None:  # the key's limbs this GPU holds (memory accounting)
        tr.note_key(gpu, key, 2 * digits * limbs)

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
        meta={
            "bconv": [[d, t] for d, t in zip(digit_sizes, target_sizes)],
            "ntt_limbs": sum(target_sizes),
        },
    )


# -- key switching -------------------------------------------------------------------


def bcast_ks(
    tr: Trace,
    ct: MgCiphertext,
    kind: str = ROTATION,
    rotations: int = 1,
    digit_size_one: bool = False,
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

    ``digit_size_one`` is Cerium's keyswitch2 (relinearize2 / rotate2): one digit per
    limb and a single special limb (compute_keyswitch2_split, compiler_keyswitch.cc:
    244-251).
    """
    if kind not in KS_INPUTS:
        raise ValueError(f"kind must be one of {KS_INPUTS}")
    if kind == RELIN and rotations != 1:
        raise ValueError("hoisting applies to rotations only")
    cp, L, P = tr.cp, ct.level, ct.P
    if digit_size_one:
        K, digits = 1, [(i,) for i in range(L)]
    else:
        K = special_limbs(BROADCAST, L, cp.P, P)
        digits = digit_split(BROADCAST, L, cp.P, P)
    if cp.switch_bconv and P > 1 and not digit_size_one:
        return _bcast_ks_f5(tr, ct, kind, rotations, K, digits)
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
            # After an AllReduce merge every GPU holds all of ct1 and runs the INTT
            # over all L limbs (Cerium sets the gathered limbs to Usp,
            # compiler_fusion.cc:439-620); otherwise only over its own limbs.
            n = L if ct.ct1_full else len(own[r])
            pre[r] = (_intt(tr, g, n, 1, deps),)
        if ct.ct1_full:
            gathered = None
        else:
            gathered = tr.comm(
                Collective.ALLGATHER,
                ct.group,
                [layout.rank_limbs()],
                Origin.BCAST_KS,
                deps=[i for r in range(P) for i in pre[r]],
            )
        raised = {}
        for r, g in enumerate(ct.group):
            deps = gathered if (P > 1 and gathered is not None) else pre[r]
            sizes = [len(d) for d in digits]
            targets = [len(own[r] - set(d)) + K for d in digits]
            raised[r] = (_mod_up(tr, g, sizes, targets, rd=L, deps=deps),)

        outs = []
        for i in range(rotations):
            key = tr.key_ident(kind, i, L, len(digits), K, P)
            ready = {}
            for r, g in enumerate(ct.group):
                ext = len(own[r]) + K
                deps = raised[r]
                if hoisted:
                    # Permute the raised digits (the input's ct0 is permuted too, at
                    # 0 modular ops; its HBM bytes are not counted here).
                    deps = (_automorph(tr, g, ext, len(digits), 0, deps),)
                deps = (_key_mult(tr, g, len(digits), ext, False, deps, key),)
                deps = (_pmul(tr, g, ext, pmul_polys, deps),)
                ready[r] = (_mod_down(tr, g, K, len(own[r]), 2, deps),)
            outs.append(MgCiphertext(L, ct.group, ready))
    return outs


def _f5_local(tr, gpu, name, limbs, ntt=0, intt=0, mults=0, adds=0, deps=()):
    """A GPU kernel group of the F5 key switch: NTTs, INTTs and elementwise ops, each
    over ``limbs`` limbs (counts are polynomials)."""
    a = tr.arch

    def fn():
        for _ in range(intt):
            poly.intt(tr.ctx(limbs), a)
        for _ in range(ntt):
            poly.ntt(tr.ctx(limbs), a)
        for _ in range(mults):
            poly.mult(tr.ctx(limbs), a)
        for _ in range(adds):
            poly.add(tr.ctx(limbs), a)

    n = max(ntt, intt, mults, adds, 1)
    return tr.compute(
        gpu,
        name,
        limbs,
        (name, limbs, ntt, intt, mults, adds),
        fn,
        rd=n * limbs,
        wr=n * limbs,
        deps=deps,
        kernels=1,
    )


def _bcast_ks_f5(tr: Trace, ct: MgCiphertext, kind, rotations, K, digits):
    """Broadcast key switch with both basis conversions in the switch (F5, G1.1).

    1. GPU: INTT its own limbs and multiply by qhat^-1.
    2-4. UP its own limbs; the switch does ModUp, sum over digits d of
       alpha_d * (L + K - alpha_d) * N MACs; DOWN to each GPU, per digit, its own
       limbs not in d plus its share of the K special limbs (split round-robin, not
       replicated).
    5. GPU: NTT; key multiply and Pmu over own + special share; INTT the special
       share of both polynomials and multiply by qhat^-1.
    6-8. UP the special shares; the switch does ModDown, 2 * K * L * N MACs; DOWN
       each GPU's own limbs of both polynomials.
    9. GPU: NTT, subtract, multiply by P^-1.
    A hoisted group shares one ModUp; ModDown runs per rotation, as in Cerium.
    """
    cp, L, P = tr.cp, ct.level, ct.P
    N = cp.N
    layout = tr.layout(L, P)
    own = [set(layout.limbs_of(r)) for r in range(P)]
    kshare = [len(range(r, K, P)) for r in range(P)]
    pmul_polys = 2 if kind == RELIN else 1
    hoisted = rotations > 1
    with tr.scope("bcast_ks_f5"):
        pre = []
        for r, g in enumerate(ct.group):
            deps = ct.deps(r)
            if kind == ROTATION and not hoisted:
                deps = (_automorph(tr, g, len(own[r]), 2, 0, deps),)
            pre.append(
                _f5_local(tr, g, "f5_pre", len(own[r]), intt=1, mults=1, deps=deps)
            )
        down = [sum(len(own[r] - set(d)) + kshare[r] for d in digits) for r in range(P)]
        up_id = tr.switch_op(
            ct.group,
            "bconv_modup",
            [len(o) for o in own],
            down,
            sum(len(d) * (L + K - len(d)) for d in digits) * N,
            L,
            deps=pre,
        )
        raised = [
            _f5_local(tr, g, "f5_ntt_up", max(1, down[r]), ntt=1, deps=(up_id,))
            for r, g in enumerate(ct.group)
        ]
        outs = []
        for i in range(rotations):
            key = tr.key_ident(kind, i, L, len(digits), K, P)
            mid = []
            for r, g in enumerate(ct.group):
                ext = len(own[r]) + kshare[r]
                deps = (raised[r],)
                if hoisted:
                    deps = (_automorph(tr, g, ext, len(digits), 0, deps),)
                deps = (_key_mult(tr, g, len(digits), ext, False, deps, key),)
                deps = (_pmul(tr, g, ext, pmul_polys, deps),)
                if kshare[r]:
                    deps = (
                        _f5_local(
                            tr, g, "f5_pre_down", kshare[r], intt=2, mults=2, deps=deps
                        ),
                    )
                mid.extend(deps)
            dn = tr.switch_op(
                ct.group,
                "bconv_moddown",
                [2 * k for k in kshare],
                [2 * len(o) for o in own],
                2 * K * L * N,
                2 * K,
                deps=mid,
            )
            ready = {
                r: (
                    _f5_local(
                        tr,
                        g,
                        "f5_post",
                        len(own[r]),
                        ntt=2,
                        mults=2,
                        adds=2,
                        deps=(dn,),
                    ),
                )
                for r, g in enumerate(ct.group)
            }
            outs.append(MgCiphertext(L, ct.group, ready))
    return outs


def agg_ks(
    tr: Trace,
    ct: MgCiphertext,
    giant_steps: int = 1,
    rescale_levels: int = 0,
    merge_ct1: bool = False,
) -> MgCiphertext:
    """Aggregation key switch over ``giant_steps`` rotated inputs, PLAN 4.3.

    ``ct`` stands for the giant-step inputs (baby-step sums at the same level and on
    the same GPUs). Per GPU and giant step: rotate both polynomials (and add into the
    ct0 sum); INTT its own limbs; ModUp each of its digits (a Cerium range
    intersected with its own limbs) to all other Q limbs plus K special limbs; key
    multiply and accumulate over the full Q + K basis. Then once: Pmu, ModDown of both
    polynomials over all L limbs on every GPU, and one ReduceScatter of ct0 + ct1
    (m = ceil(L / P) per polynomial), which leaves each GPU its own limbs.

    ``rescale_levels`` = r fuses a rescale into the ModDown, as Cerium's
    BsgsMultiplyAccumulate(rescaleLevels=r) does: the last r Q limbs join the K
    special limbs as extension limbs (terms.h Ext with adjustment), so the output is
    at level L - r and the ReduceScatter covers L - r limbs.

    ``merge_ct1`` applies Cerium's AllReduce rewrite (compiler_fusion.cc:439-620) for
    a ct1 that goes straight into a broadcast key switch: ct0 still takes a
    ReduceScatter, ct1 takes one AllReduce of all L - r limbs instead of
    ReduceScatter + INTT + AllGather.
    """
    cp, L, P = tr.cp, ct.level, ct.P
    r_lv = rescale_levels
    if not 0 <= r_lv < L:
        raise ValueError("rescale_levels must be in [0, level)")
    K = special_limbs(AGGREGATION, L, cp.P, P)
    layout = tr.layout(L, P)
    digits = aggregation_digits(L, cp.P, P, layout)
    out_layout = tr.layout(L - r_lv, P)
    if cp.switch_accumulate and P > 1:
        return _agg_ks_f7(tr, ct, giant_steps, r_lv, K, layout, digits, out_layout)
    if cp.agg_restructured and P > 1:
        return _agg_ks_restructured(tr, ct, giant_steps, r_lv, K, layout, digits)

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
                key = tr.key_ident(ROTATION, j, L, len(sizes), K, P)
                deps = (_key_mult(tr, g, len(sizes), L + K, j > 0, deps, key),)
            deps = (_pmul(tr, g, L + K, 1, deps),)
            partial[r] = (_mod_down(tr, g, K + r_lv, L - r_lv, 2, deps),)
        all_deps = [i for r in range(P) for i in partial[r]]
        if merge_ct1 and P > 1:
            # ct1's AllReduce first, then ct0's ReduceScatter: the compiled order
            # (E4, bootstrap_32K ll.functions)
            full = tuple(range(L - r_lv))
            done = tr.comm(
                Collective.ALLREDUCE,
                ct.group,
                [[full] * P],
                Origin.AGG_KS,
                deps=all_deps,
            )
            done += tr.comm(
                Collective.REDUCESCATTER,
                ct.group,
                [out_layout.rank_limbs()],
                Origin.AGG_KS,
                deps=all_deps,
            )
        else:
            done = tr.comm(
                Collective.REDUCESCATTER,
                ct.group,
                [out_layout.rank_limbs()] * 2,
                Origin.AGG_KS,
                deps=all_deps,
            )
        ready = {r: done if P > 1 else partial[r] for r in range(P)}
    return MgCiphertext(L - r_lv, ct.group, ready, ct1_full=merge_ct1 and P > 1)


def _agg_ks_restructured(tr, ct, giant_steps, r_lv, K, layout, digits):
    """F7's GPU-only attribution baseline: per GPU as before up to Pmu; then one
    ReduceScatter of the (L + K)-limb partials of both polynomials (each GPU gets
    its round-robin share of the sum), one AllGather of the K + r extension limbs of
    both polynomials, and each GPU ModDowns only its own output limbs. It removes
    the replicated ModDown like F7, at the cost of a second collective."""
    L, P = ct.level, ct.P
    ext = K + r_lv
    full = tr.layout(L + K, P)
    rs_limbs = full.rank_limbs()
    ext_ids = set(range(L - r_lv, L + K))  # the extension limbs (incl. rescaled)
    ag_limbs = [tuple(i for i in rs_limbs[r] if i in ext_ids) for r in range(P)]
    own_out = [len(tr.layout(L - r_lv, P).limbs_of(r)) for r in range(P)]
    with tr.scope("agg_ks_restructured"):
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
                key = tr.key_ident(ROTATION, j, L, len(sizes), K, P)
                deps = (_key_mult(tr, g, len(sizes), L + K, j > 0, deps, key),)
            partial[r] = (_pmul(tr, g, L + K, 1, deps),)
        rs = tr.comm(
            Collective.REDUCESCATTER,
            ct.group,
            [rs_limbs] * 2,
            Origin.AGG_KS,
            deps=[i for r in range(P) for i in partial[r]],
        )
        ag = tr.comm(
            Collective.ALLGATHER, ct.group, [ag_limbs] * 2, Origin.AGG_KS, deps=rs
        )
        ready = {
            r: (_mod_down(tr, g, ext, own_out[r], 2, ag),)
            for r, g in enumerate(ct.group)
        }
    return MgCiphertext(L - r_lv, ct.group, ready)


def _agg_ks_f7(tr, ct, giant_steps, r_lv, K, layout, digits, out_layout):
    """F7 stateful in-switch accumulators (G2 what-if) for the aggregation key switch.

    Per GPU and giant step as before (rotate, INTT, ModUp own digits, key multiply
    over L + K). Then each GPU sends its (L + K)-limb partial of both polynomials up
    and the switch sums the P partials ((P - 1) (L + K) N adds per polynomial). Each
    GPU receives its own output limbs plus the K (+ r) extension limbs and ModDowns
    only those, so the replicated ModDown over all L limbs and the ReduceScatter
    disappear. With switch_accumulate_stream every giant step's partial goes up as
    soon as it is produced (the GPU skips its accumulation, sends giant_steps times
    the bytes, and the switch adds overlap the next giant step)."""
    cp, L, P = tr.cp, ct.level, ct.P
    N = cp.N
    stream = cp.switch_accumulate_stream
    ext = K + r_lv
    with tr.scope("agg_ks_f7"):
        sent = []
        last = {}
        for r, g in enumerate(ct.group):
            nown = len(layout.limbs_of(r))
            sizes = [len(d) for d in digits[r]]
            targets = [L - s + K for s in sizes]
            deps = ct.deps(r)
            for j in range(giant_steps):
                deps = (_automorph(tr, g, nown, 2, 1 if j else 0, deps),)
                deps = (_intt(tr, g, nown, 1, deps),)
                deps = (_mod_up(tr, g, sizes, targets, rd=nown, deps=deps),)
                deps = (
                    _key_mult(
                        tr,
                        g,
                        len(sizes),
                        L + K,
                        j > 0 and not stream,
                        deps,
                        tr.key_ident(ROTATION, j, L, len(sizes), K, P),
                    ),
                )
                if stream:
                    sent.append((r, deps))
            deps = (_pmul(tr, g, L + K, 1, deps),)
            last[r] = deps
        ups = []
        n_up = giant_steps if stream else 1
        for k in range(n_up):
            ids = [i for r in range(P) for i in last[r]] if k == n_up - 1 else []
            if stream:
                ids += [i for r, d in sent[k::giant_steps] for i in d]
            ups.append(ids)
        own_out = [len(out_layout.limbs_of(r)) for r in range(P)]
        prev = ()
        for k, ids in enumerate(ups):
            final = k == len(ups) - 1
            prev = (
                tr.switch_op(
                    ct.group,
                    "accumulate",
                    [2 * (L + K)] * P,
                    [2 * (own_out[r] + ext) for r in range(P)] if final else [0] * P,
                    2 * (P - 1) * (L + K) * N,
                    2 * (L + K),
                    deps=list(ids) + list(prev),
                ),
            )
        ready = {}
        for r, g in enumerate(ct.group):
            ready[r] = (_mod_down(tr, g, ext, own_out[r], 2, prev),)
    return MgCiphertext(L - r_lv, ct.group, ready)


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
    if tr.cp.switch_rescale and P > 1:
        return _rescale_f6(tr, ct, drop, layout, dropped)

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


def _rescale_f6(tr, ct, drop, layout, dropped):
    """F6 rescale assist (G2 what-if): owners INTT the dropped limb(s) and send them
    up; the switch reduces them modulo every remaining prime (drop = 2: the BConv 2
    -> L - 2), drop x (L - drop) x N MACs per polynomial; each GPU receives its own
    remaining limbs of the result (coefficient form), NTTs them, subtracts and
    scales. It saves the GPU's BConv / reduction but sends more down (own limbs
    instead of the dropped one)."""
    L, P = ct.level, ct.P
    a = tr.arch
    with tr.scope("rescale_f6" if drop == 1 else "double_rescale_f6"):
        pre = {}
        for r, g in enumerate(ct.group):
            n = len(dropped[r])
            pre[r] = (_intt(tr, g, n, 2, ct.deps(r)),) if n else ct.deps(r)
        rest = [len(layout.limbs_of(r)) - len(dropped[r]) for r in range(P)]
        op = tr.switch_op(
            ct.group,
            "rescale_assist",
            [2 * len(d) for d in dropped],
            [2 * n for n in rest],
            2 * drop * (L - drop) * tr.cp.N,
            2 * drop,
            deps=[i for r in range(P) for i in pre[r]],
        )
        ready = {}
        for r, g in enumerate(ct.group):
            n = rest[r]

            def fn(n=n):
                for _ in range(2):
                    poly.ntt(tr.ctx(n), a)
                    poly.add(tr.ctx(n), a)
                    poly.mult(tr.ctx(n), a)

            ready[r] = (
                tr.compute(
                    g,
                    "rescale",
                    n,
                    ("rescale_f6", n),
                    fn,
                    rd=2 * 2 * n,
                    wr=2 * n,
                    deps=(op,),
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
        if P > 1 and tr.cp.modraise_ext_gather:
            # ModRaise's key switch: one rank's l0 extension limbs to every GPU
            # (CeriumParams.modraise_ext_gather); rank to_level % P, as compiled
            src = to_level % P
            rl = [
                tuple(range(to_level, to_level + l0)) if r == src else ()
                for r in range(P)
            ]
            ext = tr.comm(
                Collective.ALLGATHER, ct.group, [rl], Origin.MODRAISE, deps=ready[src]
            )
            ready = {r: tuple(ready[r]) + tuple(ext) for r in range(P)}
    return MgCiphertext(to_level, ct.group, ready)


def horizontal_fuse(tr: Trace, start: int = 0) -> Dict[int, int]:
    """Cerium's horizontal fusion of independent gathers (CeriumParams
    .bootstrap_horizontal_fusion) over tr.events[start:]: an AllGather merges into an
    earlier one of the same group and origin (key switch, rescale, ModRaise) when
    neither depends on the other, greedily in program order; the merged call carries
    both chunks and waits for both inputs, and the window is re-sorted so every
    event follows its dependencies. Returns {merged-away id: the call it joined}
    (apply it to live ciphertexts with ``fused``)."""
    evs = tr.events[start:]
    pos = {e.id: i for i, e in enumerate(evs)}
    anc = []  # per event: bitmask of its ancestors within the window
    for e in evs:
        a = 0
        for d in e.deps:
            j = pos.get(d)
            if j is not None:
                a |= anc[j] | (1 << j)
        anc.append(a)
    ok = (Origin.BCAST_KS, Origin.RESCALE, Origin.MODRAISE)
    cand = [
        i
        for i, e in enumerate(evs)
        if isinstance(e, CommEvent)
        and e.collective == Collective.ALLGATHER
        and e.origin in ok
        and e.count == 1
        and not e.one_way
    ]
    into: Dict[int, int] = {}  # merged-away event id -> the call it joined
    cap = tr.cp.max_limbs_per_collective
    for x, i in enumerate(cand):
        if evs[i].id in into:
            continue
        for j in cand[x + 1 :]:
            a, b = evs[i], evs[j]
            if b.id in into or (a.group, a.origin) != (b.group, b.origin):
                continue
            if a.chunk_limbs + b.chunk_limbs > cap:
                continue
            if anc[j] >> i & 1 or anc[i] >> j & 1:
                continue
            a.slots = tuple(sa + sb for sa, sb in zip(a.slots, b.slots))
            a.polys += b.polys
            a.deps = tuple(dict.fromkeys(a.deps + b.deps))
            merged, bits = anc[i] | anc[j], (1 << i) | (1 << j)
            anc[i] = merged
            for k in range(len(evs)):
                if anc[k] & bits:
                    anc[k] |= merged | (1 << i)
            into[b.id] = a.id
    if not into:
        return into
    keep = [e for e in evs if e.id not in into]
    for e in keep:
        e.deps = tuple(dict.fromkeys(into.get(d, d) for d in e.deps if d != e.id))
    # topological order, smallest id first among the ready events (a merged call
    # may now wait for later events); the Chakra import (traces._dep_order) uses
    # the same rule, so exported traces replay identically
    by_id = {e.id: e for e in keep}
    users: Dict[int, List[int]] = {i: [] for i in by_id}
    need = {}
    for e in keep:
        deps = {d for d in e.deps if d in by_id}
        need[e.id] = len(deps)
        for d in deps:
            users[d].append(e.id)
    ready = [i for i, k in need.items() if k == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        i = heapq.heappop(ready)
        order.append(by_id[i])
        for u in users[i]:
            need[u] -= 1
            if need[u] == 0:
                heapq.heappush(ready, u)
    if len(order) != len(keep):
        raise RuntimeError("horizontal_fuse made a cycle")
    tr.events[start:] = order
    return into


def fused(ct: MgCiphertext, into: Dict[int, int]) -> MgCiphertext:
    """``ct`` with its dependencies renamed after horizontal_fuse."""
    if not into:
        return ct
    ready = {
        r: tuple(dict.fromkeys(into.get(d, d) for d in v)) for r, v in ct.ready.items()
    }
    return MgCiphertext(ct.level, ct.group, ready, ct.polys, ct.ct1_full)


# -- local operations (no communication) -------------------------------------------------


def elementwise(
    tr: Trace,
    ct: MgCiphertext,
    kind: str,
    mults: int = 0,
    adds: int = 0,
    polys: Optional[int] = None,
) -> MgCiphertext:
    """Local elementwise work on each GPU's own limbs: ``mults`` multiplications and
    ``adds`` additions per polynomial (a plaintext or scalar multiply is 1 mult, a
    ciphertext add 1 add). Reads two operands and writes one."""
    polys = polys or ct.polys
    layout = tr.layout(ct.level, ct.P)
    a = tr.arch
    ready = {}
    for r, g in enumerate(ct.group):
        n = len(layout.limbs_of(r))

        def fn(n=n):
            for _ in range(polys * mults):
                poly.mult(tr.ctx(n), a)
            for _ in range(polys * adds):
                poly.add(tr.ctx(n), a)

        ready[r] = (
            tr.compute(
                g,
                kind,
                n,
                ("elementwise", n, polys, mults, adds),
                fn,
                rd=2 * polys * n,
                wr=polys * n,
                deps=ct.deps(r),
            ),
        )
    return MgCiphertext(ct.level, ct.group, ready, ct.polys, ct.ct1_full)


def combine(tr: Trace, a: MgCiphertext, b: MgCiphertext, kind="add") -> MgCiphertext:
    """a + b (or a - b) of two ciphertexts at the same level on the same GPUs."""
    if a.group != b.group or a.level != b.level:
        raise ValueError("combine needs the same group and level")
    joined = MgCiphertext(
        a.level,
        a.group,
        {r: tuple(a.deps(r)) + tuple(b.deps(r)) for r in range(a.P)},
        max(a.polys, b.polys),
        a.ct1_full and b.ct1_full,
    )
    return elementwise(tr, joined, kind, adds=1)


def tensor(
    tr: Trace, a: MgCiphertext, b: Optional[MgCiphertext] = None
) -> MgCiphertext:
    """Ciphertext product before relinearization (3 polynomials), on own limbs.

    Costed with SimFHE's evaluator.partial_multiply_inner (Karatsuba per the arch
    preset) plus the a1 * b1 product. ``b`` None is a square.
    """
    sqr = b is None
    b = a if sqr else b
    if a.group != b.group or a.level != b.level:
        raise ValueError("tensor needs the same group and level")
    layout = tr.layout(a.level, a.P)
    arch = tr.arch
    ready = {}
    for r, g in enumerate(a.group):
        n = len(layout.limbs_of(r))

        def fn(n=n):
            evaluator.partial_multiply_inner(tr.ctx(n), arch, sqr)
            poly.mult(tr.ctx(n), arch)

        deps = tuple(a.deps(r)) + (() if sqr else tuple(b.deps(r)))
        ready[r] = (
            tr.compute(
                g,
                "tensor",
                n,
                ("tensor", n, sqr),
                fn,
                rd=(2 if sqr else 4) * n,
                wr=3 * n,
                deps=deps,
            ),
        )
    return MgCiphertext(a.level, a.group, ready, polys=3)


def modswitch(ct: MgCiphertext, n: int = 1) -> MgCiphertext:
    """Drop the last ``n`` limbs without dividing: free, and no communication."""
    if n < 0 or n >= ct.level:
        raise ValueError("cannot modswitch below level 1")
    return MgCiphertext(ct.level - n, ct.group, dict(ct.ready), ct.polys, ct.ct1_full)


def relinearize(tr: Trace, ct: MgCiphertext, digit_size_one=False) -> MgCiphertext:
    """Relinearize a 3-polynomial ciphertext (broadcast key switch of ct2)."""
    (out,) = bcast_ks(tr, ct, kind=RELIN, digit_size_one=digit_size_one)
    return out


# -- baby-step giant-step and partitions ---------------------------------------------------


def bsgs(
    tr: Trace,
    ct: MgCiphertext,
    baby_steps: Sequence[int],
    giant_steps: Sequence[int],
    rescale_levels: int = 0,
    merge_next: bool = False,
    pt_fraction: float = 1.0,
) -> MgCiphertext:
    """Cerium's BsgsMultiplyAccumulate (compiler.cc:3001-3060).

    The nonzero baby steps are hoisted broadcast rotations (one AllGather); every giant
    step multiplies the baby steps by their plaintexts and adds them (local); the
    nonzero giant steps are one aggregation key switch with ``rescale_levels`` fused,
    ending in one ReduceScatter. ``merge_next`` applies the AllReduce merge for a
    result that feeds the next BSGS directly. Each product reads its baby-step
    ciphertext (2 polys) and its plaintext, ``pt_fraction`` of a limb per limb (1:
    full plaintexts, as in the bootstrap).
    """
    rots = [b for b in baby_steps if b != 0]
    giants = [g for g in giant_steps if g != 0]
    nb = len(baby_steps)
    with tr.scope("bsgs"):
        with tr.key_steps(rots):
            babies = bcast_ks(tr, ct, rotations=len(rots)) if rots else []
        deps = {
            r: tuple(ct.deps(r)) + tuple(i for b in babies for i in b.deps(r))
            for r in range(ct.P)
        }
        acc = MgCiphertext(ct.level, ct.group, deps)
        layout = tr.layout(ct.level, ct.P)
        a = tr.arch
        ready = {}
        ident = ("bsgs", tuple(baby_steps), tuple(giant_steps), ct.level, ct.P)
        for r, g in enumerate(ct.group):
            n = len(layout.limbs_of(r))
            # one plaintext diagonal per (baby, giant) pair, pt_fraction of a limb
            # per own limb (memory accounting)
            tr.note_const(g, ident, nb * len(giant_steps) * n * pt_fraction)

            def fn(n=n):
                for _ in range(2):
                    for _ in range(nb):
                        poly.mult(tr.ctx(n), a)
                    for _ in range(nb - 1):
                        poly.add(tr.ctx(n), a)

            d = acc.deps(r)
            for _ in giant_steps:
                d = (
                    tr.compute(
                        g,
                        "pt_mac",
                        n,
                        ("pt_mac", n, nb, pt_fraction),
                        fn,
                        rd=int(round(nb * (2 + pt_fraction) * n)),
                        wr=2 * n,
                        deps=d,
                    ),
                )
            ready[r] = d
        acc = MgCiphertext(ct.level, ct.group, ready)
        if not giants:
            raise ValueError("bsgs needs at least one nonzero giant step")
        with tr.key_steps(giants):
            return agg_ks(
                tr,
                acc,
                len(giants),
                rescale_levels=rescale_levels,
                merge_ct1=merge_next,
            )


def receive(
    tr: Trace, ct: MgCiphertext, groups, per_poly: bool = False
) -> List[MgCiphertext]:
    """Move ``ct`` from its group to each sub-group (Cerium ReceiveInstruction, a Drm,
    i.e. one AllGather of ct0 + ct1 over the source group; compiler_partition.cc:63-95,
    kernel_instruction.h:2031-2041), or one per polynomial with ``per_poly``.
    Sub-groups equal to the source need nothing."""
    groups = [tuple(g) for g in groups]
    if all(g == ct.group for g in groups) or ct.P == 1:
        return [
            MgCiphertext(ct.level, g, {r: ct.deps(0) for r in range(len(g))})
            if ct.P == 1
            else MgCiphertext(ct.level, g, dict(ct.ready))
            for g in groups
        ]
    layout = tr.layout(ct.level, ct.P)
    deps = [i for r in range(ct.P) for i in ct.deps(r)]
    if per_poly:  # one Drm per polynomial, never merged (CeriumParams)
        done = ()
        for _ in range(2):
            done += tr.comm(
                Collective.ALLGATHER,
                ct.group,
                [layout.rank_limbs()],
                Origin.CROSS_PARTITION,
                deps=deps,
            )
    else:
        done = tr.comm(
            Collective.ALLGATHER,
            ct.group,
            [layout.rank_limbs()] * 2,
            Origin.CROSS_PARTITION,
            deps=deps,
        )
    return [MgCiphertext(ct.level, g, {r: done for r in range(len(g))}) for g in groups]


def reduce(
    tr: Trace, cts: Sequence[MgCiphertext], group, merge_ct1: bool = False
) -> MgCiphertext:
    """Sum sub-group ciphertexts into ``group`` (Cerium reduce:
    AggregateScatterInstruction3, a ReduceScatter of ct0 and of ct1 over the
    destination group; compiler_partition.cc:157-264). With ``merge_ct1`` ct1 takes
    an AllReduce instead (compiler_fusion.cc:439-620, the Agg3 -> Ard3 case)."""
    group = tuple(group)
    level = cts[0].level
    if any(c.level != level for c in cts):
        raise ValueError("reduce needs equal levels")
    if len(group) == 1 or all(c.group == group for c in cts):
        acc = cts[0]
        for c in cts[1:]:
            acc = combine(tr, acc, c)
        return acc
    layout = tr.layout(level, len(group))
    deps = [i for c in cts for r in range(c.P) for i in c.deps(r)]
    if merge_ct1:
        full = tuple(range(level))
        done = tr.comm(
            Collective.REDUCESCATTER,
            group,
            [layout.rank_limbs()],
            Origin.CROSS_PARTITION,
            deps=deps,
        )
        done += tr.comm(
            Collective.ALLREDUCE,
            group,
            [[full] * len(group)],
            Origin.CROSS_PARTITION,
            deps=deps,
        )
    else:
        done = tr.comm(
            Collective.REDUCESCATTER,
            group,
            [layout.rank_limbs()] * 2,
            Origin.CROSS_PARTITION,
            deps=deps,
        )
    return MgCiphertext(
        level, group, {r: done for r in range(len(group))}, ct1_full=merge_ct1
    )
