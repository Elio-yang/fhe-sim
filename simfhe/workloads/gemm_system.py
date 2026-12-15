"""Coupled local work, traffic and schedule for a row-owned encrypted product.

Inputs are prepacked at the device. Output is a pair of native ciphertext
components per logical result, before rescaling. One clear-left weight tile
can be replicated across inputs via a 2D grid. The CT x CT coefficient path
transposes the two left-secret terms, combines them and relinearizes. No
ciphertext is actually encrypted or decrypted by this timing model.
"""

from dataclasses import dataclass
from math import log2

from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.events import Collective, CommEvent, ComputeEvent, Origin
from simfhe.multigpu.lowering import Trace
from simfhe.netsim.analytic import NetConfig
from simfhe.netsim.scheduler import schedule
from simfhe.obs.metrics import critical_path
from simfhe.workloads.slot_cost import _primitive, slot_cost
from simfhe.workloads.slot_gemm import slot_gemm
from simfhe.workloads.transpose_plan import transpose_plan

N, L, WORD = 8192, 2, 4
MIB = 1 << 20


@dataclass(frozen=True)
class Rates:
    """Scenario parameters per GPU, independent of the bootstrap fit."""

    fp64: float = 16.0  # raw TFLOP/s BEFORE accounting for digit products
    modular: float = 4.0  # trillion modular ops/s
    hbm: float = 4.14  # TB/s of kernel traffic
    batch_us: float = 4.631
    mac_reuse: int = 1  # upper bound on average reuses per HBM operand read
    cache_keys: bool = False
    conversion_scale: float = 1.0

    def __post_init__(self):
        if (
            min(
                self.fp64, self.modular, self.hbm, self.mac_reuse, self.conversion_scale
            )
            <= 0
            or self.batch_us < 0
        ):
            raise ValueError("positive rates and nonnegative batch overhead required")

    def time(self, ops, hbm, fp=False):
        return (
            max(ops / (self.fp64 if fp else self.modular), hbm / self.hbm) / 1e6
            + self.batch_us
        )


def producer(layout, local_m, local_k, t, encrypted, rates, d=1024):
    """Return local producer stages, plus resident operands and output bytes."""
    if layout == "coeff":
        # Exactly two centered base-2^14 digits on one side per product.
        # Count independent GEMMs, with no sharing across raw product planes.
        pairs = [(local_m, local_k, N), (local_m, local_k, t)]
        if encrypted:
            if local_m != N or t != N:
                raise ValueError("four-plane model requires N output rows and columns")
            pairs *= 2
        a = sum(m * k for m, k, t0 in pairs) * L
        b = sum(k * t0 for m, k, t0 in pairs) * L
        z = sum(m * t0 for m, k, t0 in pairs) * L
        flops = sum(4 * m * k * t0 for m, k, t0 in pairs) * L
        # Center and expand operands once per product, read digit pairs
        # and write two FP64 planes, then read both for recombination.
        stages = [
            ("pack", rates.time(0, 20 * a + 12 * b), 20 * a + 12 * b),
            ("gemm", rates.time(flops, 16 * (a + b + z), True), 16 * (a + b + z)),
            ("combine", rates.time(4 * z, 20 * z), 20 * z),
        ]
        operands = (
            WORD * L * ((1 + int(encrypted)) * local_m * local_k + local_k * (N + t))
        )
        return stages, dict(
            operands=operands,
            partial=z * WORD,
            fp_ops=flops,
            modular_ops=4 * z,
            rotations=0,
            relin=0,
        )
    if layout not in ("slots", "paired") or local_m % d or local_k % d:
        raise ValueError("need a compatible diagonal tile")
    if t % (N // (2 * d) * (1 + int(layout == "paired"))):
        raise ValueError("use whole column groups")
    plan = slot_gemm(
        local_m,
        local_k,
        t // (2 if layout == "paired" else 1),
        n=N,
        p=1,
        encrypted_left=encrypted,
        token_sharded=False,
        tile=d,
        row_blocks=1,
    )
    c = slot_cost(plan, key_cache=rates.cache_keys)
    stages = []
    for name in ("baby", "mac", "relin", "giant"):
        h = c[name + "_hbm_bytes"]
        ops = c[name + "_ops"]
        if not h and not ops:
            continue
        if name == "mac":
            unit = N * L * WORD
            read_l = plan["products"] * unit * (1 + int(encrypted))
            read_r = plan["products"] * unit * 2
            writes = h - read_l - read_r
            # A pre-shifted diagonal is reusable across column groups,
            # a rotated input across output blocks.
            h = (
                writes
                + read_l / min(rates.mac_reuse, plan["column_tiles"])
                + read_r / min(rates.mac_reuse, plan["row_tiles"])
            )
        stages.append((name, rates.time(ops, h), h))
    return stages, dict(
        operands=plan["operand_bytes"],
        partial=plan["buffer_bytes"],
        fp_ops=0,
        modular_ops=c["ops"],
        rotations=plan["rotations"],
        relin=plan["relinearizations"],
    )


class _Graph:
    def __init__(self, p, rates):
        self.p = p
        self.rates = rates
        self.tr = Trace(CeriumParams(logN=13, L=L, P=p))
        self.last = {i: () for i in range(p)}
        self.hbm = self.restore_hbm = 0
        self.restore_ops = 0

    def compute(self, stage, us, hbm, restore=False, ops=0):
        self.hbm += hbm
        if restore:
            self.restore_hbm += hbm
            self.restore_ops += ops
            us *= self.rates.conversion_scale
        for g in range(self.p):
            e = ComputeEvent(
                self.tr.new_id(),
                g,
                stage,
                L,
                dram_bytes=hbm,
                deps=self.last[g],
                scope="restore" if restore else "producer",
                meta={"duration_us": us},
            )
            self.tr.events.append(e)
            self.last[g] = (e.id,)

    def comm(self, group, kind, chunk, scope):
        if len(group) == 1:
            return
        deps = tuple(sorted({v for g in group for v in self.last[g]}))
        e = CommEvent(
            self.tr.new_id(),
            tuple(group),
            kind,
            tuple((j,) for j in group),
            chunk,
            Origin.CROSS_PARTITION,
            deps=deps,
            scope=scope,
        )
        self.tr.events.append(e)
        for g in group:
            self.last[g] = (e.id,)

    def restore(self, distributed):
        """Two packing transposes in a batch, composite three-term output.
        Rotations use the local single-digit template as a cost proxy.
        """
        p = self.p if distributed else 1
        mapping = transpose_plan(N, p, L)
        cp = CeriumParams(P=1, logN=13, L=L)
        u = N * N * L // p

        def add(name, ops, memory, repeat=1):
            cost = self.rates.time(ops, memory)
            self.compute(name, repeat * cost, repeat * memory, True, repeat * ops)

        # Initial monomial and normalization fused into adjacent butterflies.
        for phase, components in [(0, 2), (1, 4)]:
            remote = int(log2(p))
            for level in range(13):
                j = level if phase == 0 else level - (13 - remote)
                cross = 0 <= j < remote
                if cross:
                    peers = mapping["partners"][phase * remote + j]
                    for g, h in enumerate(peers):
                        if g < h:
                            self.comm(
                                (g, h),
                                Collective.ALLGATHER,
                                components * u * WORD,
                                "transpose",
                            )
                # Local stage shares two reads between the pair of outputs.
                # Split butterflies each read the local and received word.
                add(
                    "butterfly",
                    components * u,
                    (3 if cross else 2) * components * u * WORD,
                )
            if phase == 0:
                rotate = _primitive(cp, "rotate")
                # Charge one key switch per vector, even for the identity.
                cnt = 2 * N // p
                add(
                    "automorphism",
                    cnt * (rotate.adds + rotate.mults) + 2 * u,
                    cnt * rotate.hbm_bytes,
                )
        add("assemble", 3 * u, 9 * u * WORD)
        relin = _primitive(cp, "relin")
        add(
            "relinearize", N // p * (relin.adds + relin.mults), N // p * relin.hbm_bytes
        )


def evaluate(
    layout,
    encrypted,
    t,
    p,
    *,
    rows=1,
    distributed=True,
    rates=Rates(),
    d=1024,
    net=None,
):
    """Row-sharded PT×CT or square CT×CT, all outputs have two components.

    Grid columns gather input bands; row groups combine their partials.
    Distributed restoration routes the first two raw planes by column
    according to transpose_plan, the other two to the final row owners.
    The resulting chunk sizes are equal for every owner.
    """
    if p not in (1, 2, 4, 8) or rows < 1 or p % rows or t <= 0 or N % t:
        raise ValueError("unsupported grid or token count")
    if encrypted and (t != N or rows != 1):
        raise ValueError("compare encrypted products only for a square inner split")
    cols = p // rows
    graph = _Graph(p, rates)
    stages, counts = producer(layout, N // rows, N // cols, t, encrypted, rates, d)
    input_row = (
        WORD
        * L
        * ((N + t) if layout == "coeff" else (2 if layout == "paired" else 4) * t)
    )
    for j in range(cols):
        graph.comm(
            tuple(range(j, p, cols)), Collective.ALLGATHER, input_row * N // p, "input"
        )
    for label, us, bytes_ in stages:
        graph.compute(label, us, bytes_)
    convert = layout == "coeff" and encrypted
    if convert and not distributed:
        graph.restore(False)
    send_buffer = counts["partial"] // (2 if convert and not distributed else 1)
    if convert and distributed:
        # Consecutive chunks: two permuted column bands and two row bands.
        # Pack directly into their reduction destinations.
        mapping = transpose_plan(N, p, L)
        assert sorted(mapping["input_owners"]) == list(range(p))
    for i in range(rows):
        graph.comm(
            tuple(range(i * cols, (i + 1) * cols)),
            Collective.REDUCESCATTER,
            send_buffer // cols,
            "partial",
        )
    if convert and distributed:
        graph.restore(True)
    net = net or NetConfig(
        compare_ring_protocols=True, allgather="nccl_like", reducescatter="nccl_like"
    )
    r = schedule(graph.tr, net)
    times = dict.fromkeys(("producer", "restore", "input", "partial", "transpose"), 0.0)
    traffic = dict.fromkeys(("input", "partial", "transpose"), 0)
    for i in critical_path(r):
        e = r.event(i)
        times[e.scope] += r.end[i] - r.start[i]
    for e in graph.tr.comm_events:
        traffic[e.scope] += r.timings[e.id].wire_bytes
    assert abs(sum(times.values()) - r.makespan) < 1e-5
    assert (
        len(
            {
                sum(
                    t.volume.send[t.group.index(g)]
                    for t in r.timings.values()
                    if g in t.group
                )
                for g in range(p)
            }
        )
        == 1
    )
    return dict(
        layout=layout,
        product="ctct" if encrypted else "ptct",
        tokens=t,
        gpus=p,
        rows=rows,
        cols=cols,
        restore_mode=("distributed" if distributed else "local") if convert else "none",
        d=d if layout != "coeff" else "",
        **counts,
        restore_ops=graph.restore_ops,
        owners="-".join(map(str, mapping["input_owners"]))
        if convert and distributed
        else "",
        protocols=" ".join(
            sorted({t.protocol + "/" + t.algorithm for t in r.timings.values()})
        ),
        restore_rounds=mapping["rounds"] if convert and distributed else 0,
        hbm_GiB=graph.hbm / 2**30,
        restore_hbm_GiB=graph.restore_hbm / 2**30,
        sent_MiB=sum(traffic.values()) / p / MIB,
        **{k + "_MiB": v / p / MIB for k, v in traffic.items()},
        **{k + "_ms": v / 1000 for k, v in times.items()},
        calls=len(graph.tr.comm_events),
        total_ms=r.makespan / 1000,
    )
