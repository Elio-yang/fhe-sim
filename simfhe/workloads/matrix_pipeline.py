"""Two-stream schedule of encrypted GEMM output tiles. No crypto timing fit.

Production time is an input to the sensitivity study. The producer may write
tile j only once the collective using slot j mod buffers has completed. The
network backend chooses a ring or switch separately for each message.
"""

from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.events import Collective, CommEvent, ComputeEvent, Origin
from simfhe.multigpu.lowering import Trace


def build_tiles(plan, cap, producer_us, buffers=2):
    """Build a trace with whole strips for each equal output owner.

    One virtual slot per destination represents a contiguous block of
    canonical uint32 residues. All product terms have been reduced locally.
    """
    p = plan["ranks"]
    n = plan["N"]
    width, rem = divmod(plan["buffer_bytes"], plan["strips"])
    if rem or width % (4 * p) or cap < width:
        raise ValueError("cap must fit a complete owner-aligned strip")
    if buffers not in (1, 2) or producer_us < 0:
        raise ValueError("expected one or two buffers and nonnegative duration")
    cp = CeriumParams(logN=n.bit_length() - 1, P=p, prime_bits=28)
    if not cp.int_add_fits(p):
        raise ValueError("unreduced sum exceeds uint32")
    tr = Trace(cp)
    group = tuple(range(p))
    pending = [None] * buffers
    chunk = cap // width
    for j, idx in enumerate(range(0, plan["strips"], chunk)):
        strips = min(chunk, plan["strips"] - idx)
        deps = () if pending[j % buffers] is None else (pending[j % buffers],)
        ready = []
        for r in group:
            ev = ComputeEvent(
                tr.new_id(),
                r,
                "product_tile",
                plan["limbs"],
                deps=deps,
                scope=f"matrix/{plan['layout']}/{j}",
                meta={"duration_us": producer_us * strips / plan["strips"]},
            )
            tr.events.append(ev)
            ready.append(ev.id)
        comm = CommEvent(
            tr.new_id(),
            group,
            Collective.REDUCESCATTER,
            tuple((i,) for i in group),
            width * strips // p,
            Origin.CROSS_PARTITION,
            scope=f"matrix/{plan['layout']}/{j}",
            deps=tuple(ready),
        )
        tr.events.append(comm)
        pending[j % buffers] = comm.id
    return tr
