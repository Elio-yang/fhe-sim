"""Numbers the report quotes (paper Section 3). If a model change moves one of these,
update the report too and say so in the commit.

- Table 3: per-collective NCCL ring latency / data / total, the NVLS total, and
  NCCL's pick, at P = 8 on 8 x B200 (L = 51).
- Compute replication: per-GPU speedup and total-op growth of one key switch.
"""

import pytest

from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.events import Collective, CommEvent, Origin
from simfhe.multigpu.lowering import Trace, agg_ks, bcast_ks, rescale
from simfhe.netsim.analytic import NetConfig, SwitchFeatures, time_collective


def one(op, P=8):
    tr = Trace(CeriumParams(P=P))
    op(tr, tr.ciphertext(51))
    return tr


TABLE3 = {
    # name: (ring latency, ring data, ring total, NVLS total, NCCL pick), in us
    "bcast_ag": (45.1, 17.8, 62.9, 58.5, "switch_multicast"),
    "agg_rs": (45.1, 35.6, 80.7, 92.0, "ring"),
    "rescale_ag": (45.1, 5.1, 50.2, 34.6, "switch_multicast"),
    "merged_ar": (78.4, 32.4, 110.8, 48.4, "switch_reduce"),
}


def table3_events():
    full = tuple(range(51))
    return {
        "bcast_ag": one(lambda t, c: bcast_ks(t, c)).comm_events[0],
        "agg_rs": one(lambda t, c: agg_ks(t, c)).comm_events[0],
        "rescale_ag": one(lambda t, c: rescale(t, c)).comm_events[0],
        "merged_ar": CommEvent.from_rank_limbs(
            0, range(8), Collective.ALLREDUCE, [[full] * 8], 262144, Origin.AGG_KS
        )[0],
    }


@pytest.mark.parametrize("name", sorted(TABLE3))
def test_table3(name):
    ev = table3_events()[name]
    lat, data, total, nvls, pick = TABLE3[name]
    ring = time_collective(ev, NetConfig())
    sw = time_collective(ev, NetConfig(switch=SwitchFeatures(F1=True, F2=True)))
    nl = time_collective(
        ev,
        NetConfig(
            allgather="nccl_like", reducescatter="nccl_like", allreduce="nccl_like"
        ),
    )
    assert round(ring.latency_us, 1) == lat
    assert round(ring.bandwidth_us, 1) == data
    assert round(ring.time_us, 1) == total
    assert round(sw.time_us, 1) == nvls
    assert nl.algorithm == pick


def _ops(P, op):
    tr = one(op, P)
    per = {}
    for e in tr.compute_events:
        per[e.gpu] = per.get(e.gpu, 0) + e.mults + e.adds
    return max(per.values()), sum(per.values())


@pytest.mark.parametrize(
    "op, expect",
    [
        # bcast KS: per-GPU speedup and total-op growth at P = 2 / 4 / 8.
        (lambda t, c: bcast_ks(t, c), [(1.66, 1.19), (2.53, 1.57), (3.32, 2.33)]),
        # agg KS over 8 giant steps.
        (
            lambda t, c: agg_ks(t, c, giant_steps=8),
            [(1.88, 1.06), (3.40, 1.17), (4.53, 1.73)],
        ),
    ],
    ids=["bcast", "agg_g8"],
)
def test_compute_replication(op, expect):
    m1, t1 = _ops(1, op)
    got = []
    for P in (2, 4, 8):
        m, t = _ops(P, op)
        got.append((round(m1 / m, 2), round(t / t1, 2)))
    assert got == expect
