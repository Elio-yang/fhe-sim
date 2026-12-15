"""Compare K-sharded slot and coefficient GEMMs at the output exchange.

Both layouts reduce every final row block to the same rank. A CT-CT
coefficient reduction delivers raw planes, before packing transposes,
relinearization, and rescaling. The model charges collective service only.
All counts assume prearranged inputs, real values, and canonical residues.
Run python -m experiments.gemm_placement from the simulator root.
"""

import argparse
from math import ceil

from experiments.common import out_dir, write_csv
from experiments.switch_budget import budget_net
from simfhe.multigpu.cerium_params import CeriumParams
from simfhe.multigpu.events import Collective, CommEvent, Origin
from simfhe.netsim.analytic import NetConfig, time_collective
from simfhe.netsim.budget import SwitchBudget
from simfhe.workloads.slot_gemm import slot_gemm

MIB = 2**20
N = 8192
P = 8
LIMBS = 2
WORD = 4


def plan(layout, encrypted_left, tokens, n=N, p=P, limbs=LIMBS):
    """[N,N] x [N,tokens], p owners each holding N/p result rows.

    One owner-aligned strip is one complete row per destination for the
    coefficient layout, or one group of H columns for BSGS at D=N/p.
    """
    if not (n >= p >= 2 and n % p == 0 and n & (n - 1) == 0 and p & (p - 1) == 0):
        raise ValueError("need a power-of-two degree and a compatible group")
    if tokens <= 0 or n % tokens or (encrypted_left and tokens != n):
        raise ValueError("token count must divide N; four-plane product needs t=N")
    if limbs < 1:
        raise ValueError("need an active prime")
    per = limbs * WORD
    base = dict(
        N=n,
        ranks=p,
        limbs=limbs,
        tokens=tokens,
        product="ctct" if encrypted_left else "ptct",
        layout=layout,
    )
    if layout in ("slots", "paired"):
        packing = 2 if layout == "paired" else 1
        # Each owner gets exactly one D-row block, including any tail slots.
        s = slot_gemm(
            n,
            n,
            ceil(tokens / packing),
            n=n,
            p=p,
            limbs=limbs,
            encrypted_left=encrypted_left,
            token_sharded=False,
            tile=n // p,
            row_blocks=1,
        )
        assert s["row_tiles"] == p and s["partial_ct"] == s["padded_ct"]
        size = s["buffer_bytes"]
        data = dict(
            operand_bytes=s["operand_bytes"],
            rotations=s["rotations"],
            baby=s["baby"],
            giant=s["giant"],
            products=s["products"],
            relinearizations=s["relinearizations"],
            slot_ct=s["partial_ct"],
            strips=s["column_tiles"],
        )
    elif layout == "coefficient":
        # PT x CT: N x t right rows have N mask and t body coefficients.
        # CT x CT: complementary input orientations, four separate N x N planes.
        size = per * (4 * n * n if encrypted_left else n * (n + tokens))
        left = (2 if encrypted_left else 1) * n * n // p
        right = (n + tokens) * n // p
        data = dict(operand_bytes=(left + right) * per, strips=n // p)
    else:
        raise ValueError("unknown layout")
    return dict(**base, **data, buffer_bytes=size, sent_bytes=size * (p - 1) // p)


def exchange(row, max_bytes, profile="expanded"):
    """Fill a tile with whole owner-aligned strips, serialize the calls."""
    n, p, total, parts = (row[k] for k in ("N", "ranks", "buffer_bytes", "strips"))
    strip = total // parts
    if total % parts or strip % (p * WORD) or max_bytes < strip:
        raise ValueError("need one integral strip of words across all ranks")
    per = min(parts, max_bytes // strip)
    full, tail = divmod(parts, per)
    cfg = NetConfig(
        compare_ring_protocols=profile != "simple", reducescatter="nccl_like"
    )
    if profile == "switch":
        cfg = budget_net(cfg, SwitchBudget(), "fallback")
    elif profile not in ("simple", "expanded"):
        raise ValueError(profile)
    cp = CeriumParams(logN=n.bit_length() - 1, P=p, prime_bits=28)
    assert cp.int_add_fits(p)
    latency = transfer = sent = 0
    choices = []
    for count, width in [(full, per), (int(bool(tail)), tail)]:
        if not count:
            continue
        ev = CommEvent(
            0,
            tuple(range(p)),
            Collective.REDUCESCATTER,
            tuple((i,) for i in range(p)),
            strip * width // p,
            Origin.CROSS_PARTITION,
        )
        t = time_collective(ev, cfg, cp)
        latency += count * t.latency_us
        transfer += count * t.bandwidth_us
        sent += count * t.wire_bytes // p
        choices.append(f"{count}x {t.algorithm}/{t.protocol}")
    assert sent == row["sent_bytes"]
    return dict(
        **row,
        profile=profile,
        max_MiB=max_bytes / MIB,
        largest_MiB=per * strip / MIB,
        calls=full + bool(tail),
        choices=" + ".join(choices),
        startup_us=latency,
        transfer_us=transfer,
        total_us=latency + transfer,
    )


def sweep():
    for ctct in (False, True):
        for layout in ("slots", "paired", "coefficient"):
            for t in [N] if ctct else [2**i for i in range(3, 14)]:
                row = plan(layout, ctct, t)
                for cap in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
                    if cap * MIB < row["buffer_bytes"] // row["strips"]:
                        continue
                    for mode in ("simple", "expanded", "switch"):
                        yield exchange(row, cap * MIB, mode)


def blocking():
    """Separate input reuse and grouping from the output transfer."""
    for d in [128, 256, 512, 1024]:
        for g in (1, 2, 4):
            stats = slot_gemm(
                N,
                N,
                N,
                n=N,
                p=P,
                limbs=LIMBS,
                tile=d,
                row_blocks=g,
                encrypted_left=True,
                token_sharded=True,
            )
            yield dict(N=N, ranks=P, **stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out")
    path = out_dir("gemm_placement", cli.parse_args().out)
    write_csv(path / "exchange.csv", sweep())
    write_csv(path / "blocking.csv", blocking())
