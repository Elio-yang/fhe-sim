"""Confidential-computing knobs and what the switch sees (PLAN Section 4.8).

All of this is a cost model chosen by us, seeded by one published measurement: under
confidential computing, NCCL all-reduce on 4 B200 GPUs drops from 185 to 156 GB/s and
NVLS is unavailable (asad2026blackwell, PLAN 2.7).
"""

from dataclasses import dataclass
from typing import Dict

from simfhe.multigpu.events import PayloadKind

CC_BW_FACTOR_B200 = 156.0 / 185.0


@dataclass(frozen=True)
class SecurityConfig:
    """
    cc_mode: links are encrypted (confidential computing).
    cc_bw_factor: encrypted link bandwidth relative to plain. Default 156 / 185, so a
      bandwidth-bound collective slows down as the published 4-GPU all-reduce did.
    crypto_latency_us: extra latency per algorithm step on an encrypted link
      (default 0; swept).
    nvls_in_cc: what-if: in-switch multicast and reduction stay available under CC
      (on real systems they are not).
    fhe_flows_exempt: what-if: ciphertext flows skip link encryption, since they are
      already encrypted; switch features then stay available too.
    """

    cc_mode: bool = False
    cc_bw_factor: float = CC_BW_FACTOR_B200
    crypto_latency_us: float = 0.0
    nvls_in_cc: bool = False
    fhe_flows_exempt: bool = False

    def link_encrypted(self) -> bool:
        """Whether an FHE collective's bytes are encrypted on the link."""
        return self.cc_mode and not self.fhe_flows_exempt

    def switch_features_available(self) -> bool:
        """Whether in-switch multicast / reduction (NVLS-like) may be used."""
        return (not self.cc_mode) or self.nvls_in_cc or self.fhe_flows_exempt


def payload_bytes(volume) -> Dict[str, int]:
    """Bytes the GPUs put on the fabric by payload kind: what the switch sees.

    For pure FHE traffic every real byte is ciphertext residues and the rest is zero
    padding; plaintext is 0.
    """
    sent, real = sum(volume.send), sum(volume.send_real)
    return {
        PayloadKind.CIPHERTEXT.value: real,
        PayloadKind.ZERO_PAD.value: sent - real,
        PayloadKind.PLAINTEXT.value: 0,
    }
