"""MIMO System with 1-bit ADCs and QPSK modulation — forward pipeline.

Convention (từ notation_dictionary.md):
    N = num_rx = số antenna tại base station
    K = num_tx = số user (single-antenna each)
    H = channel matrix, shape (N, K), entries ~ CN(0, 1)
    s = QPSK symbols, shape (K,), values ∈ {(±1±j)/√2}
    y = received signal = H @ s + noise, shape (N,)
    y_q = quantized signal (1-bit ADC), shape (N,) complex
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
from dqn_mimo.core.rayleigh_channel import RayleighFadingChannel
from dqn_mimo.core.adc import quantize_1bit
from dqn_mimo.core.modulation import modulate_qpsk, demodulate_qpsk_hard
from dqn_mimo.mimo.detectors import MMSEDetector, MRCDetector


@dataclass
class MIMOConfig:
    """System configuration. Defaults = ICOIN 2026 paper."""

    num_rx: int = 64  # N
    num_tx: int = 16  # K
    snr_db: float = 16.0
    adc_bits: int = 1


class MIMOSystem:
    """End-to-end MIMO: bits → QPSK → channel → 1-bit ADC → quantized signal."""

    def __init__(self, config: MIMOConfig | None = None) -> None:
        self.cfg = config or MIMOConfig()
        self.channel = RayleighFadingChannel(num_tx=self.cfg.num_tx, num_rx=self.cfg.num_rx)
        self._mmse = MMSEDetector(n_rx=self.cfg.num_rx, n_tx=self.cfg.num_tx)
        self._mrc = MRCDetector(n_rx=self.cfg.num_rx, n_tx=self.cfg.num_tx)

    def generate_channel(self, rng: np.random.Generator) -> NDArray:
        """Generate Rayleigh fading channel H, shape (N, K)."""
        return self.channel.generate_channel(rng=rng)

    @staticmethod
    def modulate(bits: NDArray) -> NDArray:
        """QPSK: bits shape (2K,) → complex symbols shape (K,)."""
        return modulate_qpsk(bits)

    @staticmethod
    def demodulate(symbols: NDArray) -> NDArray:
        """Hard decision: symbols (K,) → bits (2K,)."""
        return demodulate_qpsk_hard(symbols)

    def transmit_and_quantize(self, s, H, rng):
        """s (K complex QPSK) → y = Hs+n → 1-bit ADC → y_q. Returns (y_q, noise_var)."""
        y, noise_var = self.channel.transmit(s, H, self.cfg.snr_db, rng=rng)
        y_q = quantize_1bit(y.real, noise_variance=noise_var) + 1j * quantize_1bit(
            y.imag, noise_variance=noise_var
        )
        return y_q, noise_var

    def run_one_frame(self, rng, H=None, detector="mmse"):
        """Convenience: full QPSK frame → dict with bits, s, y_q, bits_hat, ber."""
        K = self.cfg.num_tx
        if H is None:
            H = self.generate_channel(rng)

        # 2K information bits per frame (QPSK: 2 bits/symbol × K symbols)
        bits = rng.integers(0, 2, 2 * K)
        s = self.modulate(bits)
        y_q, noise_var = self.transmit_and_quantize(s, H, rng)

        if detector == "mmse":
            llr = self._mmse.detect(y_q, H, noise_var)
        elif detector == "mrc":
            llr = self._mrc.detect(y_q, H, noise_var)
        else:
            raise ValueError(f"Unknown detector: {detector}")

        # Hard decision from LLR: negative LLR → bit 1
        bits_hat = (llr < 0).astype(int)
        return {
            "bits": bits,
            "s": s,
            "H": H,
            "y_q": y_q,
            "noise_var": noise_var,
            "llr": llr,
            "bits_hat": bits_hat,
            "ber": float(np.mean(bits_hat != bits)),
        }
