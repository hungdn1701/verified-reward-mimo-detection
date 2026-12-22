"""
AWGN Channel Model with BPSK modulation.

Extracted from LDPCQuantum/channels/noise_models.py (classical portion only).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class AWGNChannel:
    """Additive White Gaussian Noise channel with BPSK modulation.

    Maps: codeword bits {0,1} → BPSK {+1,-1} → y = x + noise → LLR.

    Attributes:
        snr_db: Signal-to-noise ratio in dB (Eb/N0).
    """

    def __init__(self, snr_db: float) -> None:
        self.snr_db = snr_db
        self._ebno = 10 ** (snr_db / 10)
        self.noise_variance = 1.0 / (2.0 * self._ebno)

    def transmit(
        self,
        codeword: NDArray[np.int_],
        rng: np.random.Generator | None = None,
    ) -> NDArray[np.float64]:
        """Transmit codeword through AWGN channel, return LLR values.

        Args:
            codeword: Binary codeword {0, 1} of length n.
            rng: Random generator.

        Returns:
            Channel LLR values (positive → bit 0, negative → bit 1).
        """
        if rng is None:
            rng = np.random.default_rng()

        # BPSK: 0 → +1, 1 → -1
        x = 1.0 - 2.0 * codeword.astype(float)
        noise = rng.normal(0, np.sqrt(self.noise_variance), size=len(codeword))
        y = x + noise

        # LLR = 2y/σ² = 4·Eb/N0·y
        llr = 2.0 * y / self.noise_variance
        return llr
