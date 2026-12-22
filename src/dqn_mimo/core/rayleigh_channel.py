"""
Rayleigh Fading Channel Model.

Extracted from LDPCQuantum/channels/noise_models.py.
Used by both P1 (turbo NN) and P2 (DQN) for MIMO channel modeling.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class RayleighFadingChannel:
    """Rayleigh flat fading channel for MIMO systems.

    Each channel coefficient h ~ CN(0, 1) (i.i.d. Rayleigh fading).

    Attributes:
        num_tx: Number of transmit antennas.
        num_rx: Number of receive antennas.
    """

    def __init__(self, num_tx: int, num_rx: int) -> None:
        self.num_tx = num_tx
        self.num_rx = num_rx

    def generate_channel(
        self,
        rng: np.random.Generator | None = None,
    ) -> NDArray[np.complex128]:
        """Generate i.i.d. Rayleigh fading channel matrix H.

        Args:
            rng: Random generator.

        Returns:
            Channel matrix H of shape (num_rx, num_tx), entries ~ CN(0, 1).
        """
        if rng is None:
            rng = np.random.default_rng()

        return (
            rng.standard_normal((self.num_rx, self.num_tx))
            + 1j * rng.standard_normal((self.num_rx, self.num_tx))
        ) / np.sqrt(2)

    def transmit(
        self,
        x: NDArray,
        H: NDArray[np.complex128],
        snr_db: float,
        rng: np.random.Generator | None = None,
    ) -> tuple[NDArray, float]:
        """Transmit signal through Rayleigh fading channel.

        y = H @ x + n, where n ~ CN(0, σ²I).

        Args:
            x: Transmitted signal, shape (num_tx,) or (num_tx, block_len).
            H: Channel matrix, shape (num_rx, num_tx).
            snr_db: SNR in dB (per receive antenna).
            rng: Random generator.

        Returns:
            Tuple of (received signal y, noise_variance σ²).
        """
        if rng is None:
            rng = np.random.default_rng()

        snr_linear = 10 ** (snr_db / 10)
        signal_power = np.mean(np.abs(x) ** 2) if x.size > 0 else 1.0
        noise_variance = signal_power / snr_linear

        noise = np.sqrt(noise_variance / 2) * (
            rng.standard_normal(H.shape[0] if x.ndim == 1 else (H.shape[0], x.shape[1]))
            + 1j * rng.standard_normal(H.shape[0] if x.ndim == 1 else (H.shape[0], x.shape[1]))
        )

        y = H @ x + noise
        return y, noise_variance
