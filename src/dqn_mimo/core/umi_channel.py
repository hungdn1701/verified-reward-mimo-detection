"""3GPP UMi (Urban Micro) correlated channel model for 1-bit QPSK MIMO.

Contribution P2 vs P1: P1 (ICOIN) dùng Rayleigh iid. P2 thêm realistic
spatial correlation theo 3GPP TR 38.901 §7.7.1 (simplified).

Model: H = R_rx^{1/2} @ H_iid @ R_tx^{1/2}
    - H_iid: i.i.d. CN(0,1) entries (Rayleigh baseline)
    - R_rx: spatial correlation at BS (ULA, exponential model)
    - R_tx: spatial correlation at UE side (usually I for independent users)
    - LOS component: Rician K-factor (optional)

Exponential correlation model (widely used in 3GPP studies):
    R(i,j) = rho^|i-j|,  rho ∈ [0, 1)
    rho depends on antenna spacing and angular spread:
    - rho ≈ 0.0: uncorrelated (d >> λ or wide angular spread)
    - rho ≈ 0.5: moderate (UMi NLOS, d = λ/2)
    - rho ≈ 0.9: high (UMi LOS, narrow angular spread)

Reference: 3GPP TR 38.901 v16.1.0, §7.7.1
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import sqrtm


class UMiChannel:
    """3GPP UMi channel with spatial correlation at BS.

    Same interface as RayleighFadingChannel:
        generate_channel(rng) → H
        transmit(x, H, snr_db, rng) → (y, noise_var)
    """

    def __init__(
        self,
        num_tx: int,
        num_rx: int,
        rho_rx: float = 0.5,
        rho_tx: float = 0.0,
        k_factor_db: float | None = None,
        los_geometry: str = "common",
    ) -> None:
        """
        Args:
            num_tx: Number of transmit antennas (users).
            num_rx: Number of receive antennas (BS, ULA).
            rho_rx: BS spatial correlation coefficient ∈ [0, 1).
                    0.0 = uncorrelated (Rayleigh iid equivalent)
                    0.5 = UMi NLOS typical
                    0.9 = UMi LOS / high correlation
            rho_tx: UE spatial correlation (usually 0 for independent users).
            k_factor_db: Rician K-factor in dB (None = pure NLOS Rayleigh).
                         Typical LOS: 9 dB (3GPP UMi LOS).
            los_geometry: "common" = one AoA shared by all users (rank-one
                          stress cell); "per_user" = independent AoA per user
                          (standard multi-user LOS geometry, LOS component
                          rank min(K, N) almost surely).
        """
        self.num_tx = num_tx
        self.num_rx = num_rx
        self.rho_rx = rho_rx
        self.rho_tx = rho_tx
        self.k_factor_db = k_factor_db
        if los_geometry not in ("common", "per_user"):
            raise ValueError(f"Unknown los_geometry: {los_geometry}")
        self.los_geometry = los_geometry

        # Pre-compute correlation matrix square roots
        self._R_rx_sqrt = self._compute_corr_sqrt(num_rx, rho_rx)
        self._R_tx_sqrt = self._compute_corr_sqrt(num_tx, rho_tx)

        # Rician K-factor
        if k_factor_db is not None:
            self._k_linear = 10 ** (k_factor_db / 10)
        else:
            self._k_linear = None

    @staticmethod
    def _compute_corr_sqrt(n: int, rho: float) -> NDArray:
        """Compute R^{1/2} for exponential correlation model R(i,j) = rho^|i-j|."""
        if rho < 1e-6:
            return np.eye(n)
        R = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                R[i, j] = rho ** abs(i - j)
        R_sqrt = sqrtm(R)
        # sqrtm can return complex with tiny imag parts — take real
        return np.real(R_sqrt).astype(np.float64)

    def _steering_vector(self, aoa: float) -> NDArray:
        """Unit-norm ULA steering vector a(θ) = [1, e^{j2πd/λ sin(θ)}, ...]/√N."""
        d_over_lambda = 0.5  # half-wavelength spacing
        return np.exp(
            1j * 2 * np.pi * d_over_lambda * np.sin(aoa) * np.arange(self.num_rx)
        ) / np.sqrt(self.num_rx)

    def _generate_los_component(self, rng: np.random.Generator) -> NDArray:
        """Generate deterministic LOS component.

        "common": one AoA uniform in [-pi/3, pi/3] (60° sector) shared by
        all users → rank-one steering matrix (stress cell).
        "per_user": independent AoA per user in the same sector → each
        column is its own unit-norm steering vector (standard geometry).
        """
        if self.los_geometry == "per_user":
            aoas = rng.uniform(-np.pi / 3, np.pi / 3, size=self.num_tx)
            H_los = np.stack([self._steering_vector(a) for a in aoas], axis=1)
            return H_los
        aoa = rng.uniform(-np.pi / 3, np.pi / 3)
        a_rx = self._steering_vector(aoa)
        H_los = np.outer(a_rx, np.ones(self.num_tx))
        return H_los

    def generate_channel(self, rng: np.random.Generator | None = None) -> NDArray[np.complex128]:
        """Generate spatially correlated channel H.

        H = R_rx^{1/2} @ H_iid @ R_tx^{1/2}   (NLOS component)

        If Rician: H = sqrt(K/(K+1)) * H_LOS + sqrt(1/(K+1)) * H_NLOS
        """
        if rng is None:
            rng = np.random.default_rng()

        # NLOS: correlated Rayleigh
        H_iid = (
            rng.standard_normal((self.num_rx, self.num_tx))
            + 1j * rng.standard_normal((self.num_rx, self.num_tx))
        ) / np.sqrt(2)

        H_nlos = self._R_rx_sqrt @ H_iid
        if self.rho_tx > 1e-6:
            H_nlos = H_nlos @ self._R_tx_sqrt

        if self._k_linear is not None:
            # Rician: LOS + NLOS
            K = self._k_linear
            H_los = self._generate_los_component(rng)
            H = np.sqrt(K / (K + 1)) * H_los + np.sqrt(1 / (K + 1)) * H_nlos
        else:
            H = H_nlos

        return H

    def transmit(
        self,
        x: NDArray,
        H: NDArray[np.complex128],
        snr_db: float,
        rng: np.random.Generator | None = None,
    ) -> tuple[NDArray, float]:
        """Transmit signal: y = H @ x + n. Same interface as RayleighFadingChannel."""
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


# Pre-defined channel configurations matching 3GPP scenarios
CHANNEL_CONFIGS = {
    "rayleigh": {"rho_rx": 0.0, "rho_tx": 0.0, "k_factor_db": None},
    "umi_nlos_low": {"rho_rx": 0.3, "rho_tx": 0.0, "k_factor_db": None},
    "umi_nlos": {"rho_rx": 0.5, "rho_tx": 0.0, "k_factor_db": None},
    "umi_nlos_high": {"rho_rx": 0.7, "rho_tx": 0.0, "k_factor_db": None},
    "umi_los": {"rho_rx": 0.9, "rho_tx": 0.0, "k_factor_db": 9.0},
    # Standard-geometry LOS control cells (review 2026-07-12, R2.1):
    # per-user AoA (LOS component full-rank a.s.) at the stress cell's
    # correlation, and additionally at moderate NLOS-level correlation
    # ("commercial" cell). K-factor stays at the 3GPP UMi LOS median 9 dB.
    "umi_los_peruser": {
        "rho_rx": 0.9,
        "rho_tx": 0.0,
        "k_factor_db": 9.0,
        "los_geometry": "per_user",
    },
    "umi_los_commercial": {
        "rho_rx": 0.5,
        "rho_tx": 0.0,
        "k_factor_db": 9.0,
        "los_geometry": "per_user",
    },
}


def create_channel(
    num_tx: int,
    num_rx: int,
    model: str = "rayleigh",
    **kwargs,
) -> UMiChannel:
    """Factory function — create channel by name.

    Args:
        model: One of "rayleigh", "umi_nlos_low", "umi_nlos",
               "umi_nlos_high", "umi_los".
    """
    if model in CHANNEL_CONFIGS:
        config = {**CHANNEL_CONFIGS[model], **kwargs}
    else:
        raise ValueError(
            f"Unknown channel model: {model}. Available: {list(CHANNEL_CONFIGS.keys())}"
        )
    return UMiChannel(num_tx=num_tx, num_rx=num_rx, **config)
