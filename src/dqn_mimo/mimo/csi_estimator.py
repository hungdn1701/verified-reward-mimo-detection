"""Imperfect CSI estimation models.

Two models — thầy yêu cầu "Gaussian error + pilot" trong T3-T4:

1. add_csi_error(H, sigma2_e, rng):
   Abstract model — Ĥ = H + E, E ~ CN(0, sigma2_e) per entry.
   Dùng cho fast experimentation, sigma2_e controllable.

2. pilot_based_estimate(H, snr_db_pilot, pilot_length, rng):
   Realistic — ước lượng LS từ pilot sequence.
   Sigma2_e thực nghiệm = 1 / (snr_db_pilot * pilot_length / K).

Relationship: pilot-based implies a specific sigma2_e given pilot config.
T3 dùng (1) cho training (control dễ). T5+ có thể chuyển sang (2) nếu cần.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def add_csi_error(
    H: NDArray,
    sigma2_e: float,
    rng: np.random.Generator,
) -> NDArray:
    """Add Gaussian error to perfect channel: Ĥ = H + E.

    E ~ CN(0, sigma2_e) per entry, i.i.d.

    Args:
        H: Perfect channel, shape (N, K), complex.
        sigma2_e: Error variance per entry (scalar).
        rng: Random generator.

    Returns:
        H_est: Noisy channel estimate, shape (N, K), complex.
    """
    N, K = H.shape
    # CN(0, sigma2_e) has variance sigma2_e → real/imag parts each have var sigma2_e/2
    E = np.sqrt(sigma2_e / 2) * (rng.standard_normal((N, K)) + 1j * rng.standard_normal((N, K)))
    return H + E


def pilot_based_estimate(
    H: NDArray,
    snr_db_pilot: float,
    pilot_length: int,
    rng: np.random.Generator,
) -> tuple[NDArray, float]:
    """LS channel estimation from pilot sequence.

    Setup:
        Y_p = H @ X_p + N_p, shape (N, pilot_length)
        X_p: orthogonal pilot matrix, K users × pilot_length symbols
        N_p: noise ~ CN(0, noise_var_pilot)

    Estimator:
        H_ls = Y_p @ X_p^H @ (X_p @ X_p^H)^{-1}

    For orthogonal pilots with X_p @ X_p^H = P_p * I:
        H_ls = (1/P_p) * Y_p @ X_p^H

    Effective sigma2_e of H_ls:
        sigma2_e_eff ≈ noise_var_pilot / P_p
                    = 1 / (SNR_linear × pilot_length) for P_p=pilot_length

    Args:
        H: True channel, shape (N, K).
        snr_db_pilot: Pilot SNR in dB.
        pilot_length: Number of pilot symbols per user.
                      Must be >= K for rank sufficiency.
        rng: Random generator.

    Returns:
        (H_ls, sigma2_e_effective): estimate and estimated error variance.
    """
    N, K = H.shape
    if pilot_length < K:
        raise ValueError(
            f"pilot_length ({pilot_length}) must be >= K ({K}) for LS to have full rank"
        )

    # Orthogonal pilots (QAM-like): each row has unit norm, different rows orthogonal
    # Đơn giản hóa: dùng random Gaussian thay vì DFT. Mean behavior tương tự.
    X_p = (
        rng.standard_normal((K, pilot_length)) + 1j * rng.standard_normal((K, pilot_length))
    ) / np.sqrt(2)
    # Pilot signal power ≈ pilot_length (mỗi user truyền pilot_length symbols, var 1)
    pilot_power = pilot_length

    # Noise scaling: SNR defined same way as transmit() in rayleigh_channel.py
    snr_linear = 10 ** (snr_db_pilot / 10)
    # Signal power per user per symbol ≈ 1 (Gaussian unit variance each)
    noise_var_pilot = 1.0 / snr_linear

    noise = np.sqrt(noise_var_pilot / 2) * (
        rng.standard_normal((N, pilot_length)) + 1j * rng.standard_normal((N, pilot_length))
    )

    Y_p = H @ X_p + noise

    # LS: H_ls = Y_p @ X_p^H @ (X_p @ X_p^H)^{-1}
    # Regularize inverse nếu pilot correlation cao
    XXh = X_p @ X_p.conj().T + 1e-8 * np.eye(K)
    H_ls = Y_p @ X_p.conj().T @ np.linalg.inv(XXh)

    # Estimated sigma2_e (analytical approximation):
    # Var(H_ls - H) per entry ≈ noise_var / pilot_power
    sigma2_e_effective = noise_var_pilot / pilot_power

    return H_ls, sigma2_e_effective
