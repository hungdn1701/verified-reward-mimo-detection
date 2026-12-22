"""Tests for CSI estimator."""

import numpy as np
import pytest
from dqn_mimo.core.rayleigh_channel import RayleighFadingChannel
from dqn_mimo.mimo.csi_estimator import add_csi_error, pilot_based_estimate


def test_gaussian_error_mse():
    """Measured MSE của Ĥ - H should match sigma2_e."""
    ch = RayleighFadingChannel(num_tx=16, num_rx=64)
    rng = np.random.default_rng(42)
    H = ch.generate_channel(rng=rng)
    for sigma2_e in [0.01, 0.05, 0.1, 0.5]:
        mses = []
        for _ in range(100):
            H_est = add_csi_error(H, sigma2_e, rng)
            mses.append(np.mean(np.abs(H_est - H) ** 2))
        measured = np.mean(mses)
        # Allow 15% tolerance for 100-sample MC
        assert abs(measured - sigma2_e) / sigma2_e < 0.15, (
            f"sigma2_e={sigma2_e}: measured {measured:.4f} too far from target"
        )


def test_pilot_snr_decreases_error():
    """Pilot SNR cao → MSE thấp."""
    ch = RayleighFadingChannel(num_tx=16, num_rx=64)
    rng = np.random.default_rng(42)
    mses = {}
    for snr_db in [0, 10, 20]:
        trials = []
        for _ in range(50):
            H = ch.generate_channel(rng=rng)
            H_ls, _ = pilot_based_estimate(H, snr_db, pilot_length=32, rng=rng)
            trials.append(np.mean(np.abs(H_ls - H) ** 2))
        mses[snr_db] = np.mean(trials)
    # Monotonic: MSE(0dB) > MSE(10dB) > MSE(20dB)
    assert mses[0] > mses[10] > mses[20]


def test_pilot_length_sufficient_rank():
    """pilot_length < K should raise."""
    ch = RayleighFadingChannel(num_tx=16, num_rx=64)
    rng = np.random.default_rng(42)
    H = ch.generate_channel(rng=rng)
    with pytest.raises(ValueError, match="pilot_length"):
        pilot_based_estimate(H, snr_db_pilot=10, pilot_length=8, rng=rng)
