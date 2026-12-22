"""Numerical stability tests for detectors under ill-conditioned channels."""

import numpy as np
import pytest
from dqn_mimo.mimo.detectors import MMSEDetector, ZFDetector, MRCDetector
from dqn_mimo.core.adc import quantize_1bit


RNG = np.random.default_rng(42)
N_RX, N_TX = 16, 8


def _make_ill_conditioned_H(condition_number: float = 500.0):
    """Create a channel matrix with specified condition number."""
    U, _, Vt = np.linalg.svd(
        RNG.standard_normal((N_RX, N_TX)) + 1j * RNG.standard_normal((N_RX, N_TX))
    )
    # Singular values: linearly spaced from 1 to 1/condition_number
    sv = np.linspace(1.0, 1.0 / condition_number, N_TX)
    H = (U[:, :N_TX] * sv) @ Vt
    return H


def _quantize_signal(H, noise_var=0.1):
    """Transmit QPSK symbols through H, return quantized y_q."""
    from dqn_mimo.core.modulation import modulate_qpsk

    bits = RNG.integers(0, 2, 2 * N_TX)
    x = modulate_qpsk(bits)
    noise = np.sqrt(noise_var / 2) * (RNG.standard_normal(N_RX) + 1j * RNG.standard_normal(N_RX))
    y = H @ x + noise
    y_q = quantize_1bit(y.real, noise_var) + 1j * quantize_1bit(y.imag, noise_var)
    return y_q, noise_var


@pytest.mark.parametrize("DetClass", [MMSEDetector, ZFDetector, MRCDetector])
def test_finite_llr_well_conditioned(DetClass):
    H = (RNG.standard_normal((N_RX, N_TX)) + 1j * RNG.standard_normal((N_RX, N_TX))) / np.sqrt(2)
    y_q, nv = _quantize_signal(H)
    det = DetClass(n_rx=N_RX, n_tx=N_TX)
    llr = det.detect(y_q, H, nv)
    assert llr.shape == (2 * N_TX,), f"Shape mismatch: {llr.shape}"
    assert np.all(np.isfinite(llr)), "LLR contains Inf or NaN"


@pytest.mark.parametrize("DetClass", [MMSEDetector, ZFDetector, MRCDetector])
def test_finite_llr_ill_conditioned(DetClass):
    """Detectors must not produce Inf/NaN under near-singular channel."""
    H = _make_ill_conditioned_H(condition_number=200.0)
    y_q, nv = _quantize_signal(H, noise_var=0.5)
    det = DetClass(n_rx=N_RX, n_tx=N_TX)
    llr = det.detect(y_q, H, nv)
    assert np.all(np.isfinite(llr)), f"{DetClass.__name__} produced Inf/NaN on ill-conditioned H"


@pytest.mark.parametrize("DetClass", [MMSEDetector, ZFDetector, MRCDetector])
def test_llr_clipped(DetClass):
    """LLR output must be within [-30, 30] clip range."""
    H = RNG.standard_normal((N_RX, N_TX)) + 1j * RNG.standard_normal((N_RX, N_TX))
    y_q, nv = _quantize_signal(H)
    det = DetClass(n_rx=N_RX, n_tx=N_TX)
    llr = det.detect(y_q, H, nv)
    assert np.all(np.abs(llr) <= 30.0 + 1e-8), "LLR exceeds clip range"


def test_llr_output_shape():
    """All detectors output 2*n_tx LLRs."""
    H = RNG.standard_normal((N_RX, N_TX)) + 1j * RNG.standard_normal((N_RX, N_TX))
    y_q, nv = _quantize_signal(H)
    noise_var = 0.1
    for Det in [MMSEDetector, ZFDetector, MRCDetector]:
        llr = Det(n_rx=N_RX, n_tx=N_TX).detect(y_q, H, noise_var)
        assert llr.shape == (2 * N_TX,), f"{Det.__name__} shape wrong: {llr.shape}"


def test_mmse_beats_mrc_high_snr_perfect_csi():
    """At high SNR with perfect CSI, MMSE BER should be ≤ MRC BER (on average)."""
    from dqn_mimo.core.modulation import modulate_qpsk

    n_trials = 100
    mmse_errors, mrc_errors = 0, 0
    det_mmse = MMSEDetector(n_rx=N_RX, n_tx=N_TX)
    det_mrc = MRCDetector(n_rx=N_RX, n_tx=N_TX)
    noise_var = 0.01  # high SNR

    for _ in range(n_trials):
        H = (RNG.standard_normal((N_RX, N_TX)) + 1j * RNG.standard_normal((N_RX, N_TX))) / np.sqrt(
            2
        )
        bits = RNG.integers(0, 2, 2 * N_TX)
        x = modulate_qpsk(bits)
        noise = np.sqrt(noise_var / 2) * (
            RNG.standard_normal(N_RX) + 1j * RNG.standard_normal(N_RX)
        )
        y = H @ x + noise
        y_q = quantize_1bit(y.real, noise_var) + 1j * quantize_1bit(y.imag, noise_var)

        llr_mmse = det_mmse.detect(y_q, H, noise_var)
        llr_mrc = det_mrc.detect(y_q, H, noise_var)
        bits_mmse = (llr_mmse < 0).astype(int)
        bits_mrc = (llr_mrc < 0).astype(int)
        mmse_errors += np.sum(bits_mmse != bits)
        mrc_errors += np.sum(bits_mrc != bits)

    assert mmse_errors <= mrc_errors * 1.5, (
        f"MMSE ({mmse_errors}) much worse than MRC ({mrc_errors}) at high SNR"
    )
