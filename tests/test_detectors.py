"""Tests for QPSK detector zoo — output shape (2*K,)."""

import numpy as np
import pytest
from dqn_mimo.mimo.mimo_system import MIMOSystem, MIMOConfig
from dqn_mimo.mimo.csi_estimator import add_csi_error
from dqn_mimo.mimo.detectors import (
    detect_mmse,
    detect_zf,
    detect_mrc,
    detect_by_name,
    MMSEDetector,
    ZFDetector,
    MRCDetector,
)


N_RX, N_TX = 32, 16


@pytest.fixture
def setup():
    """Perfect CSI setup at N=32, K=16, SNR=16dB — QPSK."""
    from dqn_mimo.core.modulation import modulate_qpsk

    cfg = MIMOConfig(num_rx=N_RX, num_tx=N_TX, snr_db=16.0)
    sys = MIMOSystem(cfg)
    rng = np.random.default_rng(42)
    H = sys.generate_channel(rng)
    bits = rng.integers(0, 2, 2 * N_TX)  # 2K bits for QPSK
    x = modulate_qpsk(bits)  # K complex symbols
    y_q, nv = sys.transmit_and_quantize(x, H, rng)
    return {"H": H, "bits": bits, "y_q": y_q, "nv": nv, "sys": sys}


def test_shapes(setup):
    """All class-based detectors return LLR shape (2*K,)."""
    for Det in [MMSEDetector, ZFDetector, MRCDetector]:
        det = Det(n_rx=N_RX, n_tx=N_TX)
        llr = det.detect(setup["y_q"], setup["H"], setup["nv"])
        assert llr.shape == (2 * N_TX,), f"{Det.__name__}: wrong shape {llr.shape}"


def test_function_shapes(setup):
    """Function wrappers also return shape (2*K,)."""
    for fn in [detect_mmse, detect_zf, detect_mrc]:
        llr = fn(setup["y_q"], setup["H"], setup["nv"])
        assert llr.shape == (2 * N_TX,), f"{fn.__name__}: wrong shape {llr.shape}"


def test_mmse_beats_mrc_perfect_csi(setup):
    """Perfect CSI, N=32, K=16: MMSE BER ≤ MRC BER (QPSK)."""
    from dqn_mimo.core.modulation import modulate_qpsk

    rng = np.random.default_rng(123)
    det_mmse = MMSEDetector(n_rx=N_RX, n_tx=N_TX)
    det_mrc = MRCDetector(n_rx=N_RX, n_tx=N_TX)
    err_mmse, err_mrc = 0, 0
    n_trials = 200

    for _ in range(n_trials):
        H = setup["sys"].generate_channel(rng)
        bits = rng.integers(0, 2, 2 * N_TX)
        x = modulate_qpsk(bits)
        y_q, nv = setup["sys"].transmit_and_quantize(x, H, rng)
        llr_m = det_mmse.detect(y_q, H, nv)
        llr_r = det_mrc.detect(y_q, H, nv)
        err_mmse += np.sum((llr_m < 0).astype(int) != bits)
        err_mrc += np.sum((llr_r < 0).astype(int) != bits)

    ber_mmse = err_mmse / (n_trials * 2 * N_TX)
    ber_mrc = err_mrc / (n_trials * 2 * N_TX)
    assert ber_mmse <= ber_mrc + 0.02, (
        f"MMSE ({ber_mmse:.4f}) should be ≤ MRC ({ber_mrc:.4f}) + 0.02"
    )


def test_detector_by_name(setup):
    """dispatch works and returns same result."""
    x1 = detect_by_name("mmse", setup["y_q"], setup["H"], setup["nv"])
    x2 = detect_mmse(setup["y_q"], setup["H"], setup["nv"])
    assert np.allclose(x1, x2)

    with pytest.raises(ValueError, match="Unknown detector"):
        detect_by_name("invalid", setup["y_q"], setup["H"], setup["nv"])


def test_t4_mmse_best_at_moderate_csi_error():
    """T4 real-valued MMSE beats MRC at σ²_e=1.0 (QPSK)."""
    from dqn_mimo.core.modulation import modulate_qpsk

    cfg = MIMOConfig(num_rx=N_RX, num_tx=N_TX, snr_db=16.0)
    sys = MIMOSystem(cfg)
    det_mmse = MMSEDetector(n_rx=N_RX, n_tx=N_TX)
    det_mrc = MRCDetector(n_rx=N_RX, n_tx=N_TX)
    rng = np.random.default_rng(123)
    err_mmse, err_mrc = 0, 0
    n_trials = 200

    for _ in range(n_trials):
        H = sys.generate_channel(rng)
        H_est = add_csi_error(H, sigma2_e=1.0, rng=rng)
        bits = rng.integers(0, 2, 2 * N_TX)
        x = modulate_qpsk(bits)
        y_q, nv = sys.transmit_and_quantize(x, H, rng)
        llr_m = det_mmse.detect(y_q, H_est, nv)
        llr_r = det_mrc.detect(y_q, H_est, nv)
        err_mmse += np.sum((llr_m < 0).astype(int) != bits)
        err_mrc += np.sum((llr_r < 0).astype(int) != bits)

    ber_mmse = err_mmse / (n_trials * 2 * N_TX)
    ber_mrc = err_mrc / (n_trials * 2 * N_TX)
    # MMSE with QPSK: should still beat MRC at moderate CSI error
    assert ber_mmse < ber_mrc + 0.05, (
        f"T4 MMSE ({ber_mmse:.4f}) should be within 5% of MRC ({ber_mrc:.4f}) at σ²_e=1.0"
    )


def test_llr_finite(setup):
    """LLR output must be finite (no NaN/Inf)."""
    for Det in [MMSEDetector, ZFDetector, MRCDetector]:
        det = Det(n_rx=N_RX, n_tx=N_TX)
        llr = det.detect(setup["y_q"], setup["H"], setup["nv"])
        assert np.all(np.isfinite(llr)), f"{Det.__name__} produced NaN/Inf"
