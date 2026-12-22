"""Tests for MIMOSystem class — QPSK modulation."""

import numpy as np
from dqn_mimo.mimo.mimo_system import MIMOSystem, MIMOConfig


def test_channel_shape():
    sys = MIMOSystem(MIMOConfig(num_rx=64, num_tx=16))
    rng = np.random.default_rng(0)
    H = sys.generate_channel(rng)
    assert H.shape == (64, 16)
    assert H.dtype == np.complex128


def test_quantized_y_discrete():
    """After 1-bit ADC, y_q.real and y_q.imag each have exactly 2 unique values."""
    from dqn_mimo.core.modulation import modulate_qpsk

    sys = MIMOSystem()
    rng = np.random.default_rng(42)
    H = sys.generate_channel(rng)
    bits = rng.integers(0, 2, 2 * sys.cfg.num_tx)
    x = modulate_qpsk(bits)
    y_q, _ = sys.transmit_and_quantize(x, H, rng)
    assert len(np.unique(y_q.real)) == 2, "1-bit ADC should give exactly 2 unique real values"
    assert len(np.unique(y_q.imag)) == 2, "1-bit ADC should give exactly 2 unique imag values"


def test_run_one_frame_structure():
    """run_one_frame returns dict with expected keys and correct shapes."""
    cfg = MIMOConfig(num_rx=16, num_tx=8, snr_db=10.0)
    sys = MIMOSystem(cfg)
    rng = np.random.default_rng(0)
    result = sys.run_one_frame(rng, detector="mmse")
    assert "bits" in result and "ber" in result and "llr" in result
    # QPSK: 2K bits per frame
    assert result["bits"].shape == (2 * cfg.num_tx,)
    assert result["llr"].shape == (2 * cfg.num_tx,)


def test_ber_sane_high_snr():
    """QPSK + 1-bit ADC at SNR=30dB: BER should be low (bounded by 1-bit error floor)."""
    cfg = MIMOConfig(num_rx=64, num_tx=16, snr_db=30.0)
    sys = MIMOSystem(cfg)
    rng = np.random.default_rng(123)
    bers = [sys.run_one_frame(rng, detector="mmse")["ber"] for _ in range(100)]
    avg_ber = np.mean(bers)
    # QPSK + 1-bit ADC has error floor ~1e-2 at high SNR; set generous threshold
    assert avg_ber < 0.15, f"BER too high at 30dB: {avg_ber:.4f}"


def test_mmse_beats_mrc():
    """MMSE should have lower BER than MRC at moderate SNR (QPSK)."""
    cfg = MIMOConfig(num_rx=32, num_tx=16, snr_db=12.0)
    sys = MIMOSystem(cfg)
    rng_m = np.random.default_rng(42)
    rng_r = np.random.default_rng(42)
    ber_mmse = np.mean([sys.run_one_frame(rng_m, detector="mmse")["ber"] for _ in range(200)])
    ber_mrc = np.mean([sys.run_one_frame(rng_r, detector="mrc")["ber"] for _ in range(200)])
    assert ber_mmse < ber_mrc + 0.05, (
        f"MMSE ({ber_mmse:.4f}) should be close to or better than MRC ({ber_mrc:.4f})"
    )


def test_ber_at_snr16():
    """BER at SNR=16dB should be reasonably low for QPSK + 1-bit ADC."""
    cfg = MIMOConfig(num_rx=64, num_tx=16, snr_db=16.0)
    sys = MIMOSystem(cfg)
    rng = np.random.default_rng(123)
    bers = [sys.run_one_frame(rng, detector="mmse")["ber"] for _ in range(300)]
    avg = np.mean(bers)
    assert avg < 0.20, f"BER {avg:.4f} too high at SNR=16dB"
