"""Tests for UMi channel environments — QPSK."""

import numpy as np
from dqn_mimo.envs.mimo_env import MIMODetectionEnv, OBS_DIM


def test_env_umi_nlos():
    env = MIMODetectionEnv(n_rx=16, n_tx=8, snr_db=5.0, csi_error_var=0.1, channel_model="umi_nlos")
    obs, _ = env.reset(seed=42)
    assert obs.shape == (OBS_DIM,)
    obs, r, _, _, info = env.step(0)
    assert isinstance(info["crc_pass"], bool)
    assert "ber" in info
    env.close()


def test_env_umi_los_crossover_ber_level():
    """BER-level: MRC should be competitive with MMSE under UMi LOS + high σ²_e (QPSK)."""
    from dqn_mimo.core.umi_channel import create_channel
    from dqn_mimo.core.adc import quantize_1bit
    from dqn_mimo.core.modulation import modulate_qpsk
    from dqn_mimo.mimo.detectors import MMSEDetector, MRCDetector

    N, K = 16, 8
    det_mmse = MMSEDetector(n_rx=N, n_tx=K)
    det_mrc = MRCDetector(n_rx=N, n_tx=K)
    ch = create_channel(K, N, model="umi_los")
    rng = np.random.default_rng(42)

    mmse_err, mrc_err, total = 0, 0, 0
    for _ in range(300):
        H = ch.generate_channel(rng)
        delta = np.sqrt(0.5) * (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape))
        H_est = H + delta  # σ²_e = 0.5
        bits = rng.integers(0, 2, 2 * K)  # QPSK: 2K bits
        x = modulate_qpsk(bits)  # K complex symbols
        y, nv = ch.transmit(x, H, 5.0, rng)
        y_q = quantize_1bit(y.real, nv) + 1j * quantize_1bit(y.imag, nv)

        llr_mmse = det_mmse.detect(y_q, H_est, nv)  # (2K,) LLRs
        llr_mrc = det_mrc.detect(y_q, H_est, nv)  # (2K,) LLRs
        mmse_err += np.sum((llr_mmse < 0).astype(int) != bits)
        mrc_err += np.sum((llr_mrc < 0).astype(int) != bits)
        total += 2 * K

    ber_mmse = mmse_err / total
    ber_mrc = mrc_err / total
    # Under UMi LOS + high CSI error, MRC should be competitive (within 5% of MMSE or better)
    assert ber_mrc <= ber_mmse + 0.05, (
        f"UMi LOS σ²_e=0.5: MRC BER ({ber_mrc:.4f}) should be ≤ MMSE BER ({ber_mmse:.4f}) + 0.05"
    )
