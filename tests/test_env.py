"""Test production env."""

import warnings
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from dqn_mimo.envs.mimo_env import MIMODetectionEnv, OBS_DIM, N_ACTIONS


def test_env_conforms_spec():
    env = MIMODetectionEnv(n_rx=16, n_tx=8, snr_db=5.0, csi_error_var=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        check_env(env)
    env.close()


def test_obs_shape_and_dtype():
    env = MIMODetectionEnv(n_rx=16, n_tx=8)
    obs, _ = env.reset(seed=42)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.all((obs >= -5) & (obs <= 5))
    env.close()


def test_oracle_csi_feature_mode_removed():
    with pytest.raises(AssertionError, match="oracle"):
        MIMODetectionEnv(n_rx=16, n_tx=8, csi_feature_mode="oracle")


def test_pilot_residual_replaces_configured_sigma_feature():
    env_clean = MIMODetectionEnv(n_rx=16, n_tx=8, snr_db=5.0, csi_error_var=0.0)
    env_noisy = MIMODetectionEnv(n_rx=16, n_tx=8, snr_db=5.0, csi_error_var=2.0)
    obs_clean, _ = env_clean.reset(seed=7)
    obs_noisy, _ = env_noisy.reset(seed=7)
    assert obs_clean.shape == (10,)
    assert obs_noisy[0] > obs_clean[0]
    env_clean.close()
    env_noisy.close()


def test_step_returns_valid():
    env = MIMODetectionEnv(n_rx=16, n_tx=8)
    env.reset(seed=42)
    for action in range(N_ACTIONS):
        obs, r, term, trunc, info = env.step(action)
        assert obs.shape == (OBS_DIM,)
        assert isinstance(info["crc_pass"], bool)
        assert info["cost"] in [1, 2, 3]
        # BER must be present and in [0, 1]
        assert "ber" in info, "info dict missing 'ber' key"
        assert 0.0 <= info["ber"] <= 1.0
    env.close()


def test_turbo_actions_are_not_manually_masked():
    env = MIMODetectionEnv(n_rx=16, n_tx=8, csi_error_var=2.0)
    env.reset(seed=42)
    assert np.all(env.action_masks() == 1)
    _, _, _, _, info = env.step(4)
    assert info["action"] == 4
    assert info["cost"] == 3
    env.close()


def test_n_uses_is_half_code_mult():
    """QPSK: n_uses = code_mult // 2 = 3 for default code_mult=6."""
    env = MIMODetectionEnv(n_rx=16, n_tx=8, code_mult=6)
    assert env._n_uses == 3, f"Expected n_uses=3 for QPSK, got {env._n_uses}"
    env.close()


def test_episode_terminates():
    env = MIMODetectionEnv(n_rx=16, n_tx=8, max_steps=5)
    env.reset()
    for _ in range(4):
        _, _, term, _, _ = env.step(0)
        assert not term
    _, _, term, _, _ = env.step(0)
    assert term
    env.close()


def test_encoded_codeword_is_valid():
    """After encoding bug fix, all generated codewords must satisfy syndrome=0."""
    env = MIMODetectionEnv(n_rx=16, n_tx=8)
    env._rng = np.random.default_rng(42)
    for _ in range(20):
        info_bits = env._rng.integers(0, 2, size=env._ldpc_k)
        codeword = env._encode(info_bits)
        syndrome = env._ldpc_code.syndrome(codeword)
        assert np.all(syndrome == 0)
    env.close()


def test_perfect_csi_high_snr_pass_rate():
    """Sanity: SNR=15dB perfect CSI → near 100% pass."""
    env = MIMODetectionEnv(n_rx=16, n_tx=8, snr_db=15.0, csi_error_var=0.0, max_steps=50)
    env.reset(seed=42)
    n_pass = 0
    for _ in range(50):
        _, _, _, _, info = env.step(0)
        n_pass += int(info["crc_pass"])
    assert n_pass >= 45
    env.close()
