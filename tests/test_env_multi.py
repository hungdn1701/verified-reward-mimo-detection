"""Tests for multi-env variants (MIMODetectionEnvMulti, MIMODetectionEnvMixed)."""

import numpy as np
from dqn_mimo.envs.mimo_env import MIMODetectionEnvMulti, MIMODetectionEnvMixed, OBS_DIM


def test_multi_env_randomizes():
    env = MIMODetectionEnvMulti(
        n_rx=16, n_tx=8, sigma2_e_range=(0.0, 1.0), snr_db_range=(0.0, 10.0)
    )
    sigmas, snrs = [], []
    for ep in range(20):
        env.reset(seed=ep)
        sigmas.append(env.csi_error_var)
        snrs.append(env.snr_db)
    assert np.std(sigmas) > 0.1
    assert np.std(snrs) > 1.0
    assert all(0.0 <= s <= 1.0 for s in sigmas)
    assert all(0.0 <= s <= 10.0 for s in snrs)
    env.close()


def test_multi_env_obs_shape():
    env = MIMODetectionEnvMulti(n_rx=16, n_tx=8)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    env.close()


def test_mixed_env_randomizes_channel_model():
    env = MIMODetectionEnvMixed(n_rx=16, n_tx=8, channel_models=("rayleigh", "umi_nlos", "umi_los"))
    models = set()
    for ep in range(30):
        env.reset(seed=ep)
        models.add(env.channel_model)
    assert len(models) > 1, "MIMODetectionEnvMixed should sample multiple channel models"
    env.close()
