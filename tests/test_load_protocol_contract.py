"""Protocol tests for the fixed-codeword dynamic-load study."""

from __future__ import annotations

import importlib

import pytest

from dqn_mimo.envs.mimo_env import MIMODetectionEnv


@pytest.mark.parametrize("n_tx", [4, 6, 8, 12])
def test_fixed_48_bit_codeword_maps_to_integral_qpsk_uses(n_tx):
    env = MIMODetectionEnv(
        n_rx=16,
        n_tx=n_tx,
        n_code=48,
        snr_db=5.0,
        csi_error_var=0.1,
        max_steps=1,
    )
    observation, _ = env.reset(seed=30_000 + n_tx)
    _, _, terminated, truncated, info = env.step(0)

    assert env.n_code == 48
    assert env._n_uses == 48 // (2 * n_tx)
    assert observation[2] == pytest.approx(n_tx / 16.0)
    assert info["codeword_hat"].shape == (48,)
    assert terminated and not truncated
    env.close()


def test_mixed_load_environment_samples_only_training_loads_with_fixed_code():
    mimo_env = importlib.import_module("dqn_mimo.envs.mimo_env")
    env = mimo_env.MIMODetectionEnvVariableLoadMixed(
        n_rx=16,
        n_tx_values=(4, 8, 12),
        n_code=48,
        sigma2_e_range=(0.0, 1.5),
        snr_db_range=(-5.0, 10.0),
        channel_models=("rayleigh", "umi_nlos", "umi_los"),
        max_steps=1,
    )
    sampled = set()
    for seed in range(24):
        observation, _ = env.reset(seed=40_000 + seed)
        sampled.add(env.n_tx)
        assert env.n_code == 48
        assert env._n_uses * 2 * env.n_tx == 48
        assert observation[2] == pytest.approx(env.n_tx / env.n_rx)

    assert sampled == {4, 8, 12}
    env.close()


def test_verified_mixed_load_keeps_same_8_data_plus_16_crc_payload():
    verified = importlib.import_module("dqn_mimo.envs.verified_reward_env")
    env = verified.VerifiedRewardEnvVariableLoadMixed(
        n_rx=16,
        n_tx_values=(4, 8, 12),
        n_code=48,
        crc_width=16,
        max_steps=1,
    )
    for seed in (50_001, 50_002, 50_003):
        env.reset(seed=seed)
        _, _, _, _, info = env.step(0)
        assert env._ldpc_k == 24
        assert env.data_bits == 8
        assert info["crc_width"] == 16
        assert info["data_bits"] == 8

    env.close()
