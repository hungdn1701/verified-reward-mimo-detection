"""Ground-truth endpoint accounting for JWCN R1 evaluation evidence."""

from __future__ import annotations

import numpy as np
import pytest

from dqn_mimo.envs.verified_reward_env import VerifiedRewardEnv


def _environment() -> VerifiedRewardEnv:
    return VerifiedRewardEnv(
        n_rx=4,
        n_tx=2,
        n_code=48,
        snr_db=5.0,
        csi_error_var=0.1,
        channel_model="rayleigh",
        max_steps=1,
        covariance_mode="diagonal",
        reward_mode="verified",
        history_mode="verified",
        crc_width=8,
    )


def test_error_metrics_separate_data_information_and_coded_bits_exactly():
    env = _environment()
    try:
        transmitted = np.zeros(48, dtype=int)
        decoded = transmitted.copy()
        decoded[[0, 20, 30]] = 1

        metrics = env._packet_error_metrics(decoded, transmitted)

        assert env.data_bits == 16
        assert env._ldpc_k == 24
        assert metrics == {
            "coded_bit_errors": 3,
            "coded_ber": 3 / 48,
            "information_bit_errors": 2,
            "information_ber": 2 / 24,
            "data_bit_errors": 1,
            "data_ber": 1 / 16,
        }
    finally:
        env.close()


@pytest.mark.parametrize("action", [0, 4])
def test_step_exposes_counts_not_transmitted_ground_truth_arrays(action):
    env = _environment()
    try:
        env.reset(seed=100_010_000)
        _, _, terminated, truncated, info = env.step(action)

        assert terminated
        assert not truncated
        assert info["coded_bit_errors"] == round(info["ber"] * 48)
        assert info["coded_ber"] == info["ber"]
        assert 0 <= info["data_bit_errors"] <= info["information_bit_errors"]
        assert info["information_bit_errors"] <= info["coded_bit_errors"]
        assert info["information_ber"] == info["information_bit_errors"] / 24
        assert info["data_ber"] == info["data_bit_errors"] / 16
        assert "transmitted_bits" not in info
        assert "codeword" not in info
    finally:
        env.close()
