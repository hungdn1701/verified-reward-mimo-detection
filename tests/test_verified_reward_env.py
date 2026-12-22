"""Tests for the CRC-16-verified reward env (journal W1)."""

from __future__ import annotations

import numpy as np
import pytest

from dqn_mimo.envs.mimo_env import MIMODetectionEnv, PENALTY_PER_COST
from dqn_mimo.envs.verified_reward_env import (
    CRC_BITS,
    DATA_BITS,
    VerifiedRewardEnv,
    VerifiedRewardEnvMixed,
    crc16_bits,
    crc_ok,
)
from dqn_mimo.rewards.crc_reward import RewardHistory

ENV_KW = dict(n_rx=16, n_tx=8, snr_db=5.0, csi_error_var=0.1, channel_model="rayleigh", max_steps=3)


def test_crc16_matches_eval_only_implementation():
    """Training env must use bit-identical CRC to evaluate_crc_verified.py."""
    eval_mod = pytest.importorskip(
        "evaluate_crc_verified",
        reason="repo-root eval script not importable in this runner",
    )
    rng = np.random.default_rng(7)
    for _ in range(20):
        data = rng.integers(0, 2, size=DATA_BITS)
        assert np.array_equal(crc16_bits(data), eval_mod.crc16_bits(data))


def test_payload_structure_and_parity():
    env = VerifiedRewardEnv(**ENV_KW)
    rng = np.random.default_rng(0)
    info_bits = rng.integers(0, 2, size=env._ldpc_k)
    cw = env._encode(info_bits)
    # data bits pass through, CRC section is CRC-16 over them
    assert np.array_equal(cw[:DATA_BITS], info_bits[:DATA_BITS])
    assert np.array_equal(cw[DATA_BITS : DATA_BITS + CRC_BITS], crc16_bits(cw[:DATA_BITS]))
    assert crc_ok(cw)
    # parity from the same LDPC P matrix -> zero syndrome
    assert np.all(env._ldpc_code.syndrome(cw) == 0)
    env.close()


@pytest.mark.parametrize("action", [0, 4])
def test_verified_reward_and_info(action):
    env = VerifiedRewardEnv(reward_mode="verified", history_mode="verified", **ENV_KW)
    obs, _ = env.reset(seed=3)
    obs, reward, _, _, info = env.step(action)
    assert "verified_pass" in info
    base = 1.0 if info["verified_pass"] else -0.5
    assert reward == pytest.approx(base - PENALTY_PER_COST * info["cost"])
    # exact delivery implies both checks pass
    if float(info["ber"]) == 0.0:
        assert info["verified_pass"]
    # verified never exceeds syndrome pass
    assert int(info["verified_pass"]) <= int(info["crc_pass"])
    # observation history slot reflects the verified event
    assert obs[4 + 4] == pytest.approx(float(info["verified_pass"]))
    env.close()


def test_syndrome_mode_keeps_base_reward():
    env = VerifiedRewardEnv(reward_mode="syndrome", history_mode="syndrome", **ENV_KW)
    env.reset(seed=3)
    obs, reward, _, _, info = env.step(0)
    base = 1.0 if info["crc_pass"] else -0.5
    assert reward == pytest.approx(base - PENALTY_PER_COST * info["cost"])
    assert obs[4 + 4] == pytest.approx(float(info["crc_pass"]))
    env.close()


def test_rng_stream_matched_to_base_env():
    """CRC payload must not perturb channel/noise draws (matched seeds)."""
    env_a = VerifiedRewardEnv(**ENV_KW)
    env_b = MIMODetectionEnv(**ENV_KW)
    env_a.reset(seed=11)
    env_b.reset(seed=11)
    np.testing.assert_allclose(env_a._H_true, env_b._H_true)
    _, _, _, _, info_a = env_a.step(0)
    _, _, _, _, info_b = env_b.step(0)
    # same draws afterwards too (H unchanged, next pilot/noise consumed equally)
    np.testing.assert_allclose(env_a._H_est, env_b._H_est)
    assert info_a["snr_db"] == info_b["snr_db"]
    env_a.close()
    env_b.close()


def test_mixed_env_randomizes_and_reports_verified():
    env = VerifiedRewardEnvMixed(
        n_rx=16,
        n_tx=8,
        sigma2_e_range=(0.0, 1.5),
        snr_db_range=(-5.0, 10.0),
        channel_models=("rayleigh", "umi_los"),
        max_steps=2,
        reward_mode="verified",
        history_mode="verified",
    )
    env.reset(seed=5)
    sigmas = set()
    for ep in range(3):
        env.reset()
        sigmas.add(round(env.csi_error_var, 6))
        _, _, _, _, info = env.step(0)
        assert "verified_pass" in info
    assert len(sigmas) > 1  # per-episode randomization active
    env.close()


def test_reward_history_replace_last():
    h = RewardHistory(window=3)
    h.update(True)
    assert h.get_history_vector()[-1] == 1.0
    h.replace_last(False)
    assert h.get_history_vector()[-1] == 0.0
    assert list(h.get_history_vector()[:-1]) == [0.0, 0.0]
