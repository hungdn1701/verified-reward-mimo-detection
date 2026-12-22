"""Executed-work contract for Reviewer 2.5 complexity accounting."""

from __future__ import annotations

import pytest
import numpy as np

from dqn_mimo.envs.mimo_env import ACTION_CONFIG, MIMODetectionEnv
from dqn_mimo.envs.verified_reward_env import VerifiedRewardEnv


@pytest.mark.parametrize("action", [0, 1, 2, 3, 4])
def test_environment_reports_detector_and_bp_work_without_changing_reward_cost(action):
    env = MIMODetectionEnv(
        n_rx=8,
        n_tx=4,
        n_code=24,
        snr_db=5.0,
        csi_error_var=0.1,
        max_steps=1,
    )
    env.reset(seed=62_500 + action)
    _, _, _, _, info = env.step(action)
    work = info["executed_work"]
    outer_cap = max(int(ACTION_CONFIG[action]["turbo_iters"]), 1)

    assert info["cost"] == ACTION_CONFIG[action]["cost"]
    assert work["channel_uses"] == env._n_uses
    assert 1 <= work["bp_passes"] <= outer_cap
    assert work["detector_calls"] == env._n_uses * work["bp_passes"]
    assert work["outer_pass_cap"] == outer_cap
    assert work["bp_iteration_cap_per_pass"] == 30
    assert len(work["bp_inner_iterations_per_pass"]) == work["bp_passes"]
    assert all(1 <= iterations <= 30 for iterations in work["bp_inner_iterations_per_pass"])
    assert work["bp_inner_iterations_total"] == sum(work["bp_inner_iterations_per_pass"])
    assert work["inner_early_stop_passes"] == sum(
        iterations < 30 for iterations in work["bp_inner_iterations_per_pass"]
    )
    assert work["outer_early_stop"] == (work["bp_passes"] < outer_cap)
    expected_large_solves = work["detector_calls"] if action in (0, 3, 4) else 0
    expected_small_solves = work["detector_calls"] if action == 1 else 0
    assert work["linear_solve_2n_rx_calls"] == expected_large_solves
    assert work["linear_solve_2n_tx_calls"] == expected_small_solves
    assert work["linear_solve_calls"] == expected_large_solves + expected_small_solves
    assert work["receiver_covariance_eigendecomposition_2n_rx_calls"] == work["detector_calls"]
    assert work["receiver_model_builds"] == work["detector_calls"]
    assert work["observation_assemblies"] == 1
    env.close()


def test_reset_reports_feature_work_and_caches_condition_number_per_coherence_block(
    monkeypatch,
):
    calls = 0
    original_svd = np.linalg.svd

    def counted_svd(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_svd(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", counted_svd)
    env = MIMODetectionEnv(n_rx=8, n_tx=4, n_code=24, max_steps=1)
    first, reset_info = env.reset(seed=71_001)
    singular_values = original_svd(env._H_est, compute_uv=False)
    expected_log_condition = np.log10(singular_values[0] / max(singular_values[-1], 1e-12) + 1e-9)
    assert first[1] == pytest.approx(np.clip(expected_log_condition, -5.0, 5.0))
    np.testing.assert_array_equal(first, env._get_obs())
    np.testing.assert_array_equal(first, env._get_obs())

    reset_work = reset_info["executed_reset_work"]
    assert calls == 1
    assert reset_work == {
        "condition_number_svd_calls": 1,
        "condition_number_svd_rows": 8,
        "condition_number_svd_columns": 4,
        "pilot_residual_evaluations": 1,
        "pilot_length_symbols": 4,
        "pilot_receiver_model_builds": 1,
        "pilot_covariance_eigendecomposition_2n_rx_calls": 1,
        "initial_observation_assemblies": 1,
    }

    env.step(0)
    assert calls == 1
    env.reset(seed=71_002)
    assert calls == 2
    env.close()


def test_verified_history_rebuild_is_counted_as_a_second_observation_assembly():
    env = VerifiedRewardEnv(n_rx=8, n_tx=4, n_code=48, max_steps=1)
    env.reset(seed=72_001)
    _, _, _, _, info = env.step(0)

    assert info["executed_work"]["observation_assemblies"] == 2
    env.close()
