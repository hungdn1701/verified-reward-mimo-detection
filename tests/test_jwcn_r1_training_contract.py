"""Frozen training-matrix tests for the JWCN R1 revision."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from dqn_mimo.envs.verified_reward_env import (
    VerifiedRewardEnvMixed,
    VerifiedRewardEnvVariableLoadMixed,
)
from dqn_mimo.experiments.provenance import load_frozen_protocol


ROOT = Path(__file__).resolve().parents[1]


def _training():
    return importlib.import_module("dqn_mimo.experiments.jwcn_r1_training")


def test_training_matrix_covers_core_crc_and_load_without_duplicate_crc16():
    training = _training()
    protocol, _ = load_frozen_protocol(ROOT)
    variants = training.training_variants(protocol)

    assert tuple(variants) == ("v8", "v8r", "s8c", "crc6", "crc8", "load_mixed")
    assert variants["v8"].crc_width == 16
    assert variants["v8"].serves_protocol_arms == ("core_v8", "crc16", "single_load")
    assert variants["crc6"].crc_width == 6
    assert variants["crc8"].crc_width == 8
    assert variants["load_mixed"].n_tx_values == (4, 8, 12)
    assert variants["load_mixed"].mixed_load


@pytest.mark.parametrize(
    ("variant", "reward_mode", "history_mode"),
    [
        ("v8", "verified", "verified"),
        ("v8r", "verified", "syndrome"),
        ("s8c", "syndrome", "syndrome"),
        ("crc6", "verified", "verified"),
        ("crc8", "verified", "verified"),
        ("load_mixed", "verified", "verified"),
    ],
)
def test_training_environment_matches_variant_contract(
    variant,
    reward_mode,
    history_mode,
):
    training = _training()
    protocol, _ = load_frozen_protocol(ROOT)
    env = training.make_training_environment(
        protocol, training.training_variants(protocol)[variant]
    )

    expected_class = (
        VerifiedRewardEnvVariableLoadMixed if variant == "load_mixed" else VerifiedRewardEnvMixed
    )
    assert isinstance(env, expected_class)
    assert env.reward_mode == reward_mode
    assert env.history_mode == history_mode
    assert env.n_rx == 16
    assert env.n_code == 48
    assert env.crc_width == training.training_variants(protocol)[variant].crc_width
    assert env._decoder.max_iter == 30
    assert env.covariance_mode == "diagonal"
    env.close()


def test_dqn_kwargs_are_read_from_frozen_protocol():
    training = _training()
    protocol, _ = load_frozen_protocol(ROOT)
    kwargs = training.dqn_kwargs(protocol)

    assert kwargs == {
        "learning_rate": 0.0001,
        "buffer_size": 50_000,
        "batch_size": 64,
        "learning_starts": 1_000,
        "train_freq": 4,
        "gradient_steps": 1,
        "target_update_interval": 500,
        "gamma": 0.0,
        "exploration_initial_eps": 1.0,
        "exploration_final_eps": 0.05,
        "exploration_fraction": 0.3,
        "policy_kwargs": {"net_arch": [64, 64]},
    }


def test_table_grade_training_budget_cannot_be_reduced():
    training = _training()
    protocol, _ = load_frozen_protocol(ROOT)

    training.validate_training_request(
        protocol,
        seed=0,
        timesteps=200_000,
        smoke=False,
    )
    with pytest.raises(ValueError, match="timesteps"):
        training.validate_training_request(
            protocol,
            seed=0,
            timesteps=100,
            smoke=False,
        )
    with pytest.raises(ValueError, match="seed"):
        training.validate_training_request(
            protocol,
            seed=99,
            timesteps=200_000,
            smoke=True,
        )


def test_training_trace_preserves_episode_endpoints_actions_load_and_work():
    training = _training()
    trace = training.TrainingTrace(n_actions=5)
    base_work = {
        "detector_calls": 3,
        "bp_passes": 1,
        "bp_inner_iterations_total": 7,
    }
    trace.record_step(
        action=0,
        reward=-0.55,
        done=False,
        info={
            "crc_pass": False,
            "verified_pass": False,
            "ber": 0.25,
            "executed_work": base_work,
        },
        n_tx=8,
    )
    trace.record_step(
        action=4,
        reward=0.85,
        done=True,
        info={
            "crc_pass": True,
            "verified_pass": True,
            "ber": 0.0,
            "executed_work": {
                "detector_calls": 6,
                "bp_passes": 2,
                "bp_inner_iterations_total": 9,
            },
        },
        n_tx=12,
    )

    raw = trace.as_dict()
    summary = trace.summary()
    assert raw["total_steps"] == 2
    assert len(raw["episodes"]) == 1
    assert raw["episodes"][0]["length"] == 2
    assert raw["episodes"][0]["action_counts"] == [1, 0, 0, 0, 1]
    assert summary["action_distribution"] == [0.5, 0.0, 0.0, 0.0, 0.5]
    assert summary["load_counts"] == {"8": 1, "12": 1}
    assert summary["scr"] == 0.5
    assert summary["vsr"] == 0.5
    assert summary["tps"] == 0.5
    assert summary["mean_detector_calls_per_packet"] == 4.5
    assert summary["mean_bp_passes_per_packet"] == 1.5
    assert summary["mean_bp_inner_iterations_per_packet"] == 8.0
