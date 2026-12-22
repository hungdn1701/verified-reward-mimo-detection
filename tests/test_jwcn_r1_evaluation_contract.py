"""Frozen evaluation contracts for the JWCN R1 revision."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dqn_mimo.experiments.jwcn_r1_evaluation import (
    EvaluationTrace,
    build_evaluation_cell,
    controller_inference_work,
    episode_stream_seed,
    make_evaluation_environment,
    run_policy_evaluation,
    validate_evaluation_request,
)
from dqn_mimo.experiments.jwcn_r1_training import training_variants
from dqn_mimo.experiments.provenance import load_frozen_protocol


ROOT = Path(__file__).resolve().parents[1]


def test_cell_is_restricted_to_frozen_channel_sigma_snr_load_and_receiver_grids():
    protocol, _ = load_frozen_protocol(ROOT)
    variant = training_variants(protocol)["v8"]
    cell = build_evaluation_cell(
        protocol,
        variant,
        channel_model="umi_nlos",
        sigma2_e=0.3,
        snr_db=5.0,
        n_tx=8,
        covariance_mode="colored",
    )

    assert cell.as_dict() == {
        "channel_model": "umi_nlos",
        "covariance_mode": "colored",
        "crc_width": 16,
        "history_mode": "verified",
        "n_rx": 16,
        "n_tx": 8,
        "reward_mode": "verified",
        "sigma2_e": 0.3,
        "snr_db": 5.0,
        "variant_id": "v8",
    }

    invalid = (
        {"channel_model": "rician"},
        {"sigma2_e": 0.2},
        {"snr_db": 4.0},
        {"n_tx": 10},
        {"covariance_mode": "oracle"},
    )
    base = {
        "channel_model": "rayleigh",
        "sigma2_e": 0.1,
        "snr_db": 5.0,
        "n_tx": 8,
        "covariance_mode": "diagonal",
    }
    for override in invalid:
        with pytest.raises(ValueError):
            build_evaluation_cell(protocol, variant, **(base | override))


def test_table_grade_budget_and_stream_seed_cannot_be_silently_reduced():
    protocol, _ = load_frozen_protocol(ROOT)

    validate_evaluation_request(
        protocol,
        evaluation_seed=10_001,
        episodes=50,
        packets_per_episode=100,
        smoke=False,
    )
    with pytest.raises(ValueError, match="episodes"):
        validate_evaluation_request(
            protocol,
            evaluation_seed=10_001,
            episodes=2,
            packets_per_episode=100,
            smoke=False,
        )
    with pytest.raises(ValueError, match="packets_per_episode"):
        validate_evaluation_request(
            protocol,
            evaluation_seed=10_001,
            episodes=50,
            packets_per_episode=3,
            smoke=False,
        )
    with pytest.raises(ValueError, match="evaluation_seed"):
        validate_evaluation_request(
            protocol,
            evaluation_seed=7,
            episodes=1,
            packets_per_episode=1,
            smoke=True,
        )


def test_episode_stream_seed_is_policy_independent_and_nonoverlapping():
    first = [episode_stream_seed(10_001, index) for index in range(50)]
    repeated = [episode_stream_seed(10_001, index) for index in range(50)]
    second = [episode_stream_seed(20_001, index) for index in range(50)]

    assert first == repeated
    assert len(set(first + second)) == 100
    assert first[0] == 100_010_000
    with pytest.raises(ValueError, match="episode_index"):
        episode_stream_seed(10_001, 10_000)


def test_fixed_cell_environment_preserves_variant_and_receiver_contract():
    protocol, _ = load_frozen_protocol(ROOT)
    variant = training_variants(protocol)["crc8"]
    cell = build_evaluation_cell(
        protocol,
        variant,
        channel_model="umi_los",
        sigma2_e=1.0,
        snr_db=5.0,
        n_tx=6,
        covariance_mode="scalar",
    )
    env = make_evaluation_environment(protocol, cell, packets_per_episode=7)
    try:
        assert env.n_rx == 16
        assert env.n_tx == 6
        assert env.n_code == 48
        assert env.max_steps == 7
        assert env.channel_model == "umi_los"
        assert env.csi_error_var == 1.0
        assert env.snr_db == 5.0
        assert env.covariance_mode == "scalar"
        assert env.crc_width == 8
        assert env.reward_mode == "verified"
        assert env.history_mode == "verified"
        assert env._decoder.max_iter == 30
    finally:
        env.close()


def test_real_environment_keeps_packet_rng_matched_across_receiver_and_action_arms():
    protocol, _ = load_frozen_protocol(ROOT)
    variant = training_variants(protocol)["v8"]
    common = {
        "channel_model": "rayleigh",
        "sigma2_e": 0.1,
        "snr_db": 5.0,
        "n_tx": 8,
    }
    diagonal = make_evaluation_environment(
        protocol,
        build_evaluation_cell(
            protocol,
            variant,
            covariance_mode="diagonal",
            **common,
        ),
        packets_per_episode=1,
    )
    colored = make_evaluation_environment(
        protocol,
        build_evaluation_cell(
            protocol,
            variant,
            covariance_mode="colored",
            **common,
        ),
        packets_per_episode=1,
    )
    try:
        stream_seed = episode_stream_seed(10_001, 0)
        diagonal.reset(seed=stream_seed)
        colored.reset(seed=stream_seed)
        np.testing.assert_array_equal(diagonal._H_true, colored._H_true)
        np.testing.assert_array_equal(diagonal._H_est, colored._H_est)
        assert diagonal._rng.bit_generator.state == colored._rng.bit_generator.state

        diagonal.step(0)
        colored.step(4)
        assert diagonal._rng.bit_generator.state == colored._rng.bit_generator.state
    finally:
        diagonal.close()
        colored.close()


def test_trace_keeps_episode_outcomes_false_accepts_actions_and_executed_work():
    trace = EvaluationTrace(
        n_actions=5,
        n_code=48,
        n_information=24,
        n_data=8,
        packets_per_episode=2,
    )
    trace.start_episode(
        episode_index=0,
        stream_seed=100_010_000,
        reset_work={
            "condition_number_svd_calls": 1,
            "condition_number_svd_rows": 16,
            "condition_number_svd_columns": 8,
            "pilot_residual_evaluations": 1,
            "pilot_length_symbols": 8,
            "pilot_receiver_model_builds": 1,
            "pilot_covariance_eigendecomposition_2n_rx_calls": 1,
            "initial_observation_assemblies": 1,
        },
    )
    trace.record_packet(
        action=0,
        reward=-0.55,
        info={
            "crc_pass": True,
            "verified_pass": True,
            "ber": 3 / 48,
            "coded_bit_errors": 3,
            "information_bit_errors": 2,
            "data_bit_errors": 1,
            "cost": 1,
            "executed_work": {
                "detector_calls": 3,
                "bp_passes": 1,
                "bp_inner_iterations_total": 7,
                "linear_solve_calls": 3,
                "linear_solve_2n_rx_calls": 3,
                "linear_solve_2n_tx_calls": 0,
                "receiver_model_builds": 3,
                "receiver_covariance_eigendecomposition_2n_rx_calls": 3,
                "controller_inference_calls": 1,
                "controller_dense_multiply_accumulates": 5056,
                "controller_bias_additions": 133,
                "controller_relu_evaluations": 128,
                "observation_assemblies": 2,
            },
        },
    )
    trace.record_packet(
        action=4,
        reward=0.85,
        info={
            "crc_pass": True,
            "verified_pass": True,
            "ber": 0.0,
            "coded_bit_errors": 0,
            "information_bit_errors": 0,
            "data_bit_errors": 0,
            "cost": 3,
            "executed_work": {
                "detector_calls": 6,
                "bp_passes": 2,
                "bp_inner_iterations_total": 9,
            },
        },
    )
    trace.finish_episode()

    raw = trace.as_dict()
    summary = trace.summary()
    episode = raw["episodes"][0]
    assert episode["stream_seed"] == 100_010_000
    assert episode["packet_outcomes"]["bit_errors"] == [3, 0]
    assert episode["packet_outcomes"]["information_bit_errors"] == [2, 0]
    assert episode["packet_outcomes"]["data_bit_errors"] == [1, 0]
    assert episode["packet_outcomes"]["actions"] == [0, 4]
    assert episode["false_accept_count"] == 1
    assert summary["packets"] == 2
    assert summary["scr"] == 1.0
    assert summary["vsr"] == 1.0
    assert summary["tps"] == 0.5
    assert summary["coded_ber"] == pytest.approx(3 / 96)
    assert summary["information_ber"] == pytest.approx(2 / 48)
    assert summary["data_ber"] == pytest.approx(1 / 16)
    assert summary["information_block_success_rate"] == 0.5
    assert summary["data_payload_success_rate"] == 0.5
    assert summary["false_accept_count"] == 1
    assert summary["false_accept_information_count"] == 1
    assert summary["false_accept_data_count"] == 1
    assert summary["action_distribution"] == [0.5, 0.0, 0.0, 0.0, 0.5]
    assert summary["mean_action_cost_per_packet"] == 2.0
    assert summary["mean_detector_calls_per_packet"] == 4.5
    assert summary["mean_bp_passes_per_packet"] == 1.5
    assert summary["mean_bp_inner_iterations_per_packet"] == 8.0
    assert summary["mean_linear_solve_calls_per_packet"] == 1.5
    assert summary["mean_controller_inference_calls_per_packet"] == 0.5
    assert summary["mean_controller_dense_multiply_accumulates_per_packet"] == 2528.0
    assert summary["mean_observation_assemblies_per_packet"] == 1.0
    assert summary["total_condition_number_svd_calls"] == 1
    assert summary["mean_condition_number_svd_calls_per_episode"] == 1.0
    assert summary["amortized_condition_number_svd_calls_per_packet"] == 0.5
    assert episode["reset_work"]["pilot_residual_evaluations"] == 1
    assert episode["packet_outcomes"]["controller_inference_calls"] == [1, 0]


def test_controller_inference_work_comes_from_frozen_network_dimensions():
    protocol, _ = load_frozen_protocol(ROOT)

    assert controller_inference_work(protocol, policy_kind="fixed") == {
        "controller_inference_calls": 0,
        "controller_dense_multiply_accumulates": 0,
        "controller_bias_additions": 0,
        "controller_relu_evaluations": 0,
    }
    assert controller_inference_work(protocol, policy_kind="dqn") == {
        "controller_inference_calls": 1,
        "controller_dense_multiply_accumulates": 5056,
        "controller_bias_additions": 133,
        "controller_relu_evaluations": 128,
    }


class _MatchedFakeEnv:
    def __init__(self, packets_per_episode: int) -> None:
        self.action_space = type("ActionSpace", (), {"n": 5})()
        self.n_code = 48
        self._ldpc_k = 24
        self.data_bits = 8
        self.max_steps = packets_per_episode
        self.reset_seeds: list[int] = []
        self._step = 0

    def reset(self, seed=None):
        self.reset_seeds.append(int(seed))
        self._step = 0
        return np.array([seed % 17], dtype=np.float32), {}

    def step(self, action):
        self._step += 1
        done = self._step == self.max_steps
        info = {
            "crc_pass": action == 3,
            "verified_pass": action == 3,
            "ber": 0.0 if action == 3 else 0.25,
            "coded_bit_errors": 0 if action == 3 else 12,
            "information_bit_errors": 0 if action == 3 else 6,
            "data_bit_errors": 0 if action == 3 else 2,
            "cost": 2,
            "executed_work": {
                "detector_calls": 3,
                "bp_passes": 1,
                "bp_inner_iterations_total": 4,
            },
        }
        return np.array([self._step], dtype=np.float32), 0.9, done, False, info


def test_policy_evaluation_uses_same_episode_seeds_and_exact_packet_budget():
    env = _MatchedFakeEnv(packets_per_episode=3)
    trace = run_policy_evaluation(
        env,
        action_selector=lambda observation: 3,
        evaluation_seed=10_001,
        episodes=2,
        packets_per_episode=3,
    )

    assert env.reset_seeds == [100_010_000, 100_010_001]
    assert trace.summary()["packets"] == 6
    assert trace.summary()["completed_episodes"] == 2
    assert trace.summary()["tps"] == 1.0
