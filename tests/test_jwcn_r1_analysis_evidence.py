"""Semantic raw-to-aggregate checks for JWCN R1 reviewer analyses."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from dqn_mimo.experiments.jwcn_r1_analysis import validate_evaluation_payloads
from dqn_mimo.experiments.jwcn_r1_evaluation import EvaluationTrace, episode_stream_seed
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import EvaluationRunSpec
from dqn_mimo.experiments.provenance import load_frozen_protocol


ROOT = Path(__file__).resolve().parents[1]


def _spec() -> EvaluationRunSpec:
    return EvaluationRunSpec(
        plan_id="jwcn-r1-e1-v1",
        policy_kind="dqn",
        variant_id="v8",
        fixed_action=None,
        training_seed=0,
        evaluation_seed=10_001,
        channel_model="rayleigh",
        sigma2_e=0.1,
        snr_db=5.0,
        n_tx=8,
        covariance_mode="diagonal",
        episodes=2,
        packets_per_episode=2,
        requested_by_groups=("core_primary",),
    )


def _payloads() -> tuple[dict, dict]:
    trace = EvaluationTrace(
        n_actions=5,
        n_code=48,
        n_information=24,
        n_data=8,
        packets_per_episode=2,
    )
    packet_inputs = (
        (
            {
                "ber": 0.0,
                "coded_bit_errors": 0,
                "information_bit_errors": 0,
                "data_bit_errors": 0,
                "crc_pass": True,
                "verified_pass": True,
                "cost": 1,
                "executed_work": {
                    "detector_calls": 1,
                    "bp_passes": 1,
                    "bp_inner_iterations_total": 2,
                    "linear_solve_calls": 1,
                    "linear_solve_2n_rx_calls": 1,
                    "receiver_model_builds": 1,
                    "observation_assemblies": 2,
                    "controller_inference_calls": 1,
                    "controller_dense_multiply_accumulates": 5_056,
                    "controller_bias_additions": 133,
                    "controller_relu_evaluations": 128,
                },
            },
            0.95,
            0,
        ),
        (
            {
                "ber": 2 / 48,
                "coded_bit_errors": 2,
                "information_bit_errors": 1,
                "data_bit_errors": 1,
                "crc_pass": True,
                "verified_pass": True,
                "cost": 2,
                "executed_work": {
                    "detector_calls": 2,
                    "bp_passes": 2,
                    "bp_inner_iterations_total": 5,
                    "linear_solve_calls": 2,
                    "linear_solve_2n_rx_calls": 2,
                    "receiver_model_builds": 2,
                    "observation_assemblies": 2,
                    "controller_inference_calls": 1,
                    "controller_dense_multiply_accumulates": 5_056,
                    "controller_bias_additions": 133,
                    "controller_relu_evaluations": 128,
                },
            },
            -0.6,
            3,
        ),
    )
    for episode_index in range(2):
        trace.start_episode(
            episode_index=episode_index,
            stream_seed=episode_stream_seed(10_001, episode_index),
            reset_work={
                "condition_number_svd_calls": 1,
                "condition_number_svd_rows": 16,
                "condition_number_svd_columns": 8,
                "pilot_residual_evaluations": 1,
                "pilot_length_symbols": 8,
                "pilot_receiver_model_builds": 1,
                "pilot_covariance_eigendecomposition_2n_rx_calls": 0,
                "initial_observation_assemblies": 1,
            },
        )
        for info, reward, action in packet_inputs:
            trace.record_packet(action=action, reward=reward, info=info)
        trace.finish_episode()
    return {"run_id": _spec().run_id, "trace": trace.as_dict()}, {
        "run_id": _spec().run_id,
        "summary": trace.summary(),
    }


def test_raw_episode_metrics_are_rederived_and_aggregate_is_cross_checked():
    protocol, _ = load_frozen_protocol(ROOT)
    raw, aggregate = _payloads()

    record = validate_evaluation_payloads(
        protocol=protocol,
        spec=_spec(),
        raw=raw,
        aggregate=aggregate,
    )

    assert record.run_id == _spec().run_id
    assert record.n_code == 48
    assert record.n_information == 24
    assert record.n_data == 8
    assert len(record.episodes) == 2
    first = record.episodes[0]
    assert first.episode_index == 0
    assert first.metrics["tps"] == pytest.approx(0.5)
    assert first.metrics["false_accept_rate"] == pytest.approx(0.5)
    assert first.metrics["mean_reward_per_packet"] == pytest.approx(0.175)
    assert first.metrics["mean_bp_inner_iterations_per_packet"] == pytest.approx(3.5)
    assert first.packet_work_totals["controller_dense_multiply_accumulates"] == 10_112
    assert first.reset_work["condition_number_svd_calls"] == 1
    assert record.aggregate_summary["false_accept_count"] == 2
    assert record.aggregate_summary["mean_action_cost_per_packet"] == pytest.approx(1.5)


def test_episode_cached_metric_tamper_is_rejected():
    protocol, _ = load_frozen_protocol(ROOT)
    raw, aggregate = _payloads()
    raw["trace"]["episodes"][0]["tps"] = 0.123

    with pytest.raises(ValueError, match="episode 0.tps mismatch"):
        validate_evaluation_payloads(
            protocol=protocol,
            spec=_spec(),
            raw=raw,
            aggregate=aggregate,
        )


def test_aggregate_tamper_is_rejected():
    protocol, _ = load_frozen_protocol(ROOT)
    raw, aggregate = _payloads()
    aggregate["summary"]["coded_ber"] += 0.01

    with pytest.raises(ValueError, match="aggregate.summary.coded_ber mismatch"):
        validate_evaluation_payloads(
            protocol=protocol,
            spec=_spec(),
            raw=raw,
            aggregate=aggregate,
        )


def test_packet_array_length_and_stream_identity_are_enforced():
    protocol, _ = load_frozen_protocol(ROOT)
    raw, aggregate = _payloads()
    broken_length = deepcopy(raw)
    broken_length["trace"]["episodes"][0]["packet_outcomes"]["actions"].pop()
    with pytest.raises(ValueError, match="packet array length"):
        validate_evaluation_payloads(
            protocol=protocol,
            spec=_spec(),
            raw=broken_length,
            aggregate=aggregate,
        )

    broken_seed = deepcopy(raw)
    broken_seed["trace"]["episodes"][1]["stream_seed"] += 1
    with pytest.raises(ValueError, match="stream_seed mismatch"):
        validate_evaluation_payloads(
            protocol=protocol,
            spec=_spec(),
            raw=broken_seed,
            aggregate=aggregate,
        )


def test_thirty_iteration_cap_is_enforced_from_raw_packet_work():
    protocol, _ = load_frozen_protocol(ROOT)
    raw, aggregate = _payloads()
    episode = raw["trace"]["episodes"][0]
    episode["packet_outcomes"]["bp_passes"][0] = 1
    episode["packet_outcomes"]["bp_inner_iterations"][0] = 31
    episode["bp_inner_iterations"] += 29

    with pytest.raises(ValueError, match="30 inner iterations per BP pass"):
        validate_evaluation_payloads(
            protocol=protocol,
            spec=_spec(),
            raw=raw,
            aggregate=aggregate,
        )
