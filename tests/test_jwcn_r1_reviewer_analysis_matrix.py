"""Synthetic full-plan coverage for every declared JWCN reviewer output."""

from __future__ import annotations

from pathlib import Path

from dqn_mimo.experiments.jwcn_r1_analysis import (
    AnalysisEpisode,
    EvaluationAnalysisRecord,
    load_analysis_plan,
)
from dqn_mimo.experiments.jwcn_r1_analysis_results import (
    build_primary_hypothesis_report,
)
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import (
    expand_evaluation_plan,
    load_evaluation_plan,
)
from dqn_mimo.experiments.jwcn_r1_reviewer_analysis import (
    build_declared_reviewer_outputs,
)
from dqn_mimo.experiments.jwcn_r1_training import training_variants
from dqn_mimo.experiments.provenance import load_frozen_protocol


ROOT = Path(__file__).resolve().parents[1]
WORK_ENDPOINTS = (
    "mean_action_cost_per_packet",
    "mean_detector_calls_per_packet",
    "mean_bp_passes_per_packet",
    "mean_bp_inner_iterations_per_packet",
    "mean_linear_solve_calls_per_packet",
    "mean_linear_solve_2n_rx_calls_per_packet",
    "mean_linear_solve_2n_tx_calls_per_packet",
    "mean_receiver_model_builds_per_packet",
    "mean_receiver_covariance_eigendecomposition_2n_rx_calls_per_packet",
    "mean_controller_inference_calls_per_packet",
    "mean_controller_dense_multiply_accumulates_per_packet",
    "mean_controller_bias_additions_per_packet",
    "mean_controller_relu_evaluations_per_packet",
    "mean_observation_assemblies_per_packet",
)


def test_every_frozen_reviewer_output_has_an_exact_synthetic_matrix_coverage():
    protocol, protocol_digest = load_frozen_protocol(ROOT)
    evaluation_plan, evaluation_plan_digest = load_evaluation_plan(ROOT)
    runs = expand_evaluation_plan(protocol, evaluation_plan)
    analysis, _ = load_analysis_plan(
        ROOT,
        protocol=protocol,
        protocol_digest=protocol_digest,
        evaluation_plan=evaluation_plan,
        evaluation_plan_digest=evaluation_plan_digest,
        runs=runs,
    )
    variants = training_variants(protocol)
    data_bits_by_width = {
        int(item["width"]): int(item["data_bits"]) for item in protocol["crc"]["variants"]
    }
    base_metrics = {
        endpoint: (
            0.0 if endpoint.startswith("false_accept") or endpoint == "syndrome_alias_rate" else 0.5
        )
        for endpoint in analysis["episode_endpoints"]
    }
    base_metrics.update({endpoint: 1.0 for endpoint in WORK_ENDPOINTS})
    records = []
    for spec in runs:
        action = int(spec.fixed_action) if spec.policy_kind == "fixed" else 0
        action_counts = [0, 0, 0, 0, 0]
        action_counts[action] = spec.packets_per_episode
        crc_width = int(variants[spec.variant_id].crc_width)
        episode = AnalysisEpisode(
            episode_index=0,
            stream_seed=spec.evaluation_seed * 10_000,
            packet_count=spec.packets_per_episode,
            metrics=dict(base_metrics),
            event_counts={
                "false_accept_count": 0,
                "false_accept_information_count": 0,
                "false_accept_data_count": 0,
            },
            action_counts=tuple(action_counts),
            packet_work_totals={},
            reset_work={
                "condition_number_svd_calls": 1,
                "condition_number_svd_rows": 16,
                "condition_number_svd_columns": spec.n_tx,
                "pilot_residual_evaluations": 1,
                "pilot_length_symbols": spec.n_tx,
                "pilot_receiver_model_builds": 1,
                "pilot_covariance_eigendecomposition_2n_rx_calls": 0,
                "initial_observation_assemblies": 1,
            },
        )
        records.append(
            EvaluationAnalysisRecord(
                run_id=spec.run_id,
                spec=spec,
                n_actions=5,
                n_code=48,
                n_information=24,
                n_data=data_bits_by_width[crc_width],
                episodes=(episode,),
                aggregate_summary={},
            )
        )

    primary = build_primary_hypothesis_report(
        records,
        analysis_plan=analysis,
        protocol=protocol,
    )
    outputs = build_declared_reviewer_outputs(
        records,
        analysis_plan=analysis,
        protocol=protocol,
    )

    assert primary["hypothesis_count"] == 6
    assert all(row["multiplicity"]["reject"] is False for row in primary["hypotheses"])
    assert [output["output_id"] for output in outputs] == [
        "R1.2_numerical_controls",
        "R1.5_mmse_comparison",
        "R2.1_receiver_covariance_sensitivity",
        "R2.3_dynamic_load",
        "R2.4_crc_overhead",
        "R2.5_measured_work",
    ]
    assert [output["row_count"] for output in outputs] == [51, 84, 54, 96, 36, 126]
    receiver_output = outputs[2]
    assert receiver_output["paired_contrast_count"] == 36
    assert all(len(contrast["endpoints"]) == 5 for contrast in receiver_output["paired_contrasts"])
    assert all(output["complete"] for output in outputs)
    assert all(output["retain_all_declared_rows"] for output in outputs)
