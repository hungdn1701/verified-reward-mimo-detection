"""Seed-aware endpoint and primary-contrast analysis for JWCN R1."""

from __future__ import annotations

from pathlib import Path

import pytest

from dqn_mimo.experiments.jwcn_r1_analysis import (
    AnalysisEpisode,
    EvaluationAnalysisRecord,
)
from dqn_mimo.experiments.jwcn_r1_analysis_results import (
    build_primary_hypothesis_report,
    estimate_action_distribution,
    estimate_false_accept_interval,
    estimate_policy_endpoint,
    estimate_reset_work,
    paired_policy_contrast,
)
from dqn_mimo.experiments.jwcn_r1_analysis_pipeline import build_analysis_report
from dqn_mimo.experiments.jwcn_r1_reviewer_analysis import (
    build_declared_reviewer_outputs,
)
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import EvaluationRunSpec
from dqn_mimo.experiments.provenance import load_frozen_protocol


ROOT = Path(__file__).resolve().parents[1]
CELL = {
    "channel_model": "rayleigh",
    "sigma2_e": 0.1,
    "snr_db": 5.0,
    "n_tx": 8,
    "covariance_mode": "diagonal",
}
DQN = {"kind": "dqn", "variant": "v8"}
MMSE = {"kind": "fixed", "variant": "v8", "action": 0}


def _record(
    *,
    training_seed: int | None,
    evaluation_seed: int,
    value: float,
    cell: dict = CELL,
) -> EvaluationAnalysisRecord:
    kind = "dqn" if training_seed is not None else "fixed"
    spec = EvaluationRunSpec(
        plan_id="jwcn-r1-e1-v1",
        policy_kind=kind,
        variant_id="v8",
        fixed_action=None if kind == "dqn" else 0,
        training_seed=training_seed,
        evaluation_seed=evaluation_seed,
        channel_model=cell["channel_model"],
        sigma2_e=cell["sigma2_e"],
        snr_db=cell["snr_db"],
        n_tx=cell["n_tx"],
        covariance_mode=cell["covariance_mode"],
        episodes=2,
        packets_per_episode=100,
        requested_by_groups=("core_primary",),
    )
    episodes = tuple(
        AnalysisEpisode(
            episode_index=index,
            stream_seed=evaluation_seed * 10_000 + index,
            packet_count=100,
            metrics={"tps": value},
            event_counts={
                "false_accept_count": 0,
                "false_accept_information_count": 0,
                "false_accept_data_count": 0,
            },
            action_counts=((50, 50, 0, 0, 0) if kind == "dqn" else (100, 0, 0, 0, 0)),
            packet_work_totals={},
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
        for index in range(2)
    )
    return EvaluationAnalysisRecord(
        run_id=spec.run_id,
        spec=spec,
        n_actions=5,
        n_code=48,
        n_information=24,
        n_data=8,
        episodes=episodes,
        aggregate_summary={},
    )


def _records(cell: dict = CELL) -> list[EvaluationAnalysisRecord]:
    records = []
    dqn_values = {0: 0.7, 1: 0.8, 2: 0.9}
    for evaluation_seed in (10_001, 20_001, 30_001):
        records.append(
            _record(
                training_seed=None,
                evaluation_seed=evaluation_seed,
                value=0.65,
                cell=cell,
            )
        )
        for training_seed, value in dqn_values.items():
            records.append(
                _record(
                    training_seed=training_seed,
                    evaluation_seed=evaluation_seed,
                    value=value,
                    cell=cell,
                )
            )
    return records


def test_policy_estimates_use_training_seed_and_evaluation_seed_replicates():
    protocol, _ = load_frozen_protocol(ROOT)
    records = _records()

    learned = estimate_policy_endpoint(
        records,
        selector=DQN,
        cell=CELL,
        endpoint="tps",
        protocol=protocol,
    )
    fixed = estimate_policy_endpoint(
        records,
        selector=MMSE,
        cell=CELL,
        endpoint="tps",
        protocol=protocol,
    )

    assert learned["point_estimate"] == pytest.approx(0.8)
    assert learned["replicate_axis"] == "training_seed"
    assert [item["estimate"] for item in learned["replicate_estimates"]] == pytest.approx(
        [0.7, 0.8, 0.9]
    )
    assert learned["episode_clusters"] == 18
    assert learned["packet_iid_used"] is False
    assert fixed["point_estimate"] == pytest.approx(0.65)
    assert fixed["replicate_axis"] == "evaluation_seed"
    assert fixed["episode_clusters"] == 6


def test_incomplete_seed_matrix_is_rejected_before_estimation():
    protocol, _ = load_frozen_protocol(ROOT)
    records = [
        record
        for record in _records()
        if not (record.spec.training_seed == 2 and record.spec.evaluation_seed == 30_001)
    ]

    with pytest.raises(ValueError, match="complete policy run set"):
        estimate_policy_endpoint(
            records,
            selector=DQN,
            cell=CELL,
            endpoint="tps",
            protocol=protocol,
        )


def test_false_accept_bounds_are_per_training_seed_for_learned_policies():
    protocol, _ = load_frozen_protocol(ROOT)
    records = _records()
    for record in records:
        if record.spec.training_seed is not None:
            for episode in record.episodes:
                episode.event_counts["false_accept_count"] = record.spec.training_seed

    learned = estimate_false_accept_interval(
        records,
        selector=DQN,
        cell=CELL,
        event_count="false_accept_count",
        protocol=protocol,
    )
    fixed = estimate_false_accept_interval(
        records,
        selector=MMSE,
        cell=CELL,
        event_count="false_accept_count",
        protocol=protocol,
    )

    assert learned["replicate_axis"] == "training_seed"
    assert [item["events"] for item in learned["intervals"]] == [0, 6, 12]
    assert all(item["trials"] == 600 for item in learned["intervals"])
    assert learned["reported_upper_bound"] == max(item["upper"] for item in learned["intervals"])
    assert fixed["replicate_axis"] == "none"
    assert fixed["events"] == 0
    assert fixed["trials"] == 600
    assert fixed["upper"] > 0.0


def test_action_distribution_and_reset_work_keep_seed_aware_intervals():
    protocol, _ = load_frozen_protocol(ROOT)
    records = _records()

    actions = estimate_action_distribution(
        records,
        selector=DQN,
        cell=CELL,
        protocol=protocol,
    )
    reset = estimate_reset_work(
        records,
        selector=DQN,
        cell=CELL,
        protocol=protocol,
    )

    assert [item["point_estimate"] for item in actions["actions"]] == pytest.approx(
        [0.5, 0.5, 0.0, 0.0, 0.0]
    )
    assert all(item["replicate_axis"] == "training_seed" for item in actions["actions"])
    condition = reset["fields"]["condition_number_svd_calls"]
    assert condition["per_episode"]["point_estimate"] == 1.0
    assert condition["amortized_per_packet"]["point_estimate"] == pytest.approx(0.01)
    dimensions = reset["fields"]["condition_number_svd_rows"]
    assert dimensions["per_episode"]["point_estimate"] == 16.0
    assert "amortized_per_packet" not in dimensions


def test_paired_contrast_averages_training_seeds_before_episode_bootstrap():
    protocol, _ = load_frozen_protocol(ROOT)

    contrast = paired_policy_contrast(
        _records(),
        left_selector=DQN,
        right_selector=MMSE,
        cell=CELL,
        endpoint="tps",
        protocol=protocol,
        bootstrap_replicates=1_000,
        bootstrap_seed=77,
    )

    assert contrast["orientation"] == "left_minus_right"
    assert contrast["paired_episode_clusters"] == 6
    assert contrast["paired_interval"]["observed_difference"] == pytest.approx(0.15)
    assert contrast["paired_interval"]["lower"] == pytest.approx(0.15)
    assert contrast["paired_interval"]["upper"] == pytest.approx(0.15)
    assert [item["difference"] for item in contrast["training_seed_differences"]] == (
        pytest.approx([0.05, 0.15, 0.25])
    )
    assert contrast["primary_test"]["n"] == 3
    assert contrast["primary_test"]["p_value"] > 0.05


def test_paired_contrast_supports_matched_receiver_cells():
    protocol, _ = load_frozen_protocol(ROOT)
    colored = {**CELL, "covariance_mode": "colored"}
    colored_records = _records(colored)
    for record in colored_records:
        for episode in record.episodes:
            episode.metrics["tps"] += 0.05

    contrast = paired_policy_contrast(
        [*_records(), *colored_records],
        left_selector=DQN,
        right_selector=DQN,
        cell=colored,
        right_cell=CELL,
        endpoint="tps",
        protocol=protocol,
        bootstrap_replicates=1_000,
        bootstrap_seed=77,
    )

    assert contrast["left_cell"]["covariance_mode"] == "colored"
    assert contrast["right_cell"]["covariance_mode"] == "diagonal"
    assert contrast["paired_interval"]["observed_difference"] == pytest.approx(0.05)
    assert contrast["paired_episode_clusters"] == 6


def test_primary_report_retains_every_declared_hypothesis_and_applies_holm():
    protocol, _ = load_frozen_protocol(ROOT)
    second_cell = {**CELL, "sigma2_e": 1.0}
    analysis = {
        "analysis_id": "synthetic-a1",
        "estimation": {
            "confidence": 0.95,
            "bootstrap_replicates": 1_000,
            "bootstrap_seed": 77,
            "primary_alpha": 0.05,
        },
        "primary_hypothesis_family": {
            "family_id": "synthetic-primary",
            "endpoint": "tps",
            "left_policy": DQN,
            "right_policy": MMSE,
            "alternative": "two_sided",
            "cells": [
                {"hypothesis_id": "cell-a", **CELL},
                {"hypothesis_id": "cell-b", **second_cell},
            ],
        },
    }

    report = build_primary_hypothesis_report(
        [*_records(), *_records(second_cell)],
        analysis_plan=analysis,
        protocol=protocol,
    )

    assert report["family_id"] == "synthetic-primary"
    assert report["hypothesis_count"] == 2
    assert [row["hypothesis_id"] for row in report["hypotheses"]] == [
        "cell-a",
        "cell-b",
    ]
    assert all("multiplicity" in row for row in report["hypotheses"])
    assert all(row["multiplicity"]["reject"] is False for row in report["hypotheses"])
    assert report["complete"] is True


def test_reviewer_output_builder_retains_all_declared_policy_cell_rows():
    protocol, _ = load_frozen_protocol(ROOT)
    analysis = {
        "reviewer_outputs": [
            {
                "output_id": "R1.2_numerical_controls",
                "evaluation_groups": ["core_primary"],
                "policies": ["dqn_v8", "fixed_v8_a0"],
                "endpoints": ["tps"],
                "retain_all_declared_rows": True,
            },
            {
                "output_id": "derived_policy_inventory",
                "evaluation_groups": ["core_primary"],
                "endpoints": ["tps"],
                "retain_all_declared_rows": True,
            },
        ]
    }

    outputs = build_declared_reviewer_outputs(
        _records(),
        analysis_plan=analysis,
        protocol=protocol,
    )

    assert len(outputs) == 2
    output = outputs[0]
    assert output["output_id"] == "R1.2_numerical_controls"
    assert output["row_count"] == 2
    assert [row["policy_id"] for row in output["rows"]] == [
        "dqn_v8",
        "fixed_v8_a0",
    ]
    assert [row["endpoints"]["tps"]["point_estimate"] for row in output["rows"]] == (
        pytest.approx([0.8, 0.65])
    )
    assert all(len(row["source_run_ids"]) in {3, 9} for row in output["rows"])
    assert all(row["action_distribution"]["probabilities_sum_to_one"] for row in output["rows"])
    assert output["retain_all_declared_rows"] is True
    assert output["complete"] is True
    derived = outputs[1]
    assert derived["row_count"] == 2
    assert [row["policy_id"] for row in derived["rows"]] == [
        "dqn_v8",
        "fixed_v8_a0",
    ]


def test_full_analysis_report_binds_primary_and_reviewer_outputs_to_inventory():
    protocol, protocol_digest = load_frozen_protocol(ROOT)
    records = _records()
    analysis = {
        "analysis_id": "synthetic-a1",
        "estimation": {
            "confidence": 0.95,
            "bootstrap_replicates": 1_000,
            "bootstrap_seed": 77,
            "primary_alpha": 0.05,
        },
        "primary_hypothesis_family": {
            "family_id": "synthetic-primary",
            "endpoint": "tps",
            "left_policy": DQN,
            "right_policy": MMSE,
            "alternative": "two_sided",
            "cells": [{"hypothesis_id": "cell-a", **CELL}],
        },
        "reviewer_outputs": [
            {
                "output_id": "R1.2_numerical_controls",
                "evaluation_groups": ["core_primary"],
                "policies": ["dqn_v8", "fixed_v8_a0"],
                "endpoints": ["tps"],
                "retain_all_declared_rows": True,
            }
        ],
    }

    report = build_analysis_report(
        records,
        analysis_plan=analysis,
        analysis_plan_digest="a" * 64,
        protocol=protocol,
        protocol_digest=protocol_digest,
        evaluation_plan_id="jwcn-r1-e1-v1",
        evaluation_plan_digest="e" * 64,
        matrix_validation={
            "evaluation_source_commit": "c" * 40,
            "run_manifest_inventory_sha256": "f" * 64,
            "matrix_binding_sha256": "b" * 64,
            "launch_receipt_sha256": "d" * 64,
        },
        analysis_source_commit="1" * 40,
    )

    assert report["run_count"] == 12
    assert report["episode_cluster_count"] == 24
    assert report["packet_count"] == 2_400
    assert report["primary_hypothesis_family"]["hypothesis_count"] == 1
    assert len(report["reviewer_outputs"]) == 1
    assert report["matrix_validation"]["run_manifest_inventory_sha256"] == "f" * 64
    assert report["semantic_validation_complete"] is True
    assert report["complete"] is True
