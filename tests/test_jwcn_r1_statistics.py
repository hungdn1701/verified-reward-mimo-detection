"""Statistical contracts frozen for JWCN R1 evaluation evidence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dqn_mimo.experiments.jwcn_r1_statistics import (
    clopper_pearson_interval,
    holm_adjust,
    learned_policy_interval,
    one_sample_student_t_test,
    paired_cluster_bootstrap,
    student_t_interval,
    validate_statistics_request,
)
from dqn_mimo.experiments.provenance import load_frozen_protocol


ROOT = Path(__file__).resolve().parents[1]


def test_student_t_interval_uses_sample_variation_not_packet_count():
    result = student_t_interval([0.7, 0.8, 0.9])
    expected_half_width = 4.302652729911275 * 0.1 / np.sqrt(3)

    assert result["n"] == 3
    assert result["mean"] == pytest.approx(0.8)
    assert result["sample_std"] == pytest.approx(0.1)
    assert result["confidence"] == 0.95
    assert result["lower"] == pytest.approx(0.8 - expected_half_width)
    assert result["upper"] == pytest.approx(0.8 + expected_half_width)


def test_learned_policy_interval_requires_exact_frozen_training_seed_set():
    protocol, _ = load_frozen_protocol(ROOT)
    result = learned_policy_interval(protocol, {0: 0.7, 1: 0.8, 2: 0.9})

    assert result["training_seeds"] == [0, 1, 2]
    assert result["mean"] == pytest.approx(0.8)
    with pytest.raises(ValueError, match="training seeds"):
        learned_policy_interval(protocol, {0: 0.7, 1: 0.8})


def test_zero_event_clopper_pearson_is_two_sided_and_finite():
    result = clopper_pearson_interval(events=0, trials=5_000)
    expected_upper = 1.0 - 0.025 ** (1.0 / 5_000)

    assert result == pytest.approx(
        {
            "events": 0,
            "trials": 5_000,
            "rate": 0.0,
            "confidence": 0.95,
            "lower": 0.0,
            "upper": expected_upper,
        }
    )


def test_holm_adjustment_is_monotone_in_sorted_p_value_order():
    adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03}, alpha=0.05)

    assert adjusted["a"] == {"raw_p": 0.01, "adjusted_p": 0.03, "reject": True}
    assert adjusted["b"] == {"raw_p": 0.04, "adjusted_p": 0.06, "reject": False}
    assert adjusted["c"] == {"raw_p": 0.03, "adjusted_p": 0.06, "reject": False}


def test_one_sample_t_test_uses_replicate_level_differences():
    result = one_sample_student_t_test([0.1, 0.2, 0.3])

    assert result["n"] == 3
    assert result["df"] == 2
    assert result["mean_difference"] == pytest.approx(0.2)
    assert result["sample_std"] == pytest.approx(0.1)
    assert result["t_statistic"] == pytest.approx(2.0 * np.sqrt(3.0))
    assert result["p_value"] == pytest.approx(0.07417990022744853)
    assert result["two_sided"] is True
    assert result["degenerate_conservative"] is False


def test_zero_variance_t_test_is_conservatively_non_significant():
    result = one_sample_student_t_test([0.1, 0.1, 0.1])

    assert result["t_statistic"] is None
    assert result["p_value"] == 1.0
    assert result["degenerate_conservative"] is True


def test_paired_cluster_bootstrap_resamples_whole_episodes_within_strata():
    left = np.array([0.9, 0.8, 0.7, 0.6])
    right = np.array([0.8, 0.7, 0.5, 0.4])
    strata = [("cell-a", 10_001), ("cell-a", 10_001), ("cell-b", 20_001), ("cell-b", 20_001)]

    first = paired_cluster_bootstrap(
        left,
        right,
        strata=strata,
        replicates=1_000,
        rng_seed=77,
    )
    second = paired_cluster_bootstrap(
        left,
        right,
        strata=strata,
        replicates=1_000,
        rng_seed=77,
    )

    assert first == second
    assert first["observed_difference"] == pytest.approx(0.15)
    assert first["lower"] == pytest.approx(0.15)
    assert first["upper"] == pytest.approx(0.15)
    assert first["replicates"] == 1_000
    assert first["rng_seed"] == 77
    assert first["clusters"] == 4
    assert first["strata"] == 2


def test_table_grade_bootstrap_budget_cannot_be_reduced_and_seed_is_required():
    protocol, _ = load_frozen_protocol(ROOT)

    validate_statistics_request(
        protocol,
        bootstrap_replicates=10_000,
        bootstrap_seed=42_001,
        smoke=False,
    )
    with pytest.raises(ValueError, match="10_000"):
        validate_statistics_request(
            protocol,
            bootstrap_replicates=1_000,
            bootstrap_seed=42_001,
            smoke=False,
        )
    with pytest.raises(ValueError, match="bootstrap_seed"):
        validate_statistics_request(
            protocol,
            bootstrap_replicates=10_000,
            bootstrap_seed=None,
            smoke=False,
        )
