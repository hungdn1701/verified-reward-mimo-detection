"""Protocol and aggregation tests for the JWCN R1 covariance runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dqn_mimo.experiments.covariance_diagnostic import (
    aggregate_diagnostic_rows,
    run_covariance_grid,
    validate_covariance_budget,
)
from dqn_mimo.experiments.provenance import load_frozen_protocol


ROOT = Path(__file__).resolve().parents[1]


def test_table_grade_covariance_budget_cannot_be_silently_reduced():
    protocol, _ = load_frozen_protocol(ROOT)

    validate_covariance_budget(
        protocol,
        channels=("rayleigh",),
        channel_realizations=100,
        input_samples=20_000,
        evaluation_seed=10_001,
        snr_db=5.0,
        smoke=False,
    )
    with pytest.raises(ValueError, match="channel_realizations"):
        validate_covariance_budget(
            protocol,
            channels=("rayleigh",),
            channel_realizations=2,
            input_samples=20_000,
            evaluation_seed=10_001,
            snr_db=5.0,
            smoke=False,
        )
    with pytest.raises(ValueError, match="input_samples"):
        validate_covariance_budget(
            protocol,
            channels=("rayleigh",),
            channel_realizations=100,
            input_samples=500,
            evaluation_seed=10_001,
            snr_db=5.0,
            smoke=False,
        )


def test_smoke_budget_still_rejects_unknown_channels_and_seeds():
    protocol, _ = load_frozen_protocol(ROOT)

    with pytest.raises(ValueError, match="channel"):
        validate_covariance_budget(
            protocol,
            channels=("invented",),
            channel_realizations=1,
            input_samples=10,
            evaluation_seed=10_001,
            snr_db=5.0,
            smoke=True,
        )
    with pytest.raises(ValueError, match="evaluation_seed"):
        validate_covariance_budget(
            protocol,
            channels=("rayleigh",),
            channel_realizations=1,
            input_samples=10,
            evaluation_seed=7,
            snr_db=5.0,
            smoke=True,
        )


def test_covariance_grid_is_deterministic_and_aggregates_declared_metrics():
    kwargs = {
        "channels": ("rayleigh", "umi_nlos"),
        "n_rx": 4,
        "n_tx": 2,
        "snr_db": 5.0,
        "channel_realizations": 2,
        "input_samples": 500,
        "evaluation_seed": 10_001,
        "include_matrices": False,
    }
    first = run_covariance_grid(**kwargs)
    second = run_covariance_grid(**kwargs)
    aggregate = aggregate_diagnostic_rows(first)

    assert first == second
    assert len(first) == 4
    assert set(aggregate) == {"rayleigh", "umi_nlos"}
    for channel in aggregate.values():
        assert channel["channel_realizations"] == 2
        assert set(channel["metrics"]) == {
            "gaussian_off_diagonal_residual_frobenius_fraction",
            "gaussian_maximum_absolute_residual_correlation",
            "qpsk_off_diagonal_residual_frobenius_fraction",
            "qpsk_maximum_absolute_residual_correlation",
            "qpsk_vs_gaussian_residual_covariance_relative_frobenius_error",
        }
        for summary in channel["metrics"].values():
            assert set(summary) == {"mean", "sample_std", "q05", "median", "q95"}
    json.dumps(aggregate, allow_nan=False)
