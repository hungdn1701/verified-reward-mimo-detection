"""Scientific tests for the matched Gaussian/QPSK covariance diagnostic."""

from __future__ import annotations

import importlib
import json

import numpy as np


def _diagnostic():
    return importlib.import_module("dqn_mimo.experiments.covariance_diagnostic")


def test_residual_metrics_measure_only_off_diagonal_energy():
    diagnostic = _diagnostic()
    covariance = np.array(
        [[2.0, 0.3 + 0.4j], [0.3 - 0.4j, 1.0]],
        dtype=np.complex128,
    )
    metrics = diagnostic.residual_covariance_metrics(covariance)
    off_diagonal = covariance - np.diag(np.diag(covariance))
    expected_fraction = np.linalg.norm(off_diagonal, "fro") / np.linalg.norm(covariance, "fro")
    expected_correlation = 0.5 / np.sqrt(2.0)

    assert metrics["off_diagonal_residual_frobenius_fraction"] == expected_fraction
    assert metrics["maximum_absolute_residual_correlation"] == expected_correlation


def test_gaussian_monte_carlo_residual_matches_arcsine_prediction():
    diagnostic = _diagnostic()
    channel = np.array(
        [[1.0 + 0.2j, 0.4 - 0.1j], [0.7 - 0.3j, -0.2 + 0.8j]],
        dtype=np.complex128,
    )
    result = diagnostic.evaluate_fixed_channel(
        channel=channel,
        noise_variance=0.3,
        input_samples=160_000,
        rng=np.random.default_rng(260_825),
        include_matrices=True,
    )

    assert result["gaussian"]["analytic_relative_frobenius_error"] < 0.025
    assert result["gaussian"]["input_covariance_relative_frobenius_error"] < 0.02
    assert result["qpsk"]["input_covariance_relative_frobenius_error"] < 0.02


def test_qpsk_and_gaussian_share_second_moments_but_not_residual_law():
    diagnostic = _diagnostic()
    channel = np.array(
        [[1.0 + 0.0j], [0.85 + 0.25j], [0.55 - 0.4j]],
        dtype=np.complex128,
    )
    result = diagnostic.evaluate_fixed_channel(
        channel=channel,
        noise_variance=0.15,
        input_samples=100_000,
        rng=np.random.default_rng(26_082_501),
    )

    assert np.isclose(result["qpsk"]["symbol_average_power"], 1.0, atol=1e-15)
    assert abs(result["gaussian"]["symbol_average_power"] - 1.0) < 0.01
    assert result["qpsk_vs_gaussian_residual_covariance_relative_frobenius_error"] > 0.03


def test_fixed_channel_diagnostic_is_seed_reproducible_and_json_finite():
    diagnostic = _diagnostic()
    channel = np.array(
        [[1.0 + 0.1j, 0.2 + 0.4j], [-0.3 + 0.7j, 0.8 - 0.2j]],
        dtype=np.complex128,
    )
    kwargs = {
        "channel": channel,
        "noise_variance": 0.2,
        "input_samples": 2_000,
        "include_matrices": True,
    }
    first = diagnostic.evaluate_fixed_channel(
        rng=np.random.default_rng(91),
        **kwargs,
    )
    second = diagnostic.evaluate_fixed_channel(
        rng=np.random.default_rng(91),
        **kwargs,
    )

    assert first == second
    json.dumps(first, allow_nan=False)
