"""Matched Gaussian/QPSK covariance diagnostics for JWCN Reviewer 2.1."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dqn_mimo.core.one_bit import (
    bussgang_diagonal_gain,
    gaussian_residual_covariance,
    quantize_complex,
)
from dqn_mimo.core.umi_channel import create_channel


def _complex_matrix(values: ArrayLike) -> NDArray[np.complex128]:
    matrix = np.asarray(values, dtype=np.complex128)
    if matrix.ndim != 2:
        raise ValueError("samples or covariance must be a two-dimensional matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("matrix must contain only finite values")
    return matrix


def empirical_covariance(samples: ArrayLike) -> NDArray[np.complex128]:
    """Return the uncentered second moment for column-wise complex samples."""
    matrix = _complex_matrix(samples)
    if matrix.shape[1] <= 0:
        raise ValueError("at least one sample is required")
    covariance = matrix @ matrix.conj().T / matrix.shape[1]
    return 0.5 * (covariance + covariance.conj().T)


def relative_frobenius_error(observed: ArrayLike, reference: ArrayLike) -> float:
    """Return ||observed-reference||_F / ||reference||_F with a safe floor."""
    observed_matrix = _complex_matrix(observed)
    reference_matrix = _complex_matrix(reference)
    if observed_matrix.shape != reference_matrix.shape:
        raise ValueError("observed and reference matrices must have the same shape")
    denominator = max(float(np.linalg.norm(reference_matrix, "fro")), np.finfo(float).eps)
    return float(np.linalg.norm(observed_matrix - reference_matrix, "fro") / denominator)


def residual_covariance_metrics(covariance: ArrayLike) -> dict[str, float]:
    """Measure colored energy and the largest off-diagonal correlation."""
    matrix = _complex_matrix(covariance)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("residual covariance must be square")
    matrix = 0.5 * (matrix + matrix.conj().T)
    diagonal_matrix = np.diag(np.diag(matrix))
    off_diagonal = matrix - diagonal_matrix
    total_norm = max(float(np.linalg.norm(matrix, "fro")), np.finfo(float).eps)

    diagonal = np.maximum(np.real(np.diag(matrix)), np.finfo(float).eps)
    scale = np.sqrt(np.outer(diagonal, diagonal))
    correlation = np.abs(matrix) / scale
    np.fill_diagonal(correlation, 0.0)
    return {
        "off_diagonal_residual_frobenius_fraction": float(
            np.linalg.norm(off_diagonal, "fro") / total_norm
        ),
        "maximum_absolute_residual_correlation": float(np.max(correlation, initial=0.0)),
    }


def serialize_complex_matrix(covariance: ArrayLike) -> dict[str, list[list[float]]]:
    """Serialize a complex matrix without silently dropping its imaginary part."""
    matrix = _complex_matrix(covariance)
    return {
        "real": np.real(matrix).astype(float).tolist(),
        "imag": np.imag(matrix).astype(float).tolist(),
    }


def _distribution_result(
    *,
    symbols: NDArray[np.complex128],
    received: NDArray[np.complex128],
    residual: NDArray[np.complex128],
    input_covariance: NDArray[np.complex128],
    analytic_residual: NDArray[np.complex128],
    include_matrices: bool,
) -> tuple[dict[str, Any], NDArray[np.complex128]]:
    empirical_input = empirical_covariance(received)
    empirical_residual = empirical_covariance(residual)
    result: dict[str, Any] = {
        "symbol_average_power": float(np.mean(np.abs(symbols) ** 2)),
        "input_covariance_relative_frobenius_error": relative_frobenius_error(
            empirical_input,
            input_covariance,
        ),
        "analytic_relative_frobenius_error": relative_frobenius_error(
            empirical_residual,
            analytic_residual,
        ),
        **residual_covariance_metrics(empirical_residual),
    }
    if include_matrices:
        result["empirical_input_covariance"] = serialize_complex_matrix(empirical_input)
        result["empirical_residual_covariance"] = serialize_complex_matrix(empirical_residual)
    return result, empirical_residual


def evaluate_fixed_channel(
    *,
    channel: ArrayLike,
    noise_variance: float,
    input_samples: int,
    rng: np.random.Generator,
    include_matrices: bool = False,
) -> dict[str, Any]:
    """Evaluate Gaussian and exact-QPSK residuals on one matched channel.

    A proper-complex Gaussian symbol matrix is generated first. The QPSK
    matrix is its normalized component-wise sign, so both arms share the same
    channel, noise, random stream, and population second moments.
    """
    h_matrix = _complex_matrix(channel)
    if h_matrix.shape[0] <= 0 or h_matrix.shape[1] <= 0:
        raise ValueError("channel dimensions must be positive")
    if noise_variance < 0.0:
        raise ValueError("noise_variance must be non-negative")
    if input_samples <= 0:
        raise ValueError("input_samples must be positive")

    n_rx, n_tx = h_matrix.shape
    gaussian_symbols = (
        rng.standard_normal((n_tx, input_samples)) + 1j * rng.standard_normal((n_tx, input_samples))
    ) / np.sqrt(2.0)
    qpsk_symbols = quantize_complex(gaussian_symbols)
    noise = np.sqrt(noise_variance / 2.0) * (
        rng.standard_normal((n_rx, input_samples)) + 1j * rng.standard_normal((n_rx, input_samples))
    )

    gaussian_received = h_matrix @ gaussian_symbols + noise
    qpsk_received = h_matrix @ qpsk_symbols + noise
    gaussian_quantized = quantize_complex(gaussian_received)
    qpsk_quantized = quantize_complex(qpsk_received)

    input_covariance = h_matrix @ h_matrix.conj().T + noise_variance * np.eye(n_rx)
    gain = bussgang_diagonal_gain(input_covariance)
    analytic_residual = gaussian_residual_covariance(input_covariance, gain)
    gaussian_residual = gaussian_quantized - gain[:, None] * gaussian_received
    qpsk_residual = qpsk_quantized - gain[:, None] * qpsk_received

    gaussian_result, gaussian_empirical_residual = _distribution_result(
        symbols=gaussian_symbols,
        received=gaussian_received,
        residual=gaussian_residual,
        input_covariance=input_covariance,
        analytic_residual=analytic_residual,
        include_matrices=include_matrices,
    )
    qpsk_result, qpsk_empirical_residual = _distribution_result(
        symbols=qpsk_symbols,
        received=qpsk_received,
        residual=qpsk_residual,
        input_covariance=input_covariance,
        analytic_residual=analytic_residual,
        include_matrices=include_matrices,
    )

    result: dict[str, Any] = {
        "n_rx": n_rx,
        "n_tx": n_tx,
        "input_samples": int(input_samples),
        "noise_variance": float(noise_variance),
        "gaussian": gaussian_result,
        "qpsk": qpsk_result,
        "qpsk_vs_gaussian_residual_covariance_relative_frobenius_error": (
            relative_frobenius_error(
                qpsk_empirical_residual,
                gaussian_empirical_residual,
            )
        ),
    }
    if include_matrices:
        result["analytic_gaussian_residual_covariance"] = serialize_complex_matrix(
            analytic_residual
        )
        result["bussgang_gain"] = gain.astype(float).tolist()
    return result


def validate_covariance_budget(
    protocol: Mapping[str, Any],
    *,
    channels: Sequence[str],
    channel_realizations: int,
    input_samples: int,
    evaluation_seed: int,
    snr_db: float,
    smoke: bool,
) -> None:
    """Reject undeclared cells and any silent table-grade budget reduction."""
    declared_channels = tuple(protocol["system"]["channel_models"])
    selected_channels = tuple(channels)
    if not selected_channels or len(set(selected_channels)) != len(selected_channels):
        raise ValueError("channels must be a non-empty sequence without duplicates")
    unknown = [channel for channel in selected_channels if channel not in declared_channels]
    if unknown:
        raise ValueError(f"unknown channel values: {unknown}")

    declared_seeds = tuple(int(seed) for seed in protocol["evaluation"]["stream_seeds"])
    if int(evaluation_seed) not in declared_seeds:
        raise ValueError(f"evaluation_seed must be one of {declared_seeds}")
    declared_snr = float(protocol["evaluation"]["primary_snr_db"])
    if not np.isclose(float(snr_db), declared_snr, rtol=0.0, atol=0.0):
        raise ValueError(f"snr_db must equal the frozen primary value {declared_snr}")
    if channel_realizations <= 0 or input_samples <= 0:
        raise ValueError("diagnostic budgets must be positive")

    if not smoke:
        diagnostic = protocol["covariance_diagnostic"]
        expected_realizations = int(diagnostic["channel_realizations_per_cell"])
        expected_samples = int(diagnostic["input_samples_per_channel"])
        if channel_realizations != expected_realizations:
            raise ValueError(
                "channel_realizations must equal the frozen table-grade value "
                f"{expected_realizations}"
            )
        if input_samples != expected_samples:
            raise ValueError(
                f"input_samples must equal the frozen table-grade value {expected_samples}"
            )


def run_covariance_grid(
    *,
    channels: Sequence[str],
    n_rx: int,
    n_tx: int,
    snr_db: float,
    channel_realizations: int,
    input_samples: int,
    evaluation_seed: int,
    include_matrices: bool = True,
) -> list[dict[str, Any]]:
    """Run deterministic matched diagnostics over declared channel cells."""
    if n_rx <= 0 or n_tx <= 0:
        raise ValueError("antenna dimensions must be positive")
    if channel_realizations <= 0 or input_samples <= 0:
        raise ValueError("diagnostic budgets must be positive")
    noise_variance = float(10.0 ** (-float(snr_db) / 10.0))
    rows: list[dict[str, Any]] = []

    for channel_index, channel_name in enumerate(channels):
        channel_model = create_channel(
            num_tx=n_tx,
            num_rx=n_rx,
            model=channel_name,
        )
        for realization_index in range(channel_realizations):
            seed_components = [
                int(evaluation_seed),
                int(channel_index),
                int(realization_index),
            ]
            rng = np.random.default_rng(np.random.SeedSequence(seed_components))
            channel = channel_model.generate_channel(rng)
            result = evaluate_fixed_channel(
                channel=channel,
                noise_variance=noise_variance,
                input_samples=input_samples,
                rng=rng,
                include_matrices=include_matrices,
            )
            rows.append(
                {
                    "channel": channel_name,
                    "realization_index": realization_index,
                    "seed_components": seed_components,
                    "snr_db": float(snr_db),
                    **result,
                }
            )
    return rows


def _five_number_summary(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("summary values must be a non-empty finite vector")
    return {
        "mean": float(np.mean(array)),
        "sample_std": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
        "q05": float(np.quantile(array, 0.05)),
        "median": float(np.median(array)),
        "q95": float(np.quantile(array, 0.95)),
    }


def aggregate_diagnostic_rows(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Aggregate the protocol-declared Reviewer 2.1 covariance metrics."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["channel"])].append(row)
    if not grouped:
        raise ValueError("at least one diagnostic row is required")

    metric_paths = {
        "gaussian_off_diagonal_residual_frobenius_fraction": (
            "gaussian",
            "off_diagonal_residual_frobenius_fraction",
        ),
        "gaussian_maximum_absolute_residual_correlation": (
            "gaussian",
            "maximum_absolute_residual_correlation",
        ),
        "qpsk_off_diagonal_residual_frobenius_fraction": (
            "qpsk",
            "off_diagonal_residual_frobenius_fraction",
        ),
        "qpsk_maximum_absolute_residual_correlation": (
            "qpsk",
            "maximum_absolute_residual_correlation",
        ),
    }
    aggregate: dict[str, dict[str, Any]] = {}
    for channel, channel_rows in sorted(grouped.items()):
        metrics: dict[str, dict[str, float]] = {}
        for name, (distribution, metric) in metric_paths.items():
            metrics[name] = _five_number_summary(
                [float(row[distribution][metric]) for row in channel_rows]
            )
        comparison_name = "qpsk_vs_gaussian_residual_covariance_relative_frobenius_error"
        metrics[comparison_name] = _five_number_summary(
            [float(row[comparison_name]) for row in channel_rows]
        )
        aggregate[channel] = {
            "channel_realizations": len(channel_rows),
            "metrics": metrics,
        }
    return aggregate
