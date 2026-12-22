"""Exact normalized one-bit quantization and Gaussian Bussgang primitives.

The sign maps below define the simulated ADC exactly.  The covariance and
gain helpers are a Gaussian receiver-design specialization; they are not an
exact distributional model for finite-user QPSK.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


NORMALIZED_SIGN_LEVEL = 1.0 / np.sqrt(2.0)
BUSSGANG_SQRT_TWO_OVER_PI = np.sqrt(2.0 / np.pi)
ONE_BIT_DISTORTION_VARIANCE = 1.0 - 2.0 / np.pi


def quantize_real(values: ArrayLike) -> NDArray[np.float64]:
    """Map real samples to ``+/-1/sqrt(2)`` with ``sign(0) = +1``."""
    array = np.asarray(values)
    if np.iscomplexobj(array):
        raise ValueError("quantize_real expects real-valued samples")
    return np.where(array >= 0.0, NORMALIZED_SIGN_LEVEL, -NORMALIZED_SIGN_LEVEL).astype(np.float64)


def quantize_complex(values: ArrayLike) -> NDArray[np.complex128]:
    """Apply the normalized sign map independently to both components."""
    array = np.asarray(values)
    real = quantize_real(np.real(array))
    imag = quantize_real(np.imag(array))
    return (real + 1j * imag).astype(np.complex128)


def scalar_bussgang_gain(
    n_users: int,
    noise_variance: float,
    symbol_power: float = 1.0,
    channel_variance: float = 1.0,
) -> float:
    """Return the scalar Gaussian gain under equal expected marginals.

    The input marginal variance is
    ``n_users * symbol_power * channel_variance + noise_variance``.
    """
    if n_users <= 0:
        raise ValueError("n_users must be positive")
    if noise_variance < 0.0:
        raise ValueError("noise_variance must be non-negative")
    if symbol_power <= 0.0 or channel_variance <= 0.0:
        raise ValueError("symbol_power and channel_variance must be positive")
    input_variance = n_users * symbol_power * channel_variance + noise_variance
    return float(BUSSGANG_SQRT_TWO_OVER_PI / np.sqrt(input_variance))


def _validated_covariance(covariance: ArrayLike) -> NDArray[np.complex128]:
    cov = np.asarray(covariance, dtype=np.complex128)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("covariance must be a square matrix")
    if not np.all(np.isfinite(cov)):
        raise ValueError("covariance must contain only finite values")
    if not np.allclose(cov, cov.conj().T, rtol=1e-10, atol=1e-12):
        raise ValueError("covariance must be Hermitian")
    diagonal = np.real(np.diag(cov))
    if np.any(diagonal <= 0.0):
        raise ValueError("covariance diagonal must be strictly positive")
    return 0.5 * (cov + cov.conj().T)


def bussgang_diagonal_gain(input_covariance: ArrayLike) -> NDArray[np.float64]:
    """Return the diagonal of ``sqrt(2/pi) diag(C_y)^(-1/2)``."""
    cov = _validated_covariance(input_covariance)
    return BUSSGANG_SQRT_TWO_OVER_PI / np.sqrt(np.real(np.diag(cov)))


def gaussian_quantized_covariance(input_covariance: ArrayLike) -> NDArray[np.complex128]:
    """Return normalized complex-sign covariance from the arcsine law."""
    cov = _validated_covariance(input_covariance)
    scale = np.sqrt(np.real(np.diag(cov)))
    correlation = cov / np.outer(scale, scale)
    real = np.clip(np.real(correlation), -1.0, 1.0)
    imag = np.clip(np.imag(correlation), -1.0, 1.0)
    quantized = (2.0 / np.pi) * (np.arcsin(real) + 1j * np.arcsin(imag))
    quantized = 0.5 * (quantized + quantized.conj().T)
    np.fill_diagonal(quantized, 1.0)
    return quantized.astype(np.complex128)


def gaussian_residual_covariance(
    input_covariance: ArrayLike,
    gain: ArrayLike | None = None,
) -> NDArray[np.complex128]:
    """Return ``C_eta = C_q - A C_y A^H`` for the Gaussian model."""
    cov = _validated_covariance(input_covariance)
    gain_vector = (
        bussgang_diagonal_gain(cov) if gain is None else np.asarray(gain, dtype=np.float64)
    )
    if gain_vector.shape != (cov.shape[0],):
        raise ValueError("gain must contain one real value per complex input")
    if not np.all(np.isfinite(gain_vector)) or np.any(gain_vector <= 0.0):
        raise ValueError("gain values must be finite and positive")

    linear_covariance = gain_vector[:, None] * cov * gain_vector[None, :]
    residual = gaussian_quantized_covariance(cov) - linear_covariance
    residual = 0.5 * (residual + residual.conj().T)
    np.fill_diagonal(residual, ONE_BIT_DISTORTION_VARIANCE)
    return residual.astype(np.complex128)


def effective_noise_covariance(
    input_covariance: ArrayLike,
    noise_variance: float,
    gain: ArrayLike | None = None,
    *,
    diagonal_residual: bool = False,
) -> NDArray[np.complex128]:
    """Return covariance of ``A n + eta`` in the complex model."""
    if noise_variance < 0.0:
        raise ValueError("noise_variance must be non-negative")
    cov = _validated_covariance(input_covariance)
    gain_vector = (
        bussgang_diagonal_gain(cov) if gain is None else np.asarray(gain, dtype=np.float64)
    )
    residual = gaussian_residual_covariance(cov, gain_vector)
    if diagonal_residual:
        residual = np.diag(np.diag(residual))
    thermal = np.diag(gain_vector**2 * noise_variance)
    effective = residual + thermal
    return (0.5 * (effective + effective.conj().T)).astype(np.complex128)


def complex_covariance_to_real(covariance: ArrayLike) -> NDArray[np.float64]:
    """Convert a proper-complex covariance to ``[Re; Im]`` covariance."""
    cov = _validated_covariance(covariance)
    real_covariance = 0.5 * np.block([[np.real(cov), -np.imag(cov)], [np.imag(cov), np.real(cov)]])
    return np.asarray(0.5 * (real_covariance + real_covariance.T), dtype=np.float64)


def qpsk_prior_moments(llr: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return mean and variance of a Gray-QPSK real component from bit LLRs."""
    llr_array = np.asarray(llr, dtype=np.float64)
    mean = NORMALIZED_SIGN_LEVEL * np.tanh(llr_array / 2.0)
    variance = np.maximum(0.5 - mean**2, 0.0)
    return mean, variance
