"""Detection strategies for 1-bit ADC MIMO with QPSK — class-based, output LLR.

Action space (Discrete 5):
    0 = MMSE         — Bussgang-linearized real-valued MMSE
    1 = ZF           — Zero-forcing (no noise term)
    2 = MRC          — Matched filter (cheapest, no inverse)
    3 = Turbo-2iter  — MMSE-PIC with 2 outer iterations (handled in env)
    4 = Turbo-3iter  — MMSE-PIC with 3 outer iterations (handled in env)

QPSK real-valued equivalent:
    H_full = [[Re(H), -Im(H)],   shape (2N, 2K)
              [Im(H),  Re(H)]]
    y_r    = [Re(y_q); Im(y_q)]  shape (2N,)
    x_real = [Re(x); Im(x)]      shape (2K,)  — each entry ±1/√2

All detectors output **LLR shape (2*n_tx,)**:
    Positive LLR → bit 0 (QPSK +1/√2)
    Negative LLR → bit 1 (QPSK -1/√2)
    Interleaved: [LLR_b0, LLR_b1, LLR_b2, LLR_b3, ...]
                 = [LLR_Re_0, LLR_Im_0, LLR_Re_1, LLR_Im_1, ...]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from dqn_mimo.core.one_bit import (
    NORMALIZED_SIGN_LEVEL,
    ONE_BIT_DISTORTION_VARIANCE,
    bussgang_diagonal_gain,
    complex_covariance_to_real,
    effective_noise_covariance,
)


CovarianceMode = Literal["diagonal", "colored", "scalar"]
_COVARIANCE_MODES = ("diagonal", "colored", "scalar")

# Minimal regularization to prevent singular-matrix failures under ill-conditioned H.
_REG_EPS = 1e-8
_COV_EIGEN_FLOOR = 1e-8
# LLR clipping — prevents ±Inf from propagating into BP decoder.
_LLR_CLIP = 30.0


def _build_H_full(H_est: NDArray) -> NDArray:
    """Real-valued equivalent for QPSK: H_full ∈ R^{2N × 2K}."""
    return np.block([[H_est.real, -H_est.imag], [H_est.imag, H_est.real]])


def _validate_covariance_mode(value: str) -> CovarianceMode:
    if value not in _COVARIANCE_MODES:
        choices = ", ".join(_COVARIANCE_MODES)
        raise ValueError(f"unknown covariance_mode={value!r}; expected one of {choices}")
    return value  # type: ignore[return-value]


def _regularize_real_covariance(covariance: NDArray) -> NDArray[np.float64]:
    """Symmetrize and apply the protocol's relative eigenvalue floor."""
    covariance = np.asarray(covariance, dtype=np.float64)
    covariance = 0.5 * (covariance + covariance.T)
    mean_diagonal = max(float(np.mean(np.diag(covariance))), np.finfo(float).eps)
    floor = _COV_EIGEN_FLOOR * mean_diagonal
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if eigenvalues[0] < floor:
        covariance = (eigenvectors * np.maximum(eigenvalues, floor)) @ eigenvectors.T
        covariance = 0.5 * (covariance + covariance.T)
    return covariance


def _bussgang_receiver_model(
    H_est: NDArray,
    noise_var: float,
    covariance_mode: CovarianceMode = "diagonal",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Build a frozen Gaussian receiver approximation from ``H_est``."""
    mode = _validate_covariance_mode(covariance_mode)
    channel = np.asarray(H_est, dtype=np.complex128)
    if channel.ndim != 2:
        raise ValueError("H_est must be a two-dimensional channel matrix")
    if noise_var < 0.0:
        raise ValueError("noise_var must be non-negative")

    n_rx = channel.shape[0]
    input_covariance = channel @ channel.conj().T + float(noise_var) * np.eye(n_rx)
    if mode == "scalar":
        average_power = float(np.mean(np.real(np.diag(input_covariance))))
        scalar_gain = np.sqrt(2.0 / np.pi) / np.sqrt(average_power)
        gain = np.full(n_rx, scalar_gain, dtype=np.float64)
        complex_variance = scalar_gain**2 * noise_var + ONE_BIT_DISTORTION_VARIANCE
        effective_complex = complex_variance * np.eye(n_rx, dtype=np.complex128)
    else:
        gain = bussgang_diagonal_gain(input_covariance)
        effective_complex = effective_noise_covariance(
            input_covariance,
            noise_variance=noise_var,
            gain=gain,
            diagonal_residual=mode == "diagonal",
        )

    effective_channel = _build_H_full(gain[:, None] * channel)
    effective_noise_real = _regularize_real_covariance(
        complex_covariance_to_real(effective_complex)
    )
    return effective_channel, effective_noise_real, gain


def _interleave_llr(llr: NDArray, n_tx: int) -> NDArray:
    """Split [LLR_Re_0..K-1, LLR_Im_0..K-1] → interleaved [Re_0,Im_0,Re_1,Im_1,...]."""
    out = np.empty(2 * n_tx, dtype=np.float64)
    out[0::2] = llr[:n_tx]  # Re stream
    out[1::2] = llr[n_tx:]  # Im stream
    return out


def _linear_qpsk_llr(
    x_hat: NDArray,
    W: NDArray,
    H_eff: NDArray,
    noise_covariance: NDArray,
    prior_mean: NDArray | None = None,
    prior_variance: NDArray | None = None,
) -> NDArray:
    """Map a linear/PIC estimate to QPSK-component likelihood LLRs.

    Variance includes both filtered effective noise and residual off-stream
    interference.  With a soft prior, the returned likelihood is already
    extrinsic, so the prior LLR is not subtracted again.
    """
    response = W @ H_eff
    mu = np.diag(response)
    component_variance = (
        np.full(H_eff.shape[1], 0.5, dtype=np.float64)
        if prior_variance is None
        else np.asarray(prior_variance, dtype=np.float64)
    )
    if component_variance.shape != (H_eff.shape[1],):
        raise ValueError("prior_variance must contain one value per real QPSK stream")

    residual_signal = np.sum(response**2 * component_variance[None, :], axis=1)
    residual_signal -= mu**2 * component_variance
    filtered_noise = np.einsum("ki,ij,kj->k", W, noise_covariance, W)
    residual_variance = np.maximum(residual_signal + filtered_noise, 1e-12)

    safe_mu = np.where(np.abs(mu) >= 1e-8, mu, np.sign(mu + 1e-12) * 1e-8)
    if prior_mean is None:
        unbiased = x_hat / safe_mu
    else:
        unbiased = prior_mean + (x_hat - prior_mean) / safe_mu

    variance_unbiased = residual_variance / np.maximum(safe_mu**2, 1e-12)
    return 2.0 * NORMALIZED_SIGN_LEVEL * unbiased / np.maximum(variance_unbiased, 1e-8)


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, y_q, H_est, noise_var, La=None):
        """Return soft LLR shape (2*n_tx,)."""

    @property
    def complexity_iters(self) -> int:
        return 1


class MMSEDetector(BaseDetector):
    def __init__(
        self,
        n_rx=64,
        n_tx=8,
        covariance_mode: CovarianceMode = "diagonal",
    ):
        self.n_rx, self.n_tx = n_rx, n_tx
        self.covariance_mode = _validate_covariance_mode(covariance_mode)

    def detect(self, y_q, H_est, noise_var, La=None):
        H_eff, noise_covariance, _ = _bussgang_receiver_model(
            H_est,
            noise_var,
            covariance_mode=self.covariance_mode,
        )
        y_r = np.concatenate([y_q.real, y_q.imag])
        prior_covariance = 0.5 * np.eye(2 * self.n_tx)
        output_covariance = (
            H_eff @ prior_covariance @ H_eff.T + noise_covariance + _REG_EPS * np.eye(2 * self.n_rx)
        )
        W = np.linalg.solve(
            output_covariance,
            (prior_covariance @ H_eff.T).T,
        ).T
        x_hat = W @ y_r
        llr = _linear_qpsk_llr(x_hat, W, H_eff, noise_covariance)
        return np.clip(_interleave_llr(llr, self.n_tx), -_LLR_CLIP, _LLR_CLIP)


class ZFDetector(BaseDetector):
    def __init__(
        self,
        n_rx=64,
        n_tx=8,
        reg=1e-4,
        covariance_mode: CovarianceMode = "diagonal",
    ):
        self.n_rx, self.n_tx, self.reg = n_rx, n_tx, reg
        self.covariance_mode = _validate_covariance_mode(covariance_mode)

    def detect(self, y_q, H_est, noise_var, La=None):
        H_eff, noise_covariance, _ = _bussgang_receiver_model(
            H_est,
            noise_var,
            covariance_mode=self.covariance_mode,
        )
        y_r = np.concatenate([y_q.real, y_q.imag])
        gram = H_eff.T @ H_eff + self.reg * np.eye(2 * self.n_tx)
        W = np.linalg.solve(gram, H_eff.T)
        x_hat = W @ y_r
        llr = _linear_qpsk_llr(x_hat, W, H_eff, noise_covariance)
        return np.clip(_interleave_llr(llr, self.n_tx), -_LLR_CLIP, _LLR_CLIP)


class MRCDetector(BaseDetector):
    def __init__(
        self,
        n_rx=64,
        n_tx=8,
        covariance_mode: CovarianceMode = "diagonal",
    ):
        self.n_rx, self.n_tx = n_rx, n_tx
        self.covariance_mode = _validate_covariance_mode(covariance_mode)

    def detect(self, y_q, H_est, noise_var, La=None):
        H_eff, noise_covariance, _ = _bussgang_receiver_model(
            H_est,
            noise_var,
            covariance_mode=self.covariance_mode,
        )
        y_r = np.concatenate([y_q.real, y_q.imag])
        W = H_eff.T
        x_hat = W @ y_r
        llr = _linear_qpsk_llr(x_hat, W, H_eff, noise_covariance)
        return np.clip(_interleave_llr(llr, self.n_tx), -_LLR_CLIP, _LLR_CLIP)


class TurboDetector(BaseDetector):
    def __init__(
        self,
        n_iters=1,
        n_rx=64,
        n_tx=8,
        covariance_mode: CovarianceMode = "diagonal",
    ):
        self._n_iters = n_iters
        self._mmse = MMSEDetector(
            n_rx=n_rx,
            n_tx=n_tx,
            covariance_mode=covariance_mode,
        )

    def detect(self, y_q, H_est, noise_var, La=None):
        return self._mmse.detect(y_q, H_est, noise_var)

    @property
    def complexity_iters(self):
        return self._n_iters


def make_detector_registry(
    n_rx=64,
    n_tx=8,
    covariance_mode: CovarianceMode = "diagonal",
):
    """Return detector instances for actions 0 (MMSE), 1 (ZF), 2 (MRC).

    Actions 3/4 (Turbo) use detector_idx=0 (MMSE) and are handled by
    run_turbo_detection in mimo_env.py — no separate entry needed.
    """
    return {
        0: MMSEDetector(n_rx=n_rx, n_tx=n_tx, covariance_mode=covariance_mode),
        1: ZFDetector(n_rx=n_rx, n_tx=n_tx, covariance_mode=covariance_mode),
        2: MRCDetector(n_rx=n_rx, n_tx=n_tx, covariance_mode=covariance_mode),
    }


# ---------------------------------------------------------------------------
# Backward-compatible function wrappers (return LLR shape (2*n_tx,))
# ---------------------------------------------------------------------------


def _reject_legacy_phi(phi) -> None:
    if phi is not None:
        raise ValueError("phi overrides are invalid under the corrected one-bit receiver")


def detect_mmse(
    y_q,
    H_est,
    noise_var,
    phi=None,
    covariance_mode: CovarianceMode = "diagonal",
):
    _reject_legacy_phi(phi)
    n_rx, n_tx = H_est.shape
    return MMSEDetector(
        n_rx=n_rx,
        n_tx=n_tx,
        covariance_mode=covariance_mode,
    ).detect(y_q, H_est, noise_var)


def detect_zf(
    y_q,
    H_est,
    noise_var,
    phi=None,
    reg=1e-4,
    covariance_mode: CovarianceMode = "diagonal",
):
    _reject_legacy_phi(phi)
    n_rx, n_tx = H_est.shape
    return ZFDetector(
        n_rx=n_rx,
        n_tx=n_tx,
        reg=reg,
        covariance_mode=covariance_mode,
    ).detect(y_q, H_est, noise_var)


def detect_mrc(
    y_q,
    H_est,
    noise_var,
    phi=None,
    covariance_mode: CovarianceMode = "diagonal",
):
    _reject_legacy_phi(phi)
    n_rx, n_tx = H_est.shape
    return MRCDetector(
        n_rx=n_rx,
        n_tx=n_tx,
        covariance_mode=covariance_mode,
    ).detect(y_q, H_est, noise_var)


DETECTOR_REGISTRY = {
    "mmse": detect_mmse,
    "zf": detect_zf,
    "mrc": detect_mrc,
}


def detect_by_name(name: str, y_q, H_est, noise_var, **kwargs):
    """Dispatch detector by name — returns QPSK LLR shape (2*n_tx,)."""
    if name == "mmse":
        return detect_mmse(y_q, H_est, noise_var, **kwargs)
    if name == "zf":
        return detect_zf(y_q, H_est, noise_var, **kwargs)
    if name == "mrc":
        return detect_mrc(y_q, H_est, noise_var, **kwargs)
    raise ValueError(f"Unknown detector '{name}'. Available: ['mmse','zf','mrc']")
