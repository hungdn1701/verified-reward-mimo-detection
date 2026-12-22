"""MMSE-PIC (Parallel Interference Cancellation) turbo detector — QPSK.

True turbo detection: detector ↔ decoder iterative feedback.

QPSK real-valued equivalent:
  H_full = [[Re(H), -Im(H)], [Im(H), Re(H)]]  shape (2N, 2K)
  x_real = [Re(x); Im(x)]                      shape (2K,)  ±1/√2 each

LLR interleaving (matches modulation.py bit ordering):
  LLR output shape (2K,): [LLR_b0, LLR_b1, LLR_b2, LLR_b3, ...]
                         = [LLR_Re_0, LLR_Im_0, LLR_Re_1, LLR_Im_1, ...]

Flow per outer iteration:
  1. Detector → channel_llr (first iter: standard MMSE, no prior)
  2. BP decoder → posterior_llr
  3. extrinsic = posterior_llr - channel_llr
  4. Detector with La=extrinsic → refined channel_llr (soft PIC)
  5. Repeat from step 2

Reference: 3GPP-style turbo equalization, Tuchler et al. (2002).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from dqn_mimo.core.bp_decoder import BPDecoder
from dqn_mimo.core.ldpc_code import ClassicalLDPCCode
from dqn_mimo.core.one_bit import qpsk_prior_moments
from dqn_mimo.mimo.detectors import (
    CovarianceMode,
    MMSEDetector,
    _bussgang_receiver_model,
    _interleave_llr,
    _linear_qpsk_llr,
    _REG_EPS,
    _LLR_CLIP,
)


def _qpsk_prior_moments(
    llr: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return protocol QPSK moments with a numerical variance floor."""
    mean, variance = qpsk_prior_moments(llr)
    return mean, np.maximum(variance, 1e-6)


def detect_mmse_pic(
    y_q: NDArray[np.complex128],
    H_est: NDArray[np.complex128],
    noise_var: float,
    n_rx: int,
    n_tx: int,
    La: NDArray[np.float64] | None = None,
    covariance_mode: CovarianceMode = "diagonal",
) -> NDArray[np.float64]:
    """MMSE-PIC detector with optional soft prior for QPSK.

    Args:
        y_q: Quantized received signal, shape (n_rx,).
        H_est: Estimated channel, shape (n_rx, n_tx).
        noise_var: AWGN noise variance.
        n_rx, n_tx: Antenna dimensions.
        La: Prior (extrinsic) LLR from decoder, shape (2*n_tx,) interleaved.
            None → standard MMSE (no prior).

    Returns:
        LLR shape (2*n_tx,) interleaved. When La given, returns extrinsic = post - La.
    """
    y_r = np.concatenate([y_q.real, y_q.imag])  # (2N,)
    n_rx2 = 2 * n_rx
    n_tx2 = 2 * n_tx

    if La is None or np.all(np.abs(La) < 1e-10):
        # Standard MMSE — no prior
        return MMSEDetector(
            n_rx=n_rx,
            n_tx=n_tx,
            covariance_mode=covariance_mode,
        ).detect(y_q, H_est, noise_var)

    # MMSE-PIC: de-interleave La back to [Re_0..K-1, Im_0..K-1] ordering
    La_clip = np.clip(La, -20.0, 20.0)
    La_deint = np.empty(n_tx2, dtype=np.float64)
    La_deint[:n_tx] = La_clip[0::2]  # Re stream
    La_deint[n_tx:] = La_clip[1::2]  # Im stream

    mu_prior, var_prior = _qpsk_prior_moments(La_deint)

    # Soft IC
    H_eff, noise_covariance, _ = _bussgang_receiver_model(
        H_est,
        noise_var,
        covariance_mode=covariance_mode,
    )
    y_eff = y_r - H_eff @ mu_prior

    # LMMSE with per-stream prior variance
    V = np.diag(var_prior)
    output_covariance = H_eff @ V @ H_eff.T + noise_covariance + _REG_EPS * np.eye(n_rx2)
    W = np.linalg.solve(output_covariance, (V @ H_eff.T).T).T

    x_hat = mu_prior + W @ y_eff
    ext_llr = _linear_qpsk_llr(
        x_hat,
        W,
        H_eff,
        noise_covariance,
        prior_mean=mu_prior,
        prior_variance=var_prior,
    )

    return np.clip(_interleave_llr(ext_llr, n_tx), -_LLR_CLIP, _LLR_CLIP)


def bp_decode_posterior(
    decoder: BPDecoder,
    channel_llr: NDArray[np.float64],
    damping: float = 0.2,
    clip_factor: float = 10.0,
) -> tuple[NDArray[np.int_], NDArray[np.float64], int]:
    """Run BP and return hard bits, posterior LLR, and executed iterations."""
    llr = np.asarray(channel_llr, dtype=float)
    m, n = decoder.m, decoder.n

    v2c = {}
    for i in range(m):
        for j in decoder._check_to_var[i]:
            v2c[(i, j)] = llr[j]
    c2v = {key: 0.0 for key in v2c}

    for iteration in range(1, decoder.max_iter + 1):
        c2v_new = {}
        for i in range(m):
            neighbors = decoder._check_to_var[i]
            for j in neighbors:
                other = [k for k in neighbors if k != j]
                if not other:
                    c2v_new[(i, j)] = 0.0
                    continue
                signs = 1
                min_abs = float("inf")
                for k in other:
                    signs *= np.sign(v2c[(i, k)])
                    min_abs = min(min_abs, abs(v2c[(i, k)]))
                msg = signs * min_abs
                if clip_factor > 0:
                    msg = np.clip(msg, -clip_factor, clip_factor)
                if damping > 0:
                    msg = (1 - damping) * msg + damping * c2v.get((i, j), 0.0)
                c2v_new[(i, j)] = msg
        c2v = c2v_new

        for j in range(n):
            checks = decoder._var_to_check[j]
            total = llr[j] + sum(c2v[(k, j)] for k in checks)
            for i in checks:
                v2c[(i, j)] = total - c2v[(i, j)]

        posterior_llr = np.zeros(n)
        for j in range(n):
            posterior_llr[j] = llr[j] + sum(c2v[(i, j)] for i in decoder._var_to_check[j])

        bits_hat = (posterior_llr < 0).astype(int)
        if np.all((decoder.H @ bits_hat) % 2 == 0):
            return bits_hat, posterior_llr, iteration

    return bits_hat, posterior_llr, decoder.max_iter


def run_turbo_detection(
    y_parts: list[NDArray],
    nv_parts: list[float],
    H_est: NDArray[np.complex128],
    decoder: BPDecoder,
    ldpc_code: ClassicalLDPCCode,
    n_rx: int,
    n_tx: int,
    n_outer: int = 2,
    damping: float = 0.2,
    clip_factor: float = 10.0,
    covariance_mode: CovarianceMode = "diagonal",
    return_work: bool = False,
) -> tuple[bool, int, NDArray[np.int_]] | tuple[bool, int, NDArray[np.int_], dict[str, object]]:
    """Run full QPSK turbo detection pipeline.

    Args:
        y_parts: List of quantized received signals per channel use, each shape (n_rx,).
        nv_parts: List of noise variances per channel use.
        H_est: Estimated channel matrix, shape (n_rx, n_tx).
        n_outer: Number of outer turbo iterations (>0 enables feedback).

    Returns:
        (crc_pass, iterations_used, bits_hat)

    Each channel use carries 2*n_tx bits (QPSK). Total LLRs = n_uses * 2*n_tx = n_code.
    """
    n_uses = len(y_parts)
    n_tx2 = 2 * n_tx

    # Initial detection (no prior)
    ch_llr_parts = []
    for i in range(n_uses):
        llr_i = detect_mmse_pic(
            y_parts[i],
            H_est,
            nv_parts[i],
            n_rx,
            n_tx,
            covariance_mode=covariance_mode,
        )
        ch_llr_parts.append(llr_i)
    current_llr = np.concatenate(ch_llr_parts)  # (n_code,)

    effective_iters = max(n_outer, 1)
    bits_hat = None
    bp_iterations_per_pass: list[int] = []
    for outer in range(effective_iters):
        bits_hat, post_llr, bp_iterations = bp_decode_posterior(
            decoder,
            current_llr,
            damping,
            clip_factor,
        )
        bp_iterations_per_pass.append(bp_iterations)

        syndrome = ldpc_code.syndrome(bits_hat)
        if np.all(syndrome == 0):
            result = (True, outer + 1, bits_hat)
            if return_work:
                return (
                    *result,
                    _turbo_work(
                        n_uses=n_uses,
                        outer_pass_cap=effective_iters,
                        bp_iteration_cap=decoder.max_iter,
                        bp_iterations_per_pass=bp_iterations_per_pass,
                    ),
                )
            return result

        if n_outer > 0 and outer < effective_iters - 1:
            ext_llr = post_llr - current_llr
            refined = []
            for i in range(n_uses):
                # Each channel use has n_tx2 LLRs (QPSK: 2 bits/symbol × n_tx symbols)
                La_i = ext_llr[i * n_tx2 : (i + 1) * n_tx2]
                llr_i = detect_mmse_pic(
                    y_parts[i],
                    H_est,
                    nv_parts[i],
                    n_rx,
                    n_tx,
                    La=La_i,
                    covariance_mode=covariance_mode,
                )
                refined.append(llr_i)
            current_llr = np.concatenate(refined)

    syndrome = ldpc_code.syndrome(bits_hat)
    result = (bool(np.all(syndrome == 0)), effective_iters, bits_hat)
    if return_work:
        return (
            *result,
            _turbo_work(
                n_uses=n_uses,
                outer_pass_cap=effective_iters,
                bp_iteration_cap=decoder.max_iter,
                bp_iterations_per_pass=bp_iterations_per_pass,
            ),
        )
    return result


def _turbo_work(
    *,
    n_uses: int,
    outer_pass_cap: int,
    bp_iteration_cap: int,
    bp_iterations_per_pass: list[int],
) -> dict[str, object]:
    """Return measured work without changing the protocol reward cost."""
    bp_passes = len(bp_iterations_per_pass)
    return {
        "channel_uses": int(n_uses),
        "detector_calls": int(n_uses * bp_passes),
        "bp_passes": bp_passes,
        "bp_inner_iterations_total": int(sum(bp_iterations_per_pass)),
        "bp_inner_iterations_per_pass": [int(value) for value in bp_iterations_per_pass],
        "bp_iteration_cap_per_pass": int(bp_iteration_cap),
        "inner_early_stop_passes": int(
            sum(value < bp_iteration_cap for value in bp_iterations_per_pass)
        ),
        "outer_pass_cap": int(outer_pass_cap),
        "outer_early_stop": bool(bp_passes < outer_pass_cap),
    }
