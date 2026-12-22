"""Near-ML 1-bit detector for QPSK MIMO (Bussgang/sign-likelihood based).

This is a genuine per-packet detector -- NOT an oracle. It uses only the
1-bit measurements ``sign(y)``, the (imperfect) channel estimate, and the
noise variance, exactly like the linear detectors. It implements the
maximum-likelihood objective for the sign-quantization model

    b_r[m] = sign( (H_full @ s)[m] + n[m] ),   n ~ N(0, sigma_eff^2),

whose per-component log-likelihood is

    log P(b_r[m] | s) = log Phi( b_r[m] * (H_full @ s)[m] / sigma_eff ),

with Phi the standard-normal CDF (Choi et al., 2016; Jeon et al., 2018).

Exact ML over s in {+-1/sqrt2}^{2K} costs 2^{2K} and is infeasible for
K=8 (2^16). We use the standard tractable near-ML surrogate: greedy
coordinate-ascent on the joint sign-likelihood (initialised from the
linear MMSE hard decision), then a max-log per-bit soft output by
flipping each real coordinate around the converged ML point. The result
is a soft LLR vector compatible with the BP decoder. It is a strong
single-shot sign-likelihood reference, not an oracle and not a
complexity-equivalent replacement for the adaptive action set.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

_REG_EPS = 1e-6
_LLR_CLIP = 30.0
_SYM = 1.0 / np.sqrt(2.0)  # QPSK real/imag amplitude
_LOGPHI_FLOOR = -60.0  # avoid -inf from log Phi(very negative)


def _build_H_full(H_est: NDArray) -> NDArray:
    return np.block([[H_est.real, -H_est.imag], [H_est.imag, H_est.real]])


def _logphi(z: NDArray) -> NDArray:
    """Numerically stable log standard-normal CDF."""
    return np.maximum(norm.logcdf(z), _LOGPHI_FLOOR)


class NearMLDetector:
    """Sign-likelihood near-ML detector (coordinate-ascent + per-bit max-log)."""

    def __init__(self, n_rx: int = 16, n_tx: int = 8, n_sweeps: int = 4):
        self.n_rx, self.n_tx = n_rx, n_tx
        self.n_sweeps = n_sweeps

    def _ll(self, Hs_scaled: NDArray, b: NDArray) -> float:
        """Joint log-likelihood for a candidate H_full@s (already /sigma)."""
        return float(np.sum(_logphi(b * Hs_scaled)))

    def detect(self, y_q, H_est, noise_var, La=None) -> NDArray:
        H_full = _build_H_full(H_est)  # (2N, 2K)
        b = np.sign(np.concatenate([y_q.real, y_q.imag]))  # 1-bit measurement (2N,)
        b[b == 0] = 1.0
        # Exact conditional likelihood of the sign observation.  The channel
        # API returns complex AWGN variance, so each real component has half.
        sigma_real = np.sqrt(max(float(noise_var) / 2.0, _REG_EPS))
        Hn = H_full / sigma_real  # (2N, 2K) scaled channel

        # --- init from linear MMSE hard decision on the same model ---
        A = (Hn @ Hn.T) + np.eye(2 * self.n_rx)
        x_lin = Hn.T @ np.linalg.solve(A, b)  # (2K,)
        s = np.where(x_lin >= 0.0, _SYM, -_SYM)  # hard symbols (2K,)

        # --- greedy coordinate-ascent ML on the sign-likelihood ---
        Hs = Hn @ s  # (2N,) current H@s
        for _ in range(self.n_sweeps):
            changed = False
            base_ll = self._ll(Hs, b)
            for k in range(2 * self.n_tx):
                # effect of flipping s[k] -> -s[k]: delta = -2*s[k]*Hn[:,k]
                Hs_flip = Hs - 2.0 * s[k] * Hn[:, k]
                if self._ll(Hs_flip, b) > base_ll + 1e-9:
                    s[k] = -s[k]
                    Hs = Hs_flip
                    base_ll = self._ll(Hs, b)
                    changed = True
            if not changed:
                break

        # --- per-bit max-log LLR: flip each coordinate around the ML point ---
        ll_at = self._ll(Hs, b)
        llr_real = np.empty(2 * self.n_tx)  # order [Re_0..K-1, Im_0..K-1]
        for k in range(2 * self.n_tx):
            Hs_flip = Hs - 2.0 * s[k] * Hn[:, k]
            ll_flip = self._ll(Hs_flip, b)
            # LLR for "this real symbol is +1/sqrt2" (bit 0) vs "-1/sqrt2" (bit 1)
            ll_plus = ll_at if s[k] > 0 else ll_flip
            ll_minus = ll_flip if s[k] > 0 else ll_at
            llr_real[k] = ll_plus - ll_minus

        # interleave [Re_0,Im_0,Re_1,Im_1,...] to match detectors.py convention
        out = np.empty(2 * self.n_tx)
        out[0::2] = llr_real[: self.n_tx]
        out[1::2] = llr_real[self.n_tx :]
        return np.clip(out, -_LLR_CLIP, _LLR_CLIP)
