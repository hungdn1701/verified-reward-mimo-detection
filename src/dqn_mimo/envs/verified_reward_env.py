"""CRC-verified reward environments for the JWCN R1 protocol.

The conference manuscript established that the LDPC-syndrome reward aliases
once BP converges to a wrong-but-valid codeword (short code, d_min=2), and
demonstrated an eval-only remedy: freeze the policy, embed a CRC-16 in the
payload, and count a packet only when syndrome AND CRC both check
(VSR = TPS exactly, 0 false accepts / 81,000 packets; see
evaluate_crc_verified.py).

This module closes the loop for the journal revision by folding that
verification into the *training* feedback itself:

    verified = (LDPC syndrome == 0) AND (decoded CRC checks)

The frozen 24-bit information field supports CRC-6, CRC-8, and CRC-16
variants with 18, 16, and 8 data bits, respectively.  All use MSB-first
polynomial division, a zero initial register, and zero final XOR.  CRC-16 is
the primary arm.  LDPC parity comes from the same frozen P matrix.  The RNG
stream is untouched because 24 candidate information bits are still drawn
before the payload is formed, keeping subsequent channel/noise draws matched
within a protocol arm.

Variants (see train_verified_reward.py):
    reward_mode="verified", history_mode="verified"  -> DQN-V8  (full system)
    reward_mode="verified", history_mode="syndrome"  -> DQN-V8r (reward-only ablation)
    reward_mode="syndrome", history_mode="syndrome"  -> DQN-S8c (payload control, ~T8)

Both the reward and (for history_mode="verified") the observation history
use only receiver-observable events: the decoder syndrome and the decoded
CRC check, never the transmitted bits.
"""

from __future__ import annotations

import numpy as np

from dqn_mimo.core.crc import append_crc, check_crc, compute_crc_bits, get_crc_spec
from dqn_mimo.envs.mimo_env import (
    MIMODetectionEnv,
    MIMODetectionEnvMixed,
    MIMODetectionEnvVariableLoadMixed,
    PENALTY_PER_COST,
)

DATA_BITS = 8
CRC_BITS = 16
CRC_POLY = get_crc_spec(CRC_BITS).polynomial
CRC_INIT = get_crc_spec(CRC_BITS).initial_register


def crc16_bits(data_bits: np.ndarray) -> np.ndarray:
    """Frozen systematic CRC-16 remainder over a data bit array."""
    return compute_crc_bits(data_bits, get_crc_spec(CRC_BITS))


def crc_ok(codeword_hat: np.ndarray, crc_width: int = CRC_BITS, info_bits: int = 24) -> bool:
    """True when the decoded data bits are consistent with the decoded CRC."""
    payload = np.asarray(codeword_hat[:info_bits], dtype=int)
    if payload.size != info_bits or crc_width >= info_bits:
        return False
    return check_crc(payload, get_crc_spec(crc_width))


class _VerifiedFeedbackMixin:
    """Frozen CRC payload plus verified reward/history on a detection env."""

    def __init__(
        self,
        *args,
        reward_mode: str = "verified",
        history_mode: str = "verified",
        crc_width: int = CRC_BITS,
        **kwargs,
    ) -> None:
        assert reward_mode in ("verified", "syndrome"), reward_mode
        assert history_mode in ("verified", "syndrome"), history_mode
        self.reward_mode = reward_mode
        self.history_mode = history_mode
        self.crc_spec = get_crc_spec(crc_width)
        self.crc_width = self.crc_spec.width
        super().__init__(*args, **kwargs)
        if self.crc_width >= self._ldpc_k:
            raise ValueError(
                f"CRC-{self.crc_width} leaves no data bits in "
                f"the {self._ldpc_k}-bit information field"
            )
        self.data_bits = self._ldpc_k - self.crc_width

    def _encode(self, info_bits):
        data = np.asarray(info_bits[: self.data_bits], dtype=int)
        payload = append_crc(data, self.crc_spec)
        parity = (self._ldpc_P @ payload) % 2
        return np.concatenate([payload, parity])

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        syndrome_pass = bool(info["crc_pass"])
        verified = syndrome_pass and crc_ok(
            info["codeword_hat"],
            crc_width=self.crc_width,
            info_bits=self._ldpc_k,
        )
        info["verified_pass"] = verified
        info["crc_width"] = self.crc_width
        info["data_bits"] = self.data_bits

        if self.reward_mode == "verified":
            base = 1.0 if verified else -0.5
            reward = base - PENALTY_PER_COST * int(info["cost"])
        if self.history_mode == "verified":
            # Base step() already pushed the syndrome event; correct it to the
            # verified event and rebuild the observation from the fixed state.
            self._reward_history.replace_last(verified)
            obs = self._get_obs()
            info["executed_work"]["observation_assemblies"] += 1
        return obs, reward, terminated, truncated, info


class VerifiedRewardEnv(_VerifiedFeedbackMixin, MIMODetectionEnv):
    """Fixed-(channel, sigma2_e, SNR) env with CRC-verified feedback (eval)."""


class VerifiedRewardEnvMixed(_VerifiedFeedbackMixin, MIMODetectionEnvMixed):
    """Per-episode randomized (sigma2_e, SNR, channel) env with CRC-verified
    feedback — the training counterpart of MIMODetectionEnvMixed."""


class VerifiedRewardEnvVariableLoadMixed(
    _VerifiedFeedbackMixin,
    MIMODetectionEnvVariableLoadMixed,
):
    """CRC-verified mixed environment with per-episode user-load sampling."""
