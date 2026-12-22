"""LDPC syndrome-based reward + history tracker.

The public function names retain the legacy ``crc`` wording for backward
compatibility; the pass/fail event is a zero LDPC syndrome, not a separate
CRC code.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


REWARD_CRC_PASS = 1.0
REWARD_CRC_FAIL = -0.5
PENALTY_PER_ITER = -0.1


def compute_reward(
    crc_pass: bool,
    n_turbo_iter: int = 0,
    pass_reward: float = REWARD_CRC_PASS,
    fail_penalty: float = REWARD_CRC_FAIL,
    iter_penalty: float = -PENALTY_PER_ITER,
) -> float:
    base = pass_reward if crc_pass else fail_penalty
    return base - iter_penalty * n_turbo_iter


def compute_crc_from_syndrome(syndrome: NDArray[np.int_]) -> bool:
    """Return True when the decoded word has zero LDPC syndrome."""
    return bool(np.all(syndrome == 0))


def compute_batch_reward(crc_results: NDArray[np.bool_], n_iters: int) -> float:
    base = np.where(crc_results, REWARD_CRC_PASS, REWARD_CRC_FAIL).mean()
    return float(base + PENALTY_PER_ITER * n_iters)


class RewardHistory:
    def __init__(self, window: int = 5) -> None:
        self._window = window
        self._history: list[int] = [0] * window

    def reset(self) -> None:
        self._history = [0] * self._window

    def update(self, crc_pass: bool) -> None:
        self._history.pop(0)
        self._history.append(int(crc_pass))

    def replace_last(self, crc_pass: bool) -> None:
        """Overwrite the most recent entry (verified-feedback envs correct the
        syndrome-pass entry written by the base env's step)."""
        self._history[-1] = int(crc_pass)

    def get_history_vector(self) -> NDArray[np.float32]:
        return np.array(self._history, dtype=np.float32)

    def get_pass_rate(self) -> float:
        return float(np.mean(self._history))
