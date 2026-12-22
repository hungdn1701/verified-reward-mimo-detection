"""Tests for CRC reward."""

from __future__ import annotations

import numpy as np
import pytest
from dqn_mimo.rewards.crc_reward import compute_reward, RewardHistory


def test_pass_no_iter():
    assert compute_reward(crc_pass=True, n_turbo_iter=0) == 1.0


def test_fail_no_iter():
    assert compute_reward(crc_pass=False, n_turbo_iter=0) == -0.5


def test_pass_with_iter():
    assert compute_reward(True, 2) == pytest.approx(0.8)


def test_fail_with_iter():
    assert compute_reward(False, 2) == pytest.approx(-0.7)


def test_custom_weights():
    r = compute_reward(True, 1, pass_reward=2.0, iter_penalty=0.3)
    assert r == pytest.approx(1.7)


def test_pass_better_than_fail_even_with_iters():
    """Even with max iters, pass should give more reward than fail with no iters."""
    # pass với 2 iter = 1.0 - 0.2 = 0.8
    # fail với 0 iter = -0.5
    assert compute_reward(True, 2) > compute_reward(False, 0)


def test_reward_history_init():
    h = RewardHistory(window=5)
    assert np.allclose(h.get_history_vector(), [0, 0, 0, 0, 0])


def test_reward_history_update():
    h = RewardHistory(window=3)
    h.update(True)
    h.update(False)
    h.update(True)
    assert np.allclose(h.get_history_vector(), [1, 0, 1])
    assert h.get_pass_rate() == pytest.approx(2 / 3)


def test_reward_history_reset():
    h = RewardHistory(window=5)
    for _ in range(10):
        h.update(True)
    h.reset()
    assert h.get_pass_rate() == 0.0
