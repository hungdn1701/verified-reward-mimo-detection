"""Protocol tests for matched CRC-6/8/16 outer-check experiments."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def _crc():
    return importlib.import_module("dqn_mimo.core.crc")


def _long_division_remainder(data: np.ndarray, width: int, polynomial: int) -> np.ndarray:
    """Independent GF(2) reference for message times x**width modulo g(x)."""
    dividend = [int(x) for x in data] + [0] * width
    divisor = [1] + [int(x) for x in f"{polynomial:0{width}b}"]
    for start in range(len(data)):
        if dividend[start]:
            for offset, coefficient in enumerate(divisor):
                dividend[start + offset] ^= coefficient
    return np.asarray(dividend[-width:], dtype=int)


@pytest.mark.parametrize("width", [6, 8, 16])
def test_crc_variants_match_frozen_polynomial_division(width):
    crc = _crc()
    protocol = json.loads(
        (ROOT / "configs" / "jwcn_r1" / "protocol.json").read_text(encoding="utf-8")
    )
    frozen = next(item for item in protocol["crc"]["variants"] if item["width"] == width)
    spec = crc.get_crc_spec(width)
    rng = np.random.default_rng(10_000 + width)
    data = rng.integers(0, 2, size=frozen["data_bits"], dtype=int)

    assert spec.polynomial == int(frozen["polynomial_without_top_bit_hex"], 16)
    assert spec.initial_register == 0
    expected = _long_division_remainder(data, width, spec.polynomial)
    actual = crc.compute_crc_bits(data, spec)
    np.testing.assert_array_equal(actual, expected)
    assert crc.check_crc(np.concatenate([data, actual]), spec)


@pytest.mark.parametrize("width", [6, 8, 16])
def test_each_crc_detects_every_single_bit_flip_in_24_bit_information_field(width):
    crc = _crc()
    spec = crc.get_crc_spec(width)
    rng = np.random.default_rng(20_000 + width)
    data = rng.integers(0, 2, size=24 - width, dtype=int)
    payload = crc.append_crc(data, spec)

    assert payload.shape == (24,)
    assert crc.check_crc(payload, spec)
    for index in range(payload.size):
        corrupted = payload.copy()
        corrupted[index] ^= 1
        assert not crc.check_crc(corrupted, spec), (width, index)


def test_crc16_environment_wrapper_uses_frozen_zero_register_contract():
    crc = _crc()
    verified_env = importlib.import_module("dqn_mimo.envs.verified_reward_env")
    data = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=int)

    expected = crc.compute_crc_bits(data, crc.get_crc_spec(16))
    np.testing.assert_array_equal(verified_env.crc16_bits(data), expected)


@pytest.mark.parametrize(
    ("width", "data_bits"),
    [(6, 18), (8, 16), (16, 8)],
)
def test_verified_environment_supports_each_frozen_crc_width(width, data_bits):
    verified_env = importlib.import_module("dqn_mimo.envs.verified_reward_env")
    env = verified_env.VerifiedRewardEnv(
        n_rx=16,
        n_tx=8,
        n_code=48,
        crc_width=width,
        max_steps=1,
    )
    candidate = np.arange(env._ldpc_k, dtype=int) % 2
    codeword = env._encode(candidate)

    assert env.data_bits == data_bits
    assert codeword.shape == (48,)
    assert np.all(env._ldpc_code.syndrome(codeword) == 0)
    assert verified_env.crc_ok(
        codeword,
        crc_width=width,
        info_bits=env._ldpc_k,
    )
    env.close()
