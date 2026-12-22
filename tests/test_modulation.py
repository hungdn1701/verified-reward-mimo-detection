"""Tests for QPSK modulation module."""

import numpy as np
import pytest
from dqn_mimo.core.modulation import modulate_qpsk, demodulate_qpsk_hard, SQRT2_INV


RNG = np.random.default_rng(0)


def test_qpsk_roundtrip_all_zero():
    bits = np.zeros(16, dtype=int)
    assert np.all(demodulate_qpsk_hard(modulate_qpsk(bits)) == bits)


def test_qpsk_roundtrip_all_one():
    bits = np.ones(16, dtype=int)
    assert np.all(demodulate_qpsk_hard(modulate_qpsk(bits)) == bits)


def test_qpsk_roundtrip_random():
    bits = RNG.integers(0, 2, 64)
    assert np.all(demodulate_qpsk_hard(modulate_qpsk(bits)) == bits)


def test_qpsk_output_shape():
    bits = RNG.integers(0, 2, 16)
    symbols = modulate_qpsk(bits)
    assert symbols.shape == (8,)


def test_qpsk_demodulate_shape():
    symbols = modulate_qpsk(RNG.integers(0, 2, 16))
    bits_hat = demodulate_qpsk_hard(symbols)
    assert bits_hat.shape == (16,)


def test_qpsk_unit_symbol_power():
    """Each QPSK symbol has magnitude 1 (unit average power)."""
    bits = RNG.integers(0, 2, 64)
    symbols = modulate_qpsk(bits)
    np.testing.assert_allclose(np.abs(symbols), 1.0, atol=1e-10)


def test_qpsk_per_component_power():
    """Re and Im each have magnitude 1/√2."""
    bits = RNG.integers(0, 2, 64)
    symbols = modulate_qpsk(bits)
    np.testing.assert_allclose(np.abs(symbols.real), SQRT2_INV, atol=1e-10)
    np.testing.assert_allclose(np.abs(symbols.imag), SQRT2_INV, atol=1e-10)


def test_qpsk_all_four_symbols():
    """All four QPSK points are reachable."""
    all_bits = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=int).ravel()
    symbols = modulate_qpsk(all_bits)
    expected = SQRT2_INV * np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j])
    np.testing.assert_allclose(symbols, expected, atol=1e-10)


def test_qpsk_bit_ordering():
    """b_re maps to Re, b_im maps to Im."""
    # bits = [b_re=1, b_im=0] → symbol = -1/√2 + j/√2
    bits = np.array([1, 0], dtype=int)
    sym = modulate_qpsk(bits)
    assert sym[0].real < 0  # b_re=1 → Re = -1/√2
    assert sym[0].imag > 0  # b_im=0 → Im = +1/√2


def test_qpsk_odd_length_raises():
    with pytest.raises(AssertionError):
        modulate_qpsk(np.array([0, 1, 0], dtype=int))
