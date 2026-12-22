"""Tests for core modules: BP decoder, channels, ADC, LDPC code."""

import numpy as np

from dqn_mimo.core.bp_decoder import BPDecoder
from dqn_mimo.core.awgn_channel import AWGNChannel
from dqn_mimo.core.rayleigh_channel import RayleighFadingChannel
from dqn_mimo.core.adc import get_varphi, quantize_1bit
from dqn_mimo.core.ldpc_code import ClassicalLDPCCode


class TestBPDecoder:
    def test_decode_perfect(self):
        H = np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1]])
        decoder = BPDecoder(H, max_iter=50, method="sum-product")
        llr = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
        decoded, _ = decoder.decode_llr(llr)
        np.testing.assert_array_equal(decoded, [0, 0, 0, 0, 0])


class TestChannels:
    def test_awgn(self):
        channel = AWGNChannel(snr_db=20.0)
        rng = np.random.default_rng(42)
        llr = channel.transmit(np.zeros(100, dtype=int), rng=rng)
        assert np.all(llr > 0)

    def test_rayleigh(self):
        ch = RayleighFadingChannel(num_tx=4, num_rx=8)
        H = ch.generate_channel(np.random.default_rng(42))
        assert H.shape == (8, 4)


class TestLDPCCode:
    def test_codeword_check(self):
        H = np.array([[1, 1, 0, 1], [0, 1, 1, 1]])
        code = ClassicalLDPCCode(H)
        assert code.check_codeword(np.array([0, 0, 0, 0]))
        assert not code.check_codeword(np.array([1, 0, 0, 0]))


class TestADC:
    def test_varphi(self):
        assert get_varphi(1.0) == 0.6261

    def test_1bit_sign(self):
        signal = np.array([1.5, -0.3, 0.01, -2.0])
        result = quantize_1bit(signal, noise_variance=1.0)
        np.testing.assert_array_equal(np.sign(result), np.sign(signal))
