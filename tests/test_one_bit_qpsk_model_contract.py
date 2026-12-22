"""Scientific contract tests for the corrected one-bit QPSK receiver.

These tests intentionally reject the pre-R1 receiver.  Exact sign samples and
Gaussian Bussgang receiver approximations are separate contracts.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
from pathlib import Path

import numpy as np

from dqn_mimo.core.adc import quantize_1bit
from dqn_mimo.core.bp_decoder import BPDecoder
from dqn_mimo.envs.mimo_env import MIMODetectionEnv


ROOT = Path(__file__).resolve().parents[1]
ONE_BIT_LEVEL = 1.0 / np.sqrt(2.0)


def _model():
    """Import inside each test so a missing implementation is a RED result."""
    return importlib.import_module("dqn_mimo.core.one_bit")


def test_protocol_file_matches_detached_sha256():
    protocol_path = ROOT / "configs" / "jwcn_r1" / "protocol.json"
    digest_path = protocol_path.with_suffix(".sha256")
    expected = digest_path.read_text(encoding="utf-8").split()[0]
    actual = hashlib.sha256(protocol_path.read_bytes()).hexdigest()

    assert actual == expected
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    assert protocol["protocol_id"] == "jwcn-r1-p0-v1"
    assert protocol["code"]["decoder"]["max_inner_iterations_per_pass"] == 30


def test_exact_real_sign_alphabet_is_noise_independent_and_defines_zero():
    signal = np.array([-3.0, -1e-12, 0.0, 2.0])
    low_noise = quantize_1bit(signal, noise_variance=0.01)
    high_noise = quantize_1bit(signal, noise_variance=9.0)
    expected = np.array([-1.0, -1.0, 1.0, 1.0]) * ONE_BIT_LEVEL

    np.testing.assert_array_equal(low_noise, expected)
    np.testing.assert_array_equal(high_noise, expected)


def test_exact_complex_quantizer_has_unit_power():
    model = _model()
    z = np.array([1.2 + 3.0j, -0.4 + 0.0j, 0.0 - 2.1j, 0.0 + 0.0j])
    q = model.quantize_complex(z)
    expected = ONE_BIT_LEVEL * np.array([1 + 1j, -1 + 1j, 1 - 1j, 1 + 1j])

    np.testing.assert_array_equal(q, expected)
    np.testing.assert_allclose(np.abs(q) ** 2, 1.0, atol=0.0, rtol=0.0)


def test_scalar_gain_includes_users_channel_power_and_noise():
    model = _model()
    gain = model.scalar_bussgang_gain(
        n_users=8,
        noise_variance=0.2,
        symbol_power=1.0,
        channel_variance=1.0,
    )
    expected = np.sqrt(2.0 / np.pi) / np.sqrt(8.2)

    np.testing.assert_allclose(gain, expected, rtol=1e-14, atol=0.0)


def test_diagonal_gain_and_effective_noise_use_declared_scaling():
    model = _model()
    c_y = np.diag([2.0, 5.0]).astype(np.complex128)
    noise_variance = 0.25
    gain = model.bussgang_diagonal_gain(c_y)
    expected_gain = np.sqrt(2.0 / np.pi) / np.sqrt([2.0, 5.0])
    np.testing.assert_allclose(gain, expected_gain, rtol=1e-14, atol=0.0)

    c_v = model.effective_noise_covariance(
        c_y,
        noise_variance=noise_variance,
        gain=gain,
        diagonal_residual=True,
    )
    expected_complex = gain**2 * noise_variance + 1.0 - 2.0 / np.pi
    np.testing.assert_allclose(np.diag(c_v).real, expected_complex, rtol=1e-13)
    np.testing.assert_allclose(c_v - np.diag(np.diag(c_v)), 0.0, atol=1e-15)

    c_v_real = model.complex_covariance_to_real(c_v)
    np.testing.assert_allclose(
        np.diag(c_v_real),
        np.concatenate([expected_complex, expected_complex]) / 2.0,
        rtol=1e-13,
    )


def test_gaussian_bussgang_cross_covariance_matches_diagonal_gain():
    model = _model()
    rng = np.random.default_rng(260825)
    c_y = np.array(
        [[2.0, 0.65 + 0.20j], [0.65 - 0.20j, 1.3]],
        dtype=np.complex128,
    )
    n_samples = 160_000
    white = (
        rng.standard_normal((2, n_samples)) + 1j * rng.standard_normal((2, n_samples))
    ) / np.sqrt(2.0)
    y = np.linalg.cholesky(c_y) @ white
    q = model.quantize_complex(y)
    regression = (q @ y.conj().T / n_samples) @ np.linalg.inv(c_y)
    expected = np.diag(model.bussgang_diagonal_gain(c_y))

    np.testing.assert_allclose(regression, expected, rtol=0.0, atol=1.2e-2)


def test_correlated_gaussian_input_produces_colored_residual():
    model = _model()
    c_y = np.array(
        [[1.0, 0.72 + 0.18j], [0.72 - 0.18j, 1.0]],
        dtype=np.complex128,
    )
    c_eta = model.gaussian_residual_covariance(c_y)

    np.testing.assert_allclose(np.diag(c_eta).real, 1.0 - 2.0 / np.pi, rtol=1e-13)
    assert abs(c_eta[0, 1]) > 1e-2
    np.testing.assert_allclose(c_eta, c_eta.conj().T, atol=1e-14)
    assert np.linalg.eigvalsh(c_eta).min() >= -1e-12


def test_qpsk_prior_moments_use_half_energy_per_real_component():
    model = _model()
    llr = np.array([-4.0, 0.0, 3.0])
    mean, variance = model.qpsk_prior_moments(llr)
    expected_mean = ONE_BIT_LEVEL * np.tanh(llr / 2.0)
    expected_variance = 0.5 - expected_mean**2

    np.testing.assert_allclose(mean, expected_mean, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(variance, expected_variance, rtol=1e-14, atol=0.0)
    assert variance[1] == 0.5


def test_receiver_builder_uses_complex_marginal_power_once():
    detectors = importlib.import_module("dqn_mimo.mimo.detectors")
    h_est = np.array([[1.0 + 0.5j], [0.25 - 1.5j]])
    noise_variance = 0.2
    h_eff, noise_real, gain = detectors._bussgang_receiver_model(
        h_est,
        noise_variance,
        covariance_mode="diagonal",
    )
    input_power = np.sum(np.abs(h_est) ** 2, axis=1) + noise_variance
    expected_gain = np.sqrt(2.0 / np.pi) / np.sqrt(input_power)
    expected_h_eff = detectors._build_H_full(expected_gain[:, None] * h_est)
    expected_complex_noise = expected_gain**2 * noise_variance + 1.0 - 2.0 / np.pi

    np.testing.assert_allclose(gain, expected_gain, rtol=1e-13)
    np.testing.assert_allclose(h_eff, expected_h_eff, rtol=1e-13)
    np.testing.assert_allclose(
        np.diag(noise_real),
        np.concatenate([expected_complex_noise, expected_complex_noise]) / 2.0,
        rtol=1e-13,
    )


def test_receiver_builder_exposes_matched_colored_sensitivity_arm():
    detectors = importlib.import_module("dqn_mimo.mimo.detectors")
    h_est = np.array([[1.0 + 0.0j], [0.85 + 0.1j]])
    diagonal = detectors._bussgang_receiver_model(
        h_est,
        0.1,
        covariance_mode="diagonal",
    )
    colored = detectors._bussgang_receiver_model(
        h_est,
        0.1,
        covariance_mode="colored",
    )

    np.testing.assert_allclose(diagonal[0], colored[0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(diagonal[2], colored[2], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(diagonal[1] - np.diag(np.diag(diagonal[1])), 0.0)
    assert np.max(np.abs(colored[1] - np.diag(np.diag(colored[1])))) > 1e-3


def test_qpsk_llr_variance_includes_residual_multiuser_interference():
    detectors = importlib.import_module("dqn_mimo.mimo.detectors")
    h_eff = np.array([[1.0, 0.5], [0.0, 1.0]])
    weight = np.eye(2)
    noise_real = 0.1 * np.eye(2)
    x_hat = np.full(2, ONE_BIT_LEVEL)
    llr = detectors._linear_qpsk_llr(x_hat, weight, h_eff, noise_real)

    np.testing.assert_allclose(llr, [1.0 / 0.225, 10.0], rtol=1e-13)


def test_receiver_paths_do_not_import_legacy_varphi_table():
    module_names = (
        "dqn_mimo.mimo.detectors",
        "dqn_mimo.mimo.turbo_detector",
        "dqn_mimo.mimo.near_ml_detector",
        "dqn_mimo.envs.mimo_env",
    )
    offenders = []
    for name in module_names:
        source = inspect.getsource(importlib.import_module(name))
        if "get_varphi" in source or "0.6261" in source:
            offenders.append(name)

    assert not offenders, f"legacy varphi leaked into receiver paths: {offenders}"


def test_turbo_bp_reports_early_stop_below_thirty_iteration_cap():
    turbo = importlib.import_module("dqn_mimo.mimo.turbo_detector")
    parity_check = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=int)
    decoder = BPDecoder(parity_check, max_iter=30, method="min-sum")
    bits, posterior, iterations = turbo.bp_decode_posterior(
        decoder,
        np.full(4, 8.0),
        damping=0.2,
        clip_factor=10.0,
    )

    np.testing.assert_array_equal(bits, np.zeros(4, dtype=int))
    assert posterior.shape == (4,)
    assert iterations == 1
    assert 1 <= iterations <= 30


def test_observation_snr_affine_and_reset_state_are_frozen():
    env = MIMODetectionEnv(n_rx=8, n_tx=4, snr_db=2.5, max_steps=1)
    first, _ = env.reset(seed=260825)
    env._reward_history.update(True)
    env._last_action = 4
    reset, _ = env.reset(seed=260825)

    assert first[3] == 0.5
    np.testing.assert_array_equal(reset[4:9], np.zeros(5))
    assert reset[9] == 0.0
    np.testing.assert_array_equal(first, reset)
    env.close()
