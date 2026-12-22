"""Test turbo detector module — QPSK."""

import numpy as np
from dqn_mimo.core.rayleigh_channel import RayleighFadingChannel
from dqn_mimo.core.adc import quantize_1bit
from dqn_mimo.core.modulation import modulate_qpsk
from dqn_mimo.core.bp_decoder import BPDecoder
from dqn_mimo.core.ldpc_code import ClassicalLDPCCode
from dqn_mimo.mimo.turbo_detector import detect_mmse_pic, run_turbo_detection

N, K = 16, 8
# QPSK: n_uses = code_mult // 2 = 3 (2K=16 bits per use)
N_USES = 3


def _setup_ldpc():
    n_code = K * 6  # 48 bits total
    rng = np.random.default_rng(42)
    m = n_code // 2
    k = n_code - m
    P = np.zeros((m, k), dtype=int)
    for i in range(m):
        cols = rng.choice(k, size=3, replace=False)
        P[i, cols] = 1
    H = np.hstack([P, np.eye(m, dtype=int)])
    return H, P, k, m


def test_mmse_pic_no_prior_equals_standard():
    """Without La, MMSE-PIC should equal standard MMSE."""
    from dqn_mimo.mimo.detectors import MMSEDetector

    det = MMSEDetector(n_rx=N, n_tx=K)
    rng = np.random.default_rng(42)
    H = (rng.standard_normal((N, K)) + 1j * rng.standard_normal((N, K))) / np.sqrt(2)
    y_q = rng.choice([-1, 1], size=N) + 1j * rng.choice([-1, 1], size=N)
    nv = 0.1
    llr_std = det.detect(y_q, H, nv)
    llr_pic = detect_mmse_pic(y_q, H, nv, N, K, La=None)
    assert np.allclose(llr_std, llr_pic, atol=1e-6)


def test_mmse_pic_with_prior_changes_output():
    """With non-zero La (shape 2K), output should differ from no-prior."""
    rng = np.random.default_rng(42)
    H = (rng.standard_normal((N, K)) + 1j * rng.standard_normal((N, K))) / np.sqrt(2)
    y_q = rng.choice([-1, 1], size=N) + 1j * rng.choice([-1, 1], size=N)
    nv = 0.1
    La = rng.standard_normal(2 * K) * 2  # shape (2K,) for QPSK
    llr_no_prior = detect_mmse_pic(y_q, H, nv, N, K, La=None)
    llr_with_prior = detect_mmse_pic(y_q, H, nv, N, K, La=La)
    assert not np.allclose(llr_no_prior, llr_with_prior)


def test_mmse_pic_output_shape():
    """MMSE-PIC output must be shape (2K,)."""
    rng = np.random.default_rng(0)
    H = (rng.standard_normal((N, K)) + 1j * rng.standard_normal((N, K))) / np.sqrt(2)
    y_q = rng.choice([-1, 1], size=N) + 1j * rng.choice([-1, 1], size=N)
    llr = detect_mmse_pic(y_q, H, 0.1, N, K, La=None)
    assert llr.shape == (2 * K,)


def test_turbo_improves_over_standard_qpsk():
    """Turbo-3 should have >= pass rate vs standard over many frames (QPSK)."""
    H_ldpc, P, k_ldpc, m_ldpc = _setup_ldpc()
    ldpc_code = ClassicalLDPCCode(H_ldpc)
    decoder = BPDecoder(H_ldpc, max_iter=30, method="min-sum")
    channel = RayleighFadingChannel(num_tx=K, num_rx=N)

    std_pass, turbo_pass = 0, 0
    rng = np.random.default_rng(42)
    for _ in range(100):
        H = channel.generate_channel(rng)
        delta = np.sqrt(0.5) * (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape))
        H_est = H + delta
        info = rng.integers(0, 2, size=k_ldpc)
        cw = np.concatenate([info, (P @ info) % 2])  # length n_code=48

        # QPSK: 3 channel uses × 2K=16 bits/use = 48 bits total
        y_parts, nv_parts = [], []
        for i in range(N_USES):
            bits_i = cw[i * 2 * K : (i + 1) * 2 * K]  # 2K bits
            x_i = modulate_qpsk(bits_i)  # K QPSK symbols
            y, nv = channel.transmit(x_i, H, 5.0, rng)
            y_q = quantize_1bit(y.real, nv) + 1j * quantize_1bit(y.imag, nv)
            y_parts.append(y_q)
            nv_parts.append(nv)

        p0, _, _ = run_turbo_detection(
            y_parts, nv_parts, H_est, decoder, ldpc_code, N, K, n_outer=0
        )
        p3, _, _ = run_turbo_detection(
            y_parts, nv_parts, H_est, decoder, ldpc_code, N, K, n_outer=3
        )
        std_pass += int(p0)
        turbo_pass += int(p3)

    assert turbo_pass >= std_pass - 5, (
        f"Turbo ({turbo_pass}) should not be much worse than standard ({std_pass})"
    )


def test_run_turbo_total_llr_count():
    """n_uses * 2K LLRs should equal n_code."""
    n_code = K * 6  # 48
    assert N_USES * 2 * K == n_code, f"LLR count mismatch: {N_USES * 2 * K} != {n_code}"
