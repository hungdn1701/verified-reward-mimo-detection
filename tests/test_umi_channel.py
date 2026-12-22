"""Test UMi channel model."""

import numpy as np
from dqn_mimo.core.umi_channel import create_channel, CHANNEL_CONFIGS


def test_channel_shape():
    ch = create_channel(num_tx=8, num_rx=16, model="umi_nlos")
    H = ch.generate_channel(np.random.default_rng(42))
    assert H.shape == (16, 8)
    assert H.dtype == np.complex128


def test_rayleigh_equivalent():
    """rho=0 should give same distribution as RayleighFadingChannel."""
    ch = create_channel(num_tx=8, num_rx=16, model="rayleigh")
    rng = np.random.default_rng(42)
    Hs = [ch.generate_channel(rng) for _ in range(500)]
    # Mean power ≈ 1 per element
    mean_power = np.mean([np.mean(np.abs(H) ** 2) for H in Hs])
    assert abs(mean_power - 1.0) < 0.1


def test_correlation_increases_cond():
    """Higher rho → higher condition number."""
    rng = np.random.default_rng(42)
    conds = {}
    for model in ["rayleigh", "umi_nlos", "umi_nlos_high", "umi_los"]:
        ch = create_channel(8, 16, model=model)
        cs = [np.linalg.cond(ch.generate_channel(rng)) for _ in range(100)]
        conds[model] = np.mean(cs)
    assert conds["rayleigh"] < conds["umi_nlos"] < conds["umi_nlos_high"]


def test_transmit_interface():
    ch = create_channel(8, 16, model="umi_nlos")
    rng = np.random.default_rng(42)
    H = ch.generate_channel(rng)
    x = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=float)
    y, nv = ch.transmit(x, H, snr_db=10.0, rng=rng)
    assert y.shape == (16,)
    assert nv > 0


def test_all_configs_exist():
    for name in CHANNEL_CONFIGS:
        ch = create_channel(8, 16, model=name)
        H = ch.generate_channel(np.random.default_rng(0))
        assert H.shape == (16, 8)
