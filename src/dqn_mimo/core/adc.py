"""
ADC (Analog-to-Digital Converter) Quantization Models.

Implements multi-level ADC quantization for MIMO systems,
extracted from FER_MIMO_ADC_v2.cpp and related legacy files.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from dqn_mimo.core.one_bit import quantize_real

# Legacy AQNM efficiency lookup for multibit compatibility.  These values are
# not one-bit amplitude Bussgang regression gains.
VARPHI_TABLE: dict[float, float] = {
    1.0: 0.6261,
    1.58: 0.8095,
    2.0: 0.8796,
    3.0: 0.9628,
    4.0: 0.9885,
    5.0: 0.9963,
}

# Quantization scaling factor (Lsn) lookup
LSN_TABLE: dict[float, float] = {
    1.0: 1.699,
    1.58: 1.922,
    2.0: 2.091,
    3.0: 2.461,
    4.0: 2.791,
    5.0: 3.028,
}


def get_varphi(adc_bits: float) -> float:
    """Get quantization efficiency for given ADC resolution."""
    if adc_bits in VARPHI_TABLE:
        return VARPHI_TABLE[adc_bits]
    closest = min(VARPHI_TABLE.keys(), key=lambda k: abs(k - adc_bits))
    return VARPHI_TABLE[closest]


def get_lsn(adc_bits: float) -> float:
    """Get quantization scaling factor for given ADC resolution."""
    if adc_bits in LSN_TABLE:
        return LSN_TABLE[adc_bits]
    closest = min(LSN_TABLE.keys(), key=lambda k: abs(k - adc_bits))
    return LSN_TABLE[closest]


def quantize_1bit(
    signal: NDArray[np.float64],
    noise_variance: float | None = None,
    lsn: float | None = None,
) -> NDArray[np.float64]:
    """Exact normalized real-component one-bit sign quantization.

    Args:
        signal: Input signal array of shape (num_rx, block_length).
        noise_variance: Deprecated compatibility argument.  The exact output
            alphabet does not depend on AWGN variance.
        lsn: Legacy level scaling is forbidden for the exact one-bit path.

    Returns:
        Samples in ``{-1/sqrt(2), +1/sqrt(2)}``, with zero mapped positive.
    """
    del noise_variance
    if lsn is not None:
        raise ValueError("lsn scaling is incompatible with the normalized one-bit ADC")
    return quantize_real(signal)


def quantize_multibit(
    signal: NDArray[np.float64],
    adc_bits: int,
    noise_variance: float,
    channel_power: NDArray[np.float64] | float = 1.0,
) -> NDArray[np.float64]:
    """Multi-bit uniform midrise quantizer.

    Implements the quantization scheme from the legacy C++ code
    with configurable number of bits.

    Args:
        signal: Input signal.
        adc_bits: Number of ADC bits (1-5).
        noise_variance: Noise variance.
        channel_power: Channel power per receive antenna.

    Returns:
        Quantized output signal.
    """
    if adc_bits <= 1:
        return quantize_1bit(signal, noise_variance)

    num_levels = 2**adc_bits
    lsn = get_lsn(float(adc_bits))
    scale = np.sqrt(np.asarray(channel_power) + noise_variance) * lsn

    # Normalize
    normalized = signal / np.where(scale > 0, scale, 1.0)

    # Uniform quantization: clip and round to nearest level
    step = 2.0 / num_levels
    clipped = np.clip(normalized, -1.0, 1.0 - step)
    quantized = np.floor(clipped / step) * step + step / 2

    return quantized * scale
