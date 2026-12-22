"""Gray-coded QPSK modulation for 1-bit ADC MIMO.

QPSK maps 2 bits → 1 complex symbol with unit average power:
  (b_re, b_im) → (1-2*b_re)/√2 + j*(1-2*b_im)/√2

Constellation: {(±1 ± j)/√2}, |s|² = 1.

Compatibility with 1-bit ADC:
  sign(Re(y)) detects the Re sub-stream (b_re) independently.
  sign(Im(y)) detects the Im sub-stream (b_im) independently.
  Both streams share the same real-valued equivalent channel model.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

SQRT2_INV: float = 1.0 / np.sqrt(2.0)


def modulate_qpsk(bits: NDArray[np.int_]) -> NDArray[np.complex128]:
    """Gray-coded QPSK: bits shape (2K,) → complex symbols shape (K,).

    Bit ordering: [b_re_0, b_im_0, b_re_1, b_im_1, ...]
      b_re_k → Re(s_k): 0 → +1/√2, 1 → -1/√2
      b_im_k → Im(s_k): 0 → +1/√2, 1 → -1/√2
    """
    bits = np.asarray(bits, dtype=np.int_)
    assert bits.ndim == 1 and len(bits) % 2 == 0, (
        f"bits must be 1-D even-length, got shape {bits.shape}"
    )
    b_re = bits[0::2].astype(np.float64)
    b_im = bits[1::2].astype(np.float64)
    return SQRT2_INV * ((1.0 - 2.0 * b_re) + 1j * (1.0 - 2.0 * b_im))


def demodulate_qpsk_hard(symbols: NDArray[np.complex128]) -> NDArray[np.int_]:
    """Hard decision for QPSK: symbols shape (K,) → bits shape (2K,).

    Output bit ordering matches modulate_qpsk: [b_re_0, b_im_0, ...].
    """
    symbols = np.asarray(symbols)
    out = np.empty(2 * len(symbols), dtype=np.int_)
    out[0::2] = (symbols.real < 0.0).astype(np.int_)
    out[1::2] = (symbols.imag < 0.0).astype(np.int_)
    return out
