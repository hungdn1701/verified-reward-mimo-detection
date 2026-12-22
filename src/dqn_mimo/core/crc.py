"""Frozen systematic CRC definitions for the JWCN R1 experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class CRCSpec:
    """MSB-first polynomial-division parameters.

    ``polynomial`` omits the leading ``x**width`` coefficient.  The frozen
    experiment uses zero initial remainder and zero final XOR for all widths.
    """

    width: int
    polynomial: int
    initial_register: int = 0
    xor_out: int = 0

    def __post_init__(self) -> None:
        if self.width <= 0:
            raise ValueError("CRC width must be positive")
        limit = 1 << self.width
        for name, value in (
            ("polynomial", self.polynomial),
            ("initial_register", self.initial_register),
            ("xor_out", self.xor_out),
        ):
            if not 0 <= value < limit:
                raise ValueError(f"{name} must fit in {self.width} bits")
        if self.polynomial & 1 == 0:
            raise ValueError("CRC generator must have a nonzero constant term")


CRC_SPECS: dict[int, CRCSpec] = {
    6: CRCSpec(width=6, polynomial=0x21),
    8: CRCSpec(width=8, polynomial=0x9B),
    16: CRCSpec(width=16, polynomial=0x1021),
}


def get_crc_spec(width: int) -> CRCSpec:
    """Return an immutable frozen CRC definition by width."""
    try:
        return CRC_SPECS[int(width)]
    except KeyError as error:
        choices = ", ".join(str(item) for item in sorted(CRC_SPECS))
        raise ValueError(f"unsupported CRC width {width}; expected one of {choices}") from error


def _binary_vector(bits: ArrayLike) -> NDArray[np.int_]:
    vector = np.asarray(bits, dtype=int).reshape(-1)
    if np.any((vector != 0) & (vector != 1)):
        raise ValueError("CRC input must contain only binary values")
    return vector


def crc_remainder(bits: ArrayLike, spec: CRCSpec) -> int:
    """Return the MSB-first polynomial-division remainder."""
    vector = _binary_vector(bits)
    register = spec.initial_register
    top_bit = 1 << (spec.width - 1)
    mask = (1 << spec.width) - 1
    for bit in vector:
        feedback = bool(register & top_bit) ^ bool(bit)
        register = (register << 1) & mask
        if feedback:
            register ^= spec.polynomial
    return register


def compute_crc_bits(data_bits: ArrayLike, spec: CRCSpec) -> NDArray[np.int_]:
    """Return the systematic remainder of ``data_bits * x**width``."""
    data = _binary_vector(data_bits)
    # The direct MSB-first register injects each data bit at the top before
    # shifting, so its post-data state is already the remainder of data*x^L.
    remainder = crc_remainder(data, spec) ^ spec.xor_out
    return np.array(
        [(remainder >> shift) & 1 for shift in range(spec.width - 1, -1, -1)],
        dtype=int,
    )


def append_crc(data_bits: ArrayLike, spec: CRCSpec) -> NDArray[np.int_]:
    """Append the frozen systematic CRC remainder to a data vector."""
    data = _binary_vector(data_bits)
    return np.concatenate([data, compute_crc_bits(data, spec)])


def check_crc(payload: ArrayLike, spec: CRCSpec) -> bool:
    """Return whether a systematic ``data | CRC`` vector divides exactly."""
    if spec.initial_register != 0 or spec.xor_out != 0:
        raise ValueError("check_crc currently supports the frozen zero-register contract")
    return crc_remainder(payload, spec) == 0
