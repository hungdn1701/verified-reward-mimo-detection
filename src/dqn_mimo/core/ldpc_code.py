"""
Classical LDPC Code (parity-check matrix operations).

Extracted from LDPCQuantum/codes/ldpc.py — ClassicalLDPCCode only.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix


class ClassicalLDPCCode:
    """Classical LDPC code defined by a parity-check matrix H.

    Attributes:
        H: Parity-check matrix (sparse CSR).
        n: Block length (number of variable nodes).
        m: Number of check nodes.
    """

    def __init__(self, H: NDArray[np.int_] | csr_matrix) -> None:
        if not isinstance(H, csr_matrix):
            H = csr_matrix(H)
        self.H = H
        self.m, self.n = H.shape

    @property
    def rate(self) -> float:
        """Code rate R = (n - m) / n (upper bound)."""
        return (self.n - self.m) / self.n

    def syndrome(self, error: NDArray[np.int_]) -> NDArray[np.int_]:
        """Compute syndrome for a given error/codeword vector."""
        return (self.H @ error) % 2

    def check_codeword(self, word: NDArray[np.int_]) -> bool:
        """Check if word is a valid codeword (syndrome = 0)."""
        s = self.syndrome(word)
        return bool(np.all(s == 0))
