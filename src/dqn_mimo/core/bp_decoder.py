"""
Belief Propagation (BP) Decoder for LDPC codes.

Implements the min-sum and sum-product variants of the
belief propagation algorithm for decoding LDPC codes.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix


class BPDecoder:
    """Belief Propagation decoder for binary LDPC codes.

    Supports both sum-product and min-sum decoding algorithms.

    Attributes:
        H: Parity-check matrix (sparse CSR format).
        max_iter: Maximum number of BP iterations.
        method: Decoding method ('sum-product' or 'min-sum').
    """

    def __init__(
        self,
        H: NDArray[np.int_] | csr_matrix,
        max_iter: int = 100,
        method: str = "min-sum",
    ) -> None:
        if not isinstance(H, csr_matrix):
            H = csr_matrix(H)

        self.H = H
        self.max_iter = max_iter
        self.method = method
        self.m, self.n = H.shape

        # Pre-compute adjacency structure
        self._check_to_var: list[NDArray[np.int_]] = []
        self._var_to_check: list[NDArray[np.int_]] = []

        for i in range(self.m):
            self._check_to_var.append(H[i].indices.copy())

        H_csc = H.tocsc()
        for j in range(self.n):
            self._var_to_check.append(H_csc[:, j].indices.copy())

    def decode(
        self,
        syndrome: NDArray[np.int_],
        channel_probs: NDArray[np.float64] | float = 0.05,
    ) -> NDArray[np.int_]:
        """Decode a syndrome using belief propagation.

        Args:
            syndrome: Syndrome vector of length m.
            channel_probs: Error probability per qubit (scalar or array).

        Returns:
            Estimated error vector of length n.
        """
        if np.isscalar(channel_probs):
            channel_probs = np.full(self.n, channel_probs)

        # Initialize log-likelihood ratios (LLR)
        llr = np.log((1 - channel_probs) / channel_probs)

        # Message arrays: check-to-variable and variable-to-check
        c2v = {(i, j): 0.0 for i in range(self.m) for j in self._check_to_var[i]}
        v2c = {(i, j): llr[j] for i in range(self.m) for j in self._check_to_var[i]}

        for _iteration in range(self.max_iter):
            # Check-to-variable messages
            for i in range(self.m):
                neighbors = self._check_to_var[i]
                for j in neighbors:
                    other = [k for k in neighbors if k != j]
                    if self.method == "min-sum":
                        signs = np.prod([np.sign(v2c[(i, k)]) for k in other])
                        min_abs = np.min([np.abs(v2c[(i, k)]) for k in other]) if other else 0
                        c2v[(i, j)] = ((-1) ** syndrome[i]) * signs * min_abs
                    else:  # sum-product
                        product = 1.0
                        for k in other:
                            product *= np.tanh(v2c[(i, k)] / 2)
                        c2v[(i, j)] = (
                            ((-1) ** syndrome[i])
                            * 2
                            * np.arctanh(np.clip(product, -0.9999999, 0.9999999))
                        )

            # Variable-to-check messages
            for j in range(self.n):
                checks = self._var_to_check[j]
                for i in checks:
                    v2c[(i, j)] = llr[j] + sum(c2v[(k, j)] for k in checks if k != i)

            # Hard decision
            total_llr = np.zeros(self.n)
            for j in range(self.n):
                total_llr[j] = llr[j] + sum(c2v[(i, j)] for i in self._var_to_check[j])

            estimation = (total_llr < 0).astype(int)

            # Check if valid
            if np.array_equal((self.H @ estimation) % 2, syndrome):
                return estimation

        # Return best estimate after max iterations
        return estimation

    def decode_llr(
        self,
        channel_llr: NDArray[np.float64],
        damping: float = 0.0,
        clip_factor: float = 0.0,
    ) -> tuple[NDArray[np.int_], int]:
        """Decode from channel LLR values (classical AWGN/fading channel).

        Args:
            channel_llr: Channel LLR values of length n.
                Positive → bit 0, negative → bit 1.
            damping: Damping factor for message updates (0 = no damping).
            clip_factor: Clipping factor for check-to-variable messages
                (0 = no clipping).

        Returns:
            Tuple of (estimated codeword, number of iterations used).
        """
        llr = np.asarray(channel_llr, dtype=float)

        # Initialize variable-to-check messages with channel LLR
        v2c = {}
        for i in range(self.m):
            for j in self._check_to_var[i]:
                v2c[(i, j)] = llr[j]

        c2v = {key: 0.0 for key in v2c}

        for iteration in range(1, self.max_iter + 1):
            # Check-to-variable messages
            c2v_new = {}
            for i in range(self.m):
                neighbors = self._check_to_var[i]
                for j in neighbors:
                    other = [k for k in neighbors if k != j]
                    if not other:
                        c2v_new[(i, j)] = 0.0
                        continue

                    if self.method == "min-sum":
                        signs = 1
                        min_abs = float("inf")
                        for k in other:
                            signs *= np.sign(v2c[(i, k)])
                            min_abs = min(min_abs, abs(v2c[(i, k)]))
                        msg = signs * min_abs
                    else:  # sum-product
                        product = 1.0
                        for k in other:
                            product *= np.tanh(v2c[(i, k)] / 2)
                        product = np.clip(product, -0.9999999, 0.9999999)
                        msg = 2.0 * np.arctanh(product)

                    if clip_factor > 0:
                        msg = np.clip(msg, -clip_factor, clip_factor)

                    if damping > 0:
                        msg = (1 - damping) * msg + damping * c2v.get((i, j), 0.0)

                    c2v_new[(i, j)] = msg

            c2v = c2v_new

            # Variable-to-check messages
            for j in range(self.n):
                checks = self._var_to_check[j]
                total = llr[j] + sum(c2v[(k, j)] for k in checks)
                for i in checks:
                    v2c[(i, j)] = total - c2v[(i, j)]

            # Hard decision
            total_llr = np.zeros(self.n)
            for j in range(self.n):
                total_llr[j] = llr[j] + sum(c2v[(i, j)] for i in self._var_to_check[j])

            estimation = (total_llr < 0).astype(int)

            # Check if valid codeword (all syndromes = 0)
            syndrome = (self.H @ estimation) % 2
            if np.all(syndrome == 0):
                return estimation, iteration

        return estimation, self.max_iter
