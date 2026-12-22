"""Production Gymnasium environment for DQN MIMO detection (T4).

System model:
    - Uplink 1-bit QPSK MIMO: K users → N antennas at BS
    - Channel: Rayleigh block fading (H fixed per episode)
    - Imperfect CSI: H_est = H_true + ΔH, ΔH ~ CN(0, sigma2_e)
    - Modulation: Gray-coded QPSK (2 bits/symbol)
    - LDPC: systematic, rate 1/2, with a fixed n_code override for load studies
    - 1-bit ADC with Bussgang linearization
    - Detector outputs LLR → BP decoder → LDPC syndrome pass check
    - QPSK: n_uses = n_code / (2K) channel uses

State (10-dim, deployable design):
    [log10 pilot_residual_ratio, log10(cond Ĥ), K/N, snr_norm,
     syndrome_pass_history (5), action_last_norm]

# Action (Discrete 5):
#     0=MMSE (cost=1), 1=ZF (cost=1), 2=MRC (cost=1)
#     3=Turbo-2iter MMSE-PIC (cost=2), 4=Turbo-3iter MMSE-PIC (cost=3)

Reward:
    +1.0 (zero-syndrome pass) or -0.5 (syndrome fail) - 0.05 * cost
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from dqn_mimo.core.adc import quantize_1bit
from dqn_mimo.core.bp_decoder import BPDecoder
from dqn_mimo.core.ldpc_code import ClassicalLDPCCode
from dqn_mimo.core.modulation import modulate_qpsk
from dqn_mimo.mimo.detectors import (
    CovarianceMode,
    _bussgang_receiver_model,
    make_detector_registry,
)
from dqn_mimo.rewards.crc_reward import RewardHistory
from dqn_mimo.core.umi_channel import create_channel as create_umi_channel

SNR_DB_TRAIN_MIN = -5.0
SNR_DB_TRAIN_MAX = 10.0
OBS_DIM = 10
N_ACTIONS = 5
PENALTY_PER_COST = 0.05
PILOT_RESIDUAL_EPS = 1e-12

ACTION_CONFIG = {
    # detector_idx: 0=MMSE, 1=ZF, 2=MRC
    0: {"detector": "mmse", "detector_idx": 0, "turbo_iters": 0, "cost": 1},
    1: {"detector": "zf", "detector_idx": 1, "turbo_iters": 0, "cost": 1},
    2: {"detector": "mrc", "detector_idx": 2, "turbo_iters": 0, "cost": 1},
    3: {"detector": "mmse", "detector_idx": 0, "turbo_iters": 2, "cost": 2},
    4: {"detector": "mmse", "detector_idx": 0, "turbo_iters": 3, "cost": 3},
}
HIST_WINDOW = 5


def compute_reward_t8(crc_pass: bool, cost: int) -> float:
    """Reward with reduced penalty per cost unit (uses PENALTY_PER_COST).

    base = +1.0 for zero-syndrome pass, -0.5 for fail.
    Subtract `PENALTY_PER_COST * cost`.
    """
    base = 1.0 if crc_pass else -0.5
    return base - PENALTY_PER_COST * cost


class MIMODetectionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        n_rx: int = 64,
        n_tx: int = 8,
        snr_db: float = 5.0,
        csi_error_var: float = 0.0,
        csi_feature_mode: str = "proxy",
        channel_model: str = "rayleigh",
        code_mult: int = 6,
        n_code: int | None = None,
        max_steps: int = 100,
        code_seed: int = 42,
        covariance_mode: CovarianceMode = "diagonal",
    ) -> None:
        super().__init__()
        self.n_rx = n_rx
        self.n_tx = n_tx
        self.snr_db = snr_db
        self.csi_error_var = csi_error_var
        assert csi_feature_mode == "proxy", (
            "csi_feature_mode='oracle' was removed; use deployable proxy observations only"
        )
        self.csi_feature_mode = csi_feature_mode
        self.max_steps = max_steps
        self.covariance_mode = covariance_mode

        assert csi_error_var >= 0.0, f"csi_error_var must be non-negative, got {csi_error_var}"
        resolved_n_code = n_tx * code_mult if n_code is None else int(n_code)
        if resolved_n_code <= 0 or resolved_n_code % (2 * n_tx) != 0:
            raise ValueError(
                "n_code must be positive and divisible by 2*n_tx for complete QPSK uses"
            )
        self.n_code = resolved_n_code
        self.code_mult = resolved_n_code // n_tx
        # QPSK: each channel use carries 2*n_tx coded bits.
        self._n_uses = resolved_n_code // (2 * n_tx)

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(OBS_DIM,), dtype=np.float32)
        self.channel_model = channel_model
        self._channel = create_umi_channel(num_tx=n_tx, num_rx=n_rx, model=channel_model)
        self._reward_history = RewardHistory(window=HIST_WINDOW)

        H_ldpc, self._ldpc_P, self._ldpc_k, self._ldpc_m = self._build_ldpc(
            self.n_code, seed=code_seed
        )
        self._ldpc_code = ClassicalLDPCCode(H_ldpc)
        self._decoder = BPDecoder(H_ldpc, max_iter=30, method="min-sum")
        self._detectors = make_detector_registry(
            n_rx=n_rx,
            n_tx=n_tx,
            covariance_mode=covariance_mode,
        )

        self._H_true = None
        self._H_est = None
        self._pilot_residual_log = 0.0
        self._condition_log = 0.0
        self._rng = np.random.default_rng()
        self._step_count = 0
        self._last_action = 0

    def action_masks(self):
        return np.array([1, 1, 1, 1, 1], dtype=np.int8)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._H_true = self._channel.generate_channel(self._rng)

        if self.csi_error_var > 0.0:
            noise_re = self._rng.standard_normal((self.n_rx, self.n_tx))
            noise_im = self._rng.standard_normal((self.n_rx, self.n_tx))
            delta_H = np.sqrt(self.csi_error_var / 2) * (noise_re + 1j * noise_im)
            self._H_est = self._H_true + delta_H
        else:
            self._H_est = self._H_true.copy()

        self._pilot_residual_log = self._compute_pilot_residual_log()
        self._condition_log = self._compute_condition_log()
        self._reward_history.reset()
        self._step_count = 0
        self._last_action = 0

        observation = self._get_obs()
        return observation, {
            "executed_reset_work": {
                "condition_number_svd_calls": 1,
                "condition_number_svd_rows": int(self.n_rx),
                "condition_number_svd_columns": int(self.n_tx),
                "pilot_residual_evaluations": 1,
                "pilot_length_symbols": int(max(1, self.n_tx)),
                "pilot_receiver_model_builds": 1,
                "pilot_covariance_eigendecomposition_2n_rx_calls": 1,
                "initial_observation_assemblies": 1,
            }
        }

    def step(self, action):
        """New step: supports turbo detection (iterative detect↔decode) and cost-aware reward.

        ACTION_CONFIG entries provide `detector_idx` (0=MMSE,1=ZF,2=MRC),
        `turbo_iters` (outer turbo iterations), and `cost` (integer cost units).
        """
        assert self._H_true is not None, "Call reset() before step()."
        action = int(action)
        cfg = ACTION_CONFIG[action]
        detector = self._detectors[cfg["detector_idx"]]
        n_turbo = int(cfg["turbo_iters"])
        cost = int(cfg["cost"])

        # Encode
        info_bits = self._rng.integers(0, 2, size=self._ldpc_k)
        codeword = self._encode(info_bits)

        # Transmit + detect (QPSK: 2*n_tx bits per channel use = n_tx complex symbols)
        y_parts, nv_parts = [], []
        ch_llr_parts = []
        for i in range(self._n_uses):
            # 2K bits → K QPSK symbols per channel use
            bits_i = codeword[i * 2 * self.n_tx : (i + 1) * 2 * self.n_tx]
            x_i = modulate_qpsk(bits_i)  # (K,) complex
            y, nv = self._channel.transmit(x_i, self._H_true, self.snr_db, self._rng)
            y_q = quantize_1bit(y.real, nv) + 1j * quantize_1bit(y.imag, nv)
            y_parts.append(y_q)
            nv_parts.append(nv)
            llr_i = detector.detect(y_q, self._H_est, nv)  # (2K,) LLRs
            ch_llr_parts.append(llr_i)

        if n_turbo == 0:
            # Standard: single BP decode
            channel_llr = np.concatenate(ch_llr_parts)
            codeword_hat, bp_iterations = self._decoder.decode_llr(
                channel_llr,
                damping=0.2,
                clip_factor=10.0,
            )
            executed_work = {
                "channel_uses": int(self._n_uses),
                "detector_calls": int(self._n_uses),
                "bp_passes": 1,
                "bp_inner_iterations_total": int(bp_iterations),
                "bp_inner_iterations_per_pass": [int(bp_iterations)],
                "bp_iteration_cap_per_pass": int(self._decoder.max_iter),
                "inner_early_stop_passes": int(bp_iterations < self._decoder.max_iter),
                "outer_pass_cap": 1,
                "outer_early_stop": False,
            }
            executed_work = self._augment_receiver_work(executed_work, action=action)
        else:
            # Turbo: iterative detect ↔ decode
            from dqn_mimo.mimo.turbo_detector import run_turbo_detection

            crc_pass, _, codeword_hat, executed_work = run_turbo_detection(
                y_parts,
                nv_parts,
                self._H_est,
                self._decoder,
                self._ldpc_code,
                self.n_rx,
                self.n_tx,
                n_outer=n_turbo,
                covariance_mode=self.covariance_mode,
                return_work=True,
            )
            executed_work = self._augment_receiver_work(executed_work, action=action)
            # Skip syndrome check below — already done in run_turbo
            error_metrics = self._packet_error_metrics(codeword_hat, codeword)
            ber = error_metrics["coded_ber"]
            reward = compute_reward_t8(crc_pass, cost)
            self._reward_history.update(crc_pass)
            self._last_action = action
            self._step_count += 1
            terminated = self._step_count >= self.max_steps
            info = {
                "crc_pass": crc_pass,
                "ber": ber,
                **error_metrics,
                "action": action,
                "cost": cost,
                "snr_db": self.snr_db,
                "n_tx": self.n_tx,
                "channel_model": self.channel_model,
                "csi_error_var": self.csi_error_var,
                "covariance_mode": self.covariance_mode,
                "codeword_hat": codeword_hat,
                "executed_work": executed_work,
            }
            observation = self._get_obs()
            executed_work["observation_assemblies"] = 1
            return observation, reward, terminated, False, info

        # Standard path: syndrome check
        syndrome = self._ldpc_code.syndrome(codeword_hat)
        crc_pass = bool(np.all(syndrome == 0))
        error_metrics = self._packet_error_metrics(codeword_hat, codeword)
        ber = error_metrics["coded_ber"]
        reward = compute_reward_t8(crc_pass, cost)
        self._reward_history.update(crc_pass)
        self._last_action = action
        self._step_count += 1

        terminated = self._step_count >= self.max_steps
        info = {
            "crc_pass": crc_pass,
            "ber": ber,
            **error_metrics,
            "action": action,
            "cost": cost,
            "snr_db": self.snr_db,
            "n_tx": self.n_tx,
            "channel_model": self.channel_model,
            "csi_error_var": self.csi_error_var,
            "covariance_mode": self.covariance_mode,
            "codeword_hat": codeword_hat,
            "executed_work": executed_work,
        }
        observation = self._get_obs()
        executed_work["observation_assemblies"] = 1
        return observation, reward, terminated, False, info

    def _augment_receiver_work(self, executed_work, *, action: int) -> dict[str, object]:
        """Account for the exact dense solves and covariance eigendecompositions."""
        work = dict(executed_work)
        detector_calls = int(work["detector_calls"])
        solve_2n_rx = detector_calls if action in (0, 3, 4) else 0
        solve_2n_tx = detector_calls if action == 1 else 0
        work.update(
            {
                "linear_solve_calls": int(solve_2n_rx + solve_2n_tx),
                "linear_solve_2n_rx_calls": int(solve_2n_rx),
                "linear_solve_2n_tx_calls": int(solve_2n_tx),
                "receiver_model_builds": detector_calls,
                "receiver_covariance_eigendecomposition_2n_rx_calls": detector_calls,
            }
        )
        return work

    def _packet_error_metrics(self, codeword_hat, codeword) -> dict[str, int | float]:
        """Count simulation-only errors without exposing transmitted bit arrays."""
        decoded = np.asarray(codeword_hat, dtype=int).reshape(-1)
        transmitted = np.asarray(codeword, dtype=int).reshape(-1)
        if decoded.size != self.n_code or transmitted.size != self.n_code:
            raise ValueError(f"packet error metrics require two {self.n_code}-bit codewords")
        data_bits = int(getattr(self, "data_bits", self._ldpc_k))
        if not 0 < data_bits <= self._ldpc_k <= self.n_code:
            raise ValueError("invalid data/information/coded block lengths")

        errors = decoded != transmitted
        coded_bit_errors = int(np.count_nonzero(errors))
        information_bit_errors = int(np.count_nonzero(errors[: self._ldpc_k]))
        data_bit_errors = int(np.count_nonzero(errors[:data_bits]))
        return {
            "coded_bit_errors": coded_bit_errors,
            "coded_ber": coded_bit_errors / self.n_code,
            "information_bit_errors": information_bit_errors,
            "information_ber": information_bit_errors / self._ldpc_k,
            "data_bit_errors": data_bit_errors,
            "data_ber": data_bit_errors / data_bits,
        }

    def render(self):
        pass

    def _get_obs(self):
        pilot_residual = self._pilot_residual_log
        log_cond = self._condition_log
        loading = self.n_tx / self.n_rx
        snr_span = SNR_DB_TRAIN_MAX - SNR_DB_TRAIN_MIN
        snr_norm = float(np.clip((self.snr_db - SNR_DB_TRAIN_MIN) / snr_span, 0.0, 1.0))

        crc_hist = self._reward_history.get_history_vector()

        action_last_norm = self._last_action / max(N_ACTIONS - 1, 1)
        # → 0/4=0.0, 1/4=0.25, 2/4=0.5, 3/4=0.75, 4/4=1.0  (5 values)

        obs = np.array(
            [
                pilot_residual,
                log_cond,
                loading,
                snr_norm,
                *crc_hist,
                action_last_norm,
            ],
            dtype=np.float32,
        )
        return np.clip(obs, -5.0, 5.0)

    def _compute_pilot_residual_log(self) -> float:
        """Runtime CSI-quality proxy from known QPSK pilot consistency.

        Feature = log10(||Y_q,r - H_eff,r * X_pilot,r||^2 / ||Y_q,r||^2).
        It uses only the quantized pilot observation, known pilot symbols,
        and the receiver's channel estimate.
        """
        if self._H_true is None or self._H_est is None:
            return 0.0

        pilot_len = max(1, self.n_tx)
        pilot_bits = self._rng.integers(0, 2, size=(pilot_len, 2 * self.n_tx))
        x_pilot = np.column_stack([modulate_qpsk(bits) for bits in pilot_bits])

        y_pilot, nv = self._channel.transmit(x_pilot, self._H_true, self.snr_db, self._rng)
        y_q = quantize_1bit(y_pilot.real, nv) + 1j * quantize_1bit(y_pilot.imag, nv)
        H_eff, _, _ = _bussgang_receiver_model(
            self._H_est,
            nv,
            covariance_mode=self.covariance_mode,
        )
        x_pilot_real = np.vstack([x_pilot.real, x_pilot.imag])
        y_q_real = np.vstack([y_q.real, y_q.imag])
        y_hat_real = H_eff @ x_pilot_real

        residual_energy = float(np.linalg.norm(y_q_real - y_hat_real) ** 2)
        observed_energy = float(np.linalg.norm(y_q_real) ** 2)
        residual_ratio = residual_energy / max(observed_energy, PILOT_RESIDUAL_EPS)
        return float(np.log10(max(residual_ratio, PILOT_RESIDUAL_EPS)))

    def _cond_h_est(self):
        if self._H_est is None:
            return 1.0
        sv = np.linalg.svd(self._H_est, compute_uv=False)
        return float(sv[0] / max(sv[-1], 1e-12))

    def _compute_condition_log(self) -> float:
        """Compute the channel condition feature once per coherence block."""
        return float(np.log10(self._cond_h_est() + 1e-9))

    def _encode(self, info_bits):
        # parity = P @ info mod 2, where H = [P | I_m]
        parity = (self._ldpc_P @ info_bits) % 2
        return np.concatenate([info_bits, parity])

    @staticmethod
    def _build_ldpc(n_code, seed=42):
        rng = np.random.default_rng(seed)
        m = n_code // 2
        k = n_code - m

        P = np.zeros((m, k), dtype=int)
        row_wt = min(3, k)
        for i in range(m):
            cols = rng.choice(k, size=row_wt, replace=False)
            P[i, cols] = 1

        H = np.hstack([P, np.eye(m, dtype=int)])
        return H, P, k, m


class MIMODetectionEnvMulti(MIMODetectionEnv):
    """Env that randomizes csi_error_var per episode.

    Use case: train DQN robust across σ²_e ∈ [low, high].
    DQN must infer current channel-estimation quality from receiver-observable
    pilot residuals and decision feedback, not from configured σ²_e.
    """

    def __init__(
        self,
        sigma2_e_range: tuple[float, float] = (0.0, 2.0),
        snr_db_range: tuple[float, float] = (-5.0, 10.0),
        **kwargs,
    ):
        # csi_error_var=0.0 default; will be overridden in reset
        super().__init__(csi_error_var=0.0, **kwargs)
        self.sigma2_e_range = sigma2_e_range
        self.snr_db_range = snr_db_range

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        # Sample new (sigma2_e, snr) for this episode
        self.csi_error_var = float(self._rng.uniform(*self.sigma2_e_range))
        self.snr_db = float(self._rng.uniform(*self.snr_db_range))
        return super().reset(seed=None)


class MIMODetectionEnvMixed(MIMODetectionEnv):
    """Env randomizes csi_error_var + snr + channel_model per episode."""

    def __init__(
        self,
        sigma2_e_range=(0.0, 2.0),
        snr_db_range=(-5.0, 10.0),
        channel_models=("rayleigh", "umi_nlos", "umi_los"),
        **kwargs,
    ):
        super().__init__(csi_error_var=0.0, channel_model="rayleigh", **kwargs)
        self.sigma2_e_range = sigma2_e_range
        self.snr_db_range = snr_db_range
        self.channel_models = channel_models

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        # Randomize everything for this episode
        self.csi_error_var = float(self._rng.uniform(*self.sigma2_e_range))
        self.snr_db = float(self._rng.uniform(*self.snr_db_range))
        # Random channel model
        idx = self._rng.integers(0, len(self.channel_models))
        self.channel_model = self.channel_models[idx]
        self._channel = create_umi_channel(
            num_tx=self.n_tx, num_rx=self.n_rx, model=self.channel_model
        )
        return super().reset(seed=None)


class MIMODetectionEnvVariableLoadMixed(MIMODetectionEnvMixed):
    """Mixed-channel environment that samples a frozen feasible user load."""

    def __init__(
        self,
        n_tx_values: tuple[int, ...] = (4, 8, 12),
        n_code: int = 48,
        **kwargs,
    ):
        values = tuple(int(value) for value in n_tx_values)
        if not values or len(set(values)) != len(values):
            raise ValueError("n_tx_values must contain distinct positive loads")
        if any(value <= 0 or n_code % (2 * value) != 0 for value in values):
            raise ValueError("each load must divide n_code into complete QPSK uses")
        self.n_tx_values = values
        super().__init__(n_tx=values[0], n_code=n_code, **kwargs)

    def _set_load(self, n_tx: int) -> None:
        self.n_tx = int(n_tx)
        self.code_mult = self.n_code // self.n_tx
        self._n_uses = self.n_code // (2 * self.n_tx)
        self._detectors = make_detector_registry(
            n_rx=self.n_rx,
            n_tx=self.n_tx,
            covariance_mode=self.covariance_mode,
        )

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        index = int(self._rng.integers(0, len(self.n_tx_values)))
        self._set_load(self.n_tx_values[index])
        return super().reset(seed=None, options=options)
