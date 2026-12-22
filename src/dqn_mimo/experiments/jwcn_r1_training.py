"""Frozen JWCN R1 training matrix and environment construction."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from dqn_mimo.envs.verified_reward_env import (
    VerifiedRewardEnvMixed,
    VerifiedRewardEnvVariableLoadMixed,
)

try:
    import torch
except ImportError:  # pragma: no cover - DQN runtime dependency
    torch = None


@dataclass(frozen=True)
class TrainingVariant:
    """One non-duplicated model family in the frozen revision matrix."""

    variant_id: str
    label: str
    crc_width: int
    reward_mode: str
    history_mode: str
    mixed_load: bool = False
    n_tx_values: tuple[int, ...] = (8,)
    serves_protocol_arms: tuple[str, ...] = ()


class TrainingTrace:
    """Compact per-episode trace with endpoint and executed-work totals."""

    def __init__(self, n_actions: int) -> None:
        if n_actions <= 0:
            raise ValueError("n_actions must be positive")
        self.n_actions = int(n_actions)
        self.total_steps = 0
        self.total_action_counts = np.zeros(self.n_actions, dtype=np.int64)
        self.load_counts: dict[str, int] = {}
        self.total_scr = 0
        self.total_vsr = 0
        self.total_tps = 0
        self.total_detector_calls = 0
        self.total_bp_passes = 0
        self.total_bp_inner_iterations = 0
        self.episodes: list[dict[str, Any]] = []
        self._reset_episode()

    def _reset_episode(self) -> None:
        self._episode_reward = 0.0
        self._episode_length = 0
        self._episode_scr = 0
        self._episode_vsr = 0
        self._episode_tps = 0
        self._episode_action_counts = np.zeros(self.n_actions, dtype=np.int64)
        self._episode_load_counts: dict[str, int] = {}
        self._episode_detector_calls = 0
        self._episode_bp_passes = 0
        self._episode_bp_inner_iterations = 0

    def record_step(
        self,
        *,
        action: int,
        reward: float,
        done: bool,
        info: Mapping[str, Any],
        n_tx: int,
    ) -> None:
        """Record one packet and finalize an episode when requested."""
        action = int(action)
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action {action} is outside [0, {self.n_actions})")
        load_key = str(int(n_tx))
        syndrome = bool(info.get("crc_pass", False))
        verified = bool(info.get("verified_pass", syndrome))
        true_success = float(info.get("ber", 1.0)) == 0.0
        work = info.get("executed_work", {})
        detector_calls = int(work.get("detector_calls", 0))
        bp_passes = int(work.get("bp_passes", 0))
        bp_iterations = int(work.get("bp_inner_iterations_total", 0))

        self.total_steps += 1
        self.total_action_counts[action] += 1
        self.load_counts[load_key] = self.load_counts.get(load_key, 0) + 1
        self.total_scr += int(syndrome)
        self.total_vsr += int(verified)
        self.total_tps += int(true_success)
        self.total_detector_calls += detector_calls
        self.total_bp_passes += bp_passes
        self.total_bp_inner_iterations += bp_iterations

        self._episode_reward += float(reward)
        self._episode_length += 1
        self._episode_scr += int(syndrome)
        self._episode_vsr += int(verified)
        self._episode_tps += int(true_success)
        self._episode_action_counts[action] += 1
        self._episode_load_counts[load_key] = self._episode_load_counts.get(load_key, 0) + 1
        self._episode_detector_calls += detector_calls
        self._episode_bp_passes += bp_passes
        self._episode_bp_inner_iterations += bp_iterations

        if done:
            length = self._episode_length
            self.episodes.append(
                {
                    "episode_index": len(self.episodes),
                    "ending_timestep": self.total_steps,
                    "reward": float(self._episode_reward),
                    "length": length,
                    "scr": self._episode_scr / length,
                    "vsr": self._episode_vsr / length,
                    "tps": self._episode_tps / length,
                    "action_counts": self._episode_action_counts.astype(int).tolist(),
                    "load_counts": dict(sorted(self._episode_load_counts.items())),
                    "detector_calls": int(self._episode_detector_calls),
                    "bp_passes": int(self._episode_bp_passes),
                    "bp_inner_iterations": int(self._episode_bp_inner_iterations),
                }
            )
            self._reset_episode()

    def summary(self) -> dict[str, Any]:
        """Return aggregate training diagnostics over every recorded packet."""
        denominator = max(self.total_steps, 1)
        action_denominator = max(int(np.sum(self.total_action_counts)), 1)
        rewards = [float(episode["reward"]) for episode in self.episodes]
        tail = rewards[-100:]
        return {
            "steps": int(self.total_steps),
            "completed_episodes": len(self.episodes),
            "mean_episode_reward": float(np.mean(rewards)) if rewards else 0.0,
            "mean_last_100_episode_reward": float(np.mean(tail)) if tail else 0.0,
            "scr": self.total_scr / denominator,
            "vsr": self.total_vsr / denominator,
            "tps": self.total_tps / denominator,
            "action_distribution": (self.total_action_counts / action_denominator)
            .astype(float)
            .tolist(),
            "load_counts": dict(sorted(self.load_counts.items())),
            "mean_detector_calls_per_packet": self.total_detector_calls / denominator,
            "mean_bp_passes_per_packet": self.total_bp_passes / denominator,
            "mean_bp_inner_iterations_per_packet": (self.total_bp_inner_iterations / denominator),
        }

    def as_dict(self) -> dict[str, Any]:
        """Return raw episode records plus enough state to audit partial runs."""
        payload: dict[str, Any] = {
            "total_steps": int(self.total_steps),
            "total_action_counts": self.total_action_counts.astype(int).tolist(),
            "load_counts": dict(sorted(self.load_counts.items())),
            "episodes": list(self.episodes),
        }
        if self._episode_length:
            payload["partial_episode"] = {
                "reward": float(self._episode_reward),
                "length": int(self._episode_length),
                "action_counts": self._episode_action_counts.astype(int).tolist(),
                "load_counts": dict(sorted(self._episode_load_counts.items())),
            }
        return payload


class TrainingTraceCallback(BaseCallback):
    """Stable-Baselines callback that feeds one vectorized env into a trace."""

    def __init__(self, trace: TrainingTrace, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.trace = trace

    def _on_step(self) -> bool:
        action = int(np.asarray(self.locals["actions"]).reshape(-1)[0])
        reward = float(np.asarray(self.locals["rewards"]).reshape(-1)[0])
        done = bool(np.asarray(self.locals["dones"]).reshape(-1)[0])
        info = self.locals["infos"][0]
        self.trace.record_step(
            action=action,
            reward=reward,
            done=done,
            info=info,
            n_tx=int(info["n_tx"]),
        )
        return True


def training_variants(protocol: Mapping[str, Any]) -> dict[str, TrainingVariant]:
    """Return the six frozen families, reusing V8 for CRC-16/single-load."""
    declared_crc = tuple(int(value) for value in protocol["training"]["crc_variants_retrained"])
    if declared_crc != (6, 8, 16):
        raise ValueError(f"unexpected frozen CRC training variants: {declared_crc}")
    load = protocol["training"]["load_training"]
    mixed_loads = tuple(int(value) for value in load["mixed_load_n_tx_uniform"])
    if mixed_loads != (4, 8, 12):
        raise ValueError(f"unexpected frozen mixed-load values: {mixed_loads}")

    variants = (
        TrainingVariant(
            variant_id="v8",
            label="DQN-V8 verified reward and verified history",
            crc_width=16,
            reward_mode="verified",
            history_mode="verified",
            serves_protocol_arms=("core_v8", "crc16", "single_load"),
        ),
        TrainingVariant(
            variant_id="v8r",
            label="DQN-V8r verified reward and syndrome history",
            crc_width=16,
            reward_mode="verified",
            history_mode="syndrome",
            serves_protocol_arms=("core_v8r",),
        ),
        TrainingVariant(
            variant_id="s8c",
            label="DQN-S8c syndrome reward and CRC-16 payload",
            crc_width=16,
            reward_mode="syndrome",
            history_mode="syndrome",
            serves_protocol_arms=("core_s8c",),
        ),
        TrainingVariant(
            variant_id="crc6",
            label="DQN verified reward and history with CRC-6",
            crc_width=6,
            reward_mode="verified",
            history_mode="verified",
            serves_protocol_arms=("crc6",),
        ),
        TrainingVariant(
            variant_id="crc8",
            label="DQN verified reward and history with CRC-8",
            crc_width=8,
            reward_mode="verified",
            history_mode="verified",
            serves_protocol_arms=("crc8",),
        ),
        TrainingVariant(
            variant_id="load_mixed",
            label="DQN verified reward and history with mixed user load",
            crc_width=16,
            reward_mode="verified",
            history_mode="verified",
            mixed_load=True,
            n_tx_values=mixed_loads,
            serves_protocol_arms=("mixed_load",),
        ),
    )
    return {variant.variant_id: variant for variant in variants}


def make_training_environment(
    protocol: Mapping[str, Any],
    variant: TrainingVariant,
):
    """Construct one frozen training environment from a variant declaration."""
    system = protocol["system"]
    training = protocol["training"]
    load = training["load_training"]
    common = {
        "n_rx": int(system["n_rx"]),
        "n_code": int(load["codeword_bits_fixed"]),
        "sigma2_e_range": (
            float(system["training_sigma2_e"]["low"]),
            float(system["training_sigma2_e"]["high"]),
        ),
        "snr_db_range": (
            float(system["training_snr_db"]["low"]),
            float(system["training_snr_db"]["high"]),
        ),
        "channel_models": tuple(system["channel_models"]),
        "max_steps": int(training["episode_steps"]),
        "csi_feature_mode": "proxy",
        "covariance_mode": "diagonal",
        "reward_mode": variant.reward_mode,
        "history_mode": variant.history_mode,
        "crc_width": int(variant.crc_width),
    }
    if variant.mixed_load:
        return VerifiedRewardEnvVariableLoadMixed(
            n_tx_values=variant.n_tx_values,
            **common,
        )
    return VerifiedRewardEnvMixed(
        n_tx=int(system["primary_n_tx"]),
        **common,
    )


def dqn_kwargs(protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Translate every frozen DQN hyperparameter without hidden defaults."""
    config = protocol["training"]["dqn"]
    return {
        "learning_rate": float(config["learning_rate"]),
        "buffer_size": int(config["replay_buffer"]),
        "batch_size": int(config["batch_size"]),
        "learning_starts": int(config["learning_starts"]),
        "train_freq": int(config["train_frequency"]),
        "gradient_steps": int(config["gradient_steps"]),
        "target_update_interval": int(config["target_update_interval"]),
        "gamma": float(config["gamma"]),
        "exploration_initial_eps": float(config["exploration_initial"]),
        "exploration_final_eps": float(config["exploration_final"]),
        "exploration_fraction": float(config["exploration_fraction"]),
        "policy_kwargs": {
            "net_arch": [int(value) for value in config["hidden_layers"]],
        },
    }


def validate_training_request(
    protocol: Mapping[str, Any],
    *,
    seed: int,
    timesteps: int,
    smoke: bool,
) -> None:
    """Reject undeclared seeds and silent table-grade budget reductions."""
    declared_seeds = tuple(int(value) for value in protocol["training"]["seeds"])
    if int(seed) not in declared_seeds:
        raise ValueError(f"seed must be one of {declared_seeds}")
    if timesteps <= 0:
        raise ValueError("timesteps must be positive")
    expected = int(protocol["training"]["timesteps_per_seed"])
    if not smoke and int(timesteps) != expected:
        raise ValueError(f"timesteps must equal the frozen table-grade value {expected}")


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and Torch before creating an environment or agent."""
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)


def create_protocol_dqn(
    env,
    protocol: Mapping[str, Any],
    *,
    seed: int,
    verbose: int = 0,
) -> DQN:
    """Create a Stable-Baselines3 DQN with every frozen hyperparameter explicit."""
    return DQN(
        policy="MlpPolicy",
        env=env,
        seed=int(seed),
        verbose=int(verbose),
        **dqn_kwargs(protocol),
    )
