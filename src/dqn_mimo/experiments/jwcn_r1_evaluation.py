"""Matched-stream evaluation primitives for the frozen JWCN R1 protocol."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from dqn_mimo.envs.verified_reward_env import VerifiedRewardEnv
from dqn_mimo.experiments.jwcn_r1_training import TrainingVariant
from dqn_mimo.experiments.provenance import load_frozen_protocol, sha256_file


_COVARIANCE_MODES = ("diagonal", "colored", "scalar")
_EPISODE_SEED_STRIDE = 10_000
_PACKET_COMPLEXITY_FIELDS = (
    "linear_solve_calls",
    "linear_solve_2n_rx_calls",
    "linear_solve_2n_tx_calls",
    "receiver_model_builds",
    "receiver_covariance_eigendecomposition_2n_rx_calls",
    "controller_inference_calls",
    "controller_dense_multiply_accumulates",
    "controller_bias_additions",
    "controller_relu_evaluations",
    "observation_assemblies",
)
_RESET_WORK_FIELDS = (
    "condition_number_svd_calls",
    "condition_number_svd_rows",
    "condition_number_svd_columns",
    "pilot_residual_evaluations",
    "pilot_length_symbols",
    "pilot_receiver_model_builds",
    "pilot_covariance_eigendecomposition_2n_rx_calls",
    "initial_observation_assemblies",
)
_RESET_COUNT_FIELDS = (
    "condition_number_svd_calls",
    "pilot_residual_evaluations",
    "pilot_receiver_model_builds",
    "pilot_covariance_eigendecomposition_2n_rx_calls",
    "initial_observation_assemblies",
)


def resolve_evidence_repo_root(
    source_repo_root: str | Path,
    requested_root: str | Path | None,
    *,
    table_grade: bool,
) -> Path:
    """Resolve an output-layout root without letting evidence dirty source."""
    source_root = Path(source_repo_root).resolve()
    if requested_root is None:
        if table_grade:
            raise ValueError("--evidence-repo-root is required for table-grade evaluation")
        return source_root
    candidate = Path(requested_root)
    if not candidate.is_absolute():
        raise ValueError("evidence-repo-root must be an absolute path")
    resolved = candidate.resolve()
    try:
        resolved.relative_to(source_root)
    except ValueError:
        return resolved
    raise ValueError("table-grade evidence staging must be outside the source repository")


@dataclass(frozen=True)
class EvaluationCell:
    """One fixed receiver/channel/load cell from the frozen evaluation grid."""

    variant_id: str
    channel_model: str
    sigma2_e: float
    snr_db: float
    n_rx: int
    n_tx: int
    covariance_mode: str
    crc_width: int
    reward_mode: str
    history_mode: str

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-ready description of the exact fixed cell."""
        return asdict(self)


@dataclass(frozen=True)
class TrainingModelInput:
    """A DQN checkpoint bound to its immutable training manifest."""

    run_id: str
    variant_id: str
    training_seed: int
    smoke: bool
    git_commit: str
    model_path: Path
    manifest_path: Path
    model_relative_path: str
    manifest_relative_path: str
    model_sha256: str
    manifest_sha256: str

    def as_dict(self) -> dict[str, Any]:
        """Return only portable paths and immutable identifiers."""
        return {
            "git_commit": self.git_commit,
            "manifest_path": self.manifest_relative_path,
            "manifest_sha256": self.manifest_sha256,
            "model_path": self.model_relative_path,
            "model_sha256": self.model_sha256,
            "run_id": self.run_id,
            "smoke": self.smoke,
            "training_seed": self.training_seed,
            "variant_id": self.variant_id,
        }


@dataclass(frozen=True)
class EvaluationPolicySpec:
    """Unambiguous fixed-action or learned-policy declaration."""

    kind: str
    policy_id: str
    variant_id: str
    fixed_action: int | None
    training_seed: int | None
    training_model: TrainingModelInput | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "fixed_action": self.fixed_action,
            "kind": self.kind,
            "policy_id": self.policy_id,
            "training_model": (
                self.training_model.as_dict() if self.training_model is not None else None
            ),
            "training_seed": self.training_seed,
            "variant_id": self.variant_id,
        }


def controller_inference_work(
    protocol: Mapping[str, Any],
    *,
    policy_kind: str,
) -> dict[str, int]:
    """Return per-packet dense-network work from the frozen DQN architecture."""
    zero = {
        "controller_inference_calls": 0,
        "controller_dense_multiply_accumulates": 0,
        "controller_bias_additions": 0,
        "controller_relu_evaluations": 0,
    }
    if policy_kind == "fixed":
        return zero
    if policy_kind != "dqn":
        raise ValueError("policy_kind must be 'fixed' or 'dqn'")
    dimensions = [
        int(protocol["observation"]["dimension"]),
        *[int(value) for value in protocol["training"]["dqn"]["hidden_layers"]],
        len(protocol["actions"]),
    ]
    if any(value <= 0 for value in dimensions):
        raise ValueError("controller layer dimensions must be positive")
    return {
        "controller_inference_calls": 1,
        "controller_dense_multiply_accumulates": sum(
            left * right for left, right in zip(dimensions[:-1], dimensions[1:], strict=True)
        ),
        "controller_bias_additions": sum(dimensions[1:]),
        "controller_relu_evaluations": sum(dimensions[1:-1]),
    }


def _resolve_within(root: Path, candidate: Path, *, label: str) -> tuple[Path, str]:
    resolved = candidate.resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{label} must remain within {root}") from error
    return resolved, relative.as_posix()


def validate_training_model(
    repo_root: str | Path,
    protocol: Mapping[str, Any],
    *,
    model_path: str | Path,
    variant_id: str,
    training_seed: int,
    allow_smoke: bool,
) -> TrainingModelInput:
    """Verify a checkpoint against its training manifest and detached hashes."""
    root = Path(repo_root).resolve()
    raw_root = (root / str(protocol["artifact_root"]) / "raw").resolve()
    candidate = Path(model_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    model, _ = _resolve_within(
        raw_root,
        candidate,
        label="model path in the frozen raw evidence root",
    )
    if not model.is_file():
        raise FileNotFoundError(model)
    suffix = ".model.zip"
    if not model.name.endswith(suffix):
        raise ValueError(f"training model must end with {suffix}")
    run_id = model.name[: -len(suffix)]

    manifest_root = (root / str(protocol["artifact_root"]) / "manifests").resolve()
    manifest = manifest_root / f"{run_id}.manifest.json"
    digest_path = manifest.with_suffix(manifest.suffix + ".sha256")
    if not manifest.is_file() or not digest_path.is_file():
        raise FileNotFoundError(f"training manifest or detached digest is missing for {run_id}")
    manifest_payload = manifest.read_bytes()
    manifest_sha256 = sha256_file(manifest)
    detached_tokens = digest_path.read_text(encoding="utf-8").split()
    if not detached_tokens or detached_tokens[0].lower() != manifest_sha256:
        raise ValueError("training manifest detached SHA-256 mismatch")
    manifest_data = json.loads(manifest_payload)

    loaded_protocol, protocol_digest = load_frozen_protocol(root)
    if loaded_protocol["protocol_id"] != protocol.get("protocol_id"):
        raise ValueError("supplied protocol does not match the frozen repository protocol")
    if manifest_data.get("protocol_id") != protocol["protocol_id"]:
        raise ValueError("training manifest protocol_id mismatch")
    if manifest_data.get("protocol_sha256") != protocol_digest:
        raise ValueError("training manifest protocol SHA-256 mismatch")
    if manifest_data.get("run_kind") != "dqn_training":
        raise ValueError("model manifest is not a dqn_training run")
    if manifest_data.get("run_id") != run_id:
        raise ValueError("training manifest run_id mismatch")

    manifest_variant = manifest_data.get("cell", {}).get("variant", {}).get("variant_id")
    if manifest_variant != variant_id:
        raise ValueError(
            f"training model variant mismatch: expected {variant_id}, observed {manifest_variant}"
        )
    manifest_seed = manifest_data.get("training_seed")
    if manifest_seed != int(training_seed):
        raise ValueError(
            f"training_seed mismatch: expected {int(training_seed)}, observed {manifest_seed}"
        )

    smoke = bool(manifest_data.get("smoke", False))
    if smoke and not allow_smoke:
        raise ValueError("smoke training model is not admissible for table-grade evaluation")
    if not smoke:
        expected_steps = int(protocol["training"]["timesteps_per_seed"])
        observed_steps = manifest_data.get("cell", {}).get("timesteps")
        if observed_steps != expected_steps:
            raise ValueError(f"table-grade training model must contain {expected_steps} steps")
        if bool(manifest_data.get("dirty_worktree")):
            raise ValueError("table-grade training model was produced from a dirty worktree")

    observed_model_sha256 = sha256_file(model)
    if manifest_data.get("sha256", {}).get("model") != observed_model_sha256:
        raise ValueError("training model SHA-256 does not match its manifest")
    expected_relative = model.relative_to(root).as_posix()
    if manifest_data.get("artifact_paths", {}).get("model") != expected_relative:
        raise ValueError("training manifest model path mismatch")
    _, manifest_relative = _resolve_within(root, manifest, label="manifest path")

    return TrainingModelInput(
        run_id=run_id,
        variant_id=str(variant_id),
        training_seed=int(training_seed),
        smoke=smoke,
        git_commit=str(manifest_data.get("git_commit")),
        model_path=model,
        manifest_path=manifest,
        model_relative_path=expected_relative,
        manifest_relative_path=manifest_relative,
        model_sha256=observed_model_sha256,
        manifest_sha256=manifest_sha256,
    )


def build_policy_spec(
    *,
    policy_kind: str,
    variant_id: str,
    fixed_action: int | None,
    training_model: TrainingModelInput | None,
) -> EvaluationPolicySpec:
    """Reject ambiguous policy inputs before any packet is simulated."""
    if policy_kind == "fixed":
        if fixed_action is None or not 0 <= int(fixed_action) < 5:
            raise ValueError("fixed_action must be one of 0, 1, 2, 3, or 4")
        if training_model is not None:
            raise ValueError("fixed policy cannot also declare a training model")
        action = int(fixed_action)
        return EvaluationPolicySpec(
            kind="fixed",
            policy_id=f"fixed_a{action}_{variant_id}",
            variant_id=str(variant_id),
            fixed_action=action,
            training_seed=None,
            training_model=None,
        )
    if policy_kind == "dqn":
        if fixed_action is not None:
            raise ValueError("DQN policy cannot also declare fixed_action")
        if training_model is None:
            raise ValueError("DQN policy requires a validated training model")
        if training_model.variant_id != variant_id:
            raise ValueError("DQN policy variant does not match its training model")
        return EvaluationPolicySpec(
            kind="dqn",
            policy_id=f"dqn_{variant_id}_seed{training_model.training_seed}",
            variant_id=str(variant_id),
            fixed_action=None,
            training_seed=training_model.training_seed,
            training_model=training_model,
        )
    raise ValueError("policy_kind must be 'fixed' or 'dqn'")


def _matches_declared(value: float, declared: tuple[float, ...]) -> bool:
    return any(np.isclose(value, item, rtol=0.0, atol=1e-12) for item in declared)


def build_evaluation_cell(
    protocol: Mapping[str, Any],
    variant: TrainingVariant,
    *,
    channel_model: str,
    sigma2_e: float,
    snr_db: float,
    n_tx: int,
    covariance_mode: str,
) -> EvaluationCell:
    """Validate and materialize one cell without expanding the frozen grids."""
    system = protocol["system"]
    evaluation = protocol["evaluation"]
    load = protocol["training"]["load_training"]

    channels = tuple(str(item) for item in system["channel_models"])
    if channel_model not in channels:
        raise ValueError(f"channel_model must be one of {channels}")

    sigma2_e = float(sigma2_e)
    declared_sigma = tuple(float(item) for item in evaluation["sensitivity_sigma2_e"])
    if not _matches_declared(sigma2_e, declared_sigma):
        raise ValueError(f"sigma2_e must be one of {declared_sigma}")

    snr_db = float(snr_db)
    declared_snr = tuple(
        dict.fromkeys(
            [
                float(evaluation["primary_snr_db"]),
                *(float(item) for item in evaluation["ber_snr_db"]),
            ]
        )
    )
    if not _matches_declared(snr_db, declared_snr):
        raise ValueError(f"snr_db must be one of {declared_snr}")

    n_tx = int(n_tx)
    declared_loads = tuple(int(item) for item in evaluation["load_n_tx"])
    if n_tx not in declared_loads:
        raise ValueError(f"n_tx must be one of {declared_loads}")
    n_code = int(load["codeword_bits_fixed"])
    if n_code % (2 * n_tx) != 0:
        raise ValueError("n_tx must divide the fixed codeword into complete QPSK uses")

    if covariance_mode not in _COVARIANCE_MODES:
        raise ValueError(f"covariance_mode must be one of {_COVARIANCE_MODES}")

    return EvaluationCell(
        variant_id=variant.variant_id,
        channel_model=channel_model,
        sigma2_e=sigma2_e,
        snr_db=snr_db,
        n_rx=int(system["n_rx"]),
        n_tx=n_tx,
        covariance_mode=covariance_mode,
        crc_width=int(variant.crc_width),
        reward_mode=variant.reward_mode,
        history_mode=variant.history_mode,
    )


def validate_evaluation_request(
    protocol: Mapping[str, Any],
    *,
    evaluation_seed: int,
    episodes: int,
    packets_per_episode: int,
    smoke: bool,
) -> None:
    """Reject undeclared streams and silent table-grade budget reductions."""
    evaluation = protocol["evaluation"]
    declared_seeds = tuple(int(item) for item in evaluation["stream_seeds"])
    if int(evaluation_seed) not in declared_seeds:
        raise ValueError(f"evaluation_seed must be one of {declared_seeds}")
    if int(episodes) <= 0:
        raise ValueError("episodes must be positive")
    if int(packets_per_episode) <= 0:
        raise ValueError("packets_per_episode must be positive")
    if not smoke:
        expected_episodes = int(evaluation["episodes_per_seed_cell"])
        expected_packets = int(evaluation["packets_per_episode"])
        if int(episodes) != expected_episodes:
            raise ValueError(
                f"episodes must equal the frozen table-grade value {expected_episodes}"
            )
        if int(packets_per_episode) != expected_packets:
            raise ValueError(
                f"packets_per_episode must equal the frozen table-grade value {expected_packets}"
            )


def episode_stream_seed(evaluation_seed: int, episode_index: int) -> int:
    """Map a declared stream and episode to a policy-independent RNG seed."""
    evaluation_seed = int(evaluation_seed)
    episode_index = int(episode_index)
    if evaluation_seed < 0:
        raise ValueError("evaluation_seed must be non-negative")
    if not 0 <= episode_index < _EPISODE_SEED_STRIDE:
        raise ValueError(f"episode_index must be in [0, {_EPISODE_SEED_STRIDE})")
    seed = evaluation_seed * _EPISODE_SEED_STRIDE + episode_index
    if seed > np.iinfo(np.uint32).max:
        raise ValueError("derived episode stream seed exceeds uint32")
    return seed


def make_evaluation_environment(
    protocol: Mapping[str, Any],
    cell: EvaluationCell,
    *,
    packets_per_episode: int,
) -> VerifiedRewardEnv:
    """Construct the fixed-cell counterpart of a frozen training variant."""
    return VerifiedRewardEnv(
        n_rx=cell.n_rx,
        n_tx=cell.n_tx,
        n_code=int(protocol["training"]["load_training"]["codeword_bits_fixed"]),
        snr_db=cell.snr_db,
        csi_error_var=cell.sigma2_e,
        channel_model=cell.channel_model,
        max_steps=int(packets_per_episode),
        csi_feature_mode="proxy",
        covariance_mode=cell.covariance_mode,
        reward_mode=cell.reward_mode,
        history_mode=cell.history_mode,
        crc_width=cell.crc_width,
    )


class EvaluationTrace:
    """Episode-clustered raw outcomes and exact executed-work counters."""

    def __init__(
        self,
        *,
        n_actions: int,
        n_code: int,
        n_information: int,
        n_data: int,
        packets_per_episode: int,
    ) -> None:
        if n_actions <= 0 or packets_per_episode <= 0:
            raise ValueError("n_actions and packets_per_episode must be positive")
        if not 0 < n_data <= n_information <= n_code:
            raise ValueError("require 0 < n_data <= n_information <= n_code")
        self.n_actions = int(n_actions)
        self.n_code = int(n_code)
        self.n_information = int(n_information)
        self.n_data = int(n_data)
        self.packets_per_episode = int(packets_per_episode)
        self.episodes: list[dict[str, Any]] = []
        self.total_packets = 0
        self.total_syndrome = 0
        self.total_verified = 0
        self.total_true_success = 0
        self.total_information_success = 0
        self.total_data_success = 0
        self.total_bit_errors = 0
        self.total_information_bit_errors = 0
        self.total_data_bit_errors = 0
        self.total_false_accepts = 0
        self.total_false_accepts_information = 0
        self.total_false_accepts_data = 0
        self.total_syndrome_aliases = 0
        self.total_positive_rewards = 0
        self.total_reward = 0.0
        self.total_action_cost = 0
        self.total_detector_calls = 0
        self.total_bp_passes = 0
        self.total_bp_inner_iterations = 0
        self.total_action_counts = np.zeros(self.n_actions, dtype=np.int64)
        self._total_additional_work = {field: 0 for field in _PACKET_COMPLEXITY_FIELDS}
        self._total_reset_work = {field: 0 for field in _RESET_COUNT_FIELDS}
        self._active: dict[str, Any] | None = None

    def start_episode(
        self,
        *,
        episode_index: int,
        stream_seed: int,
        reset_work: Mapping[str, Any] | None = None,
    ) -> None:
        """Open one sequential cluster before recording packet outcomes."""
        if self._active is not None:
            raise RuntimeError("an evaluation episode is already active")
        if int(episode_index) != len(self.episodes):
            raise ValueError("episode_index must be sequential from zero")
        normalized_reset_work = {
            field: int((reset_work or {}).get(field, 0)) for field in _RESET_WORK_FIELDS
        }
        if min(normalized_reset_work.values(), default=0) < 0:
            raise ValueError("reset-work counters and dimensions must be non-negative")
        for field in _RESET_COUNT_FIELDS:
            self._total_reset_work[field] += normalized_reset_work[field]
        self._active = {
            "episode_index": int(episode_index),
            "stream_seed": int(stream_seed),
            "reset_work": normalized_reset_work,
            "rewards": [],
            "actions": [],
            "syndrome_pass": [],
            "verified_pass": [],
            "true_success": [],
            "information_block_success": [],
            "data_payload_success": [],
            "bit_errors": [],
            "information_bit_errors": [],
            "data_bit_errors": [],
            "action_cost": [],
            "detector_calls": [],
            "bp_passes": [],
            "bp_inner_iterations": [],
            **{field: [] for field in _PACKET_COMPLEXITY_FIELDS},
        }

    def record_packet(self, *, action: int, reward: float, info: Mapping[str, Any]) -> None:
        """Record all endpoints needed for paired review-response analyses."""
        if self._active is None:
            raise RuntimeError("start_episode must be called before record_packet")
        action = int(action)
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action {action} is outside [0, {self.n_actions})")
        ber = float(info.get("ber", np.nan))
        if not np.isfinite(ber) or not 0.0 <= ber <= 1.0:
            raise ValueError(f"invalid coded BER {ber}")
        required_error_fields = (
            "coded_bit_errors",
            "information_bit_errors",
            "data_bit_errors",
        )
        missing = [field for field in required_error_fields if field not in info]
        if missing:
            raise ValueError(f"evaluation info is missing error counts: {missing}")
        bit_errors = int(info["coded_bit_errors"])
        information_bit_errors = int(info["information_bit_errors"])
        data_bit_errors = int(info["data_bit_errors"])
        if not 0 <= data_bit_errors <= information_bit_errors <= bit_errors <= self.n_code:
            raise ValueError("require data <= information <= coded bit-error counts")
        if information_bit_errors > self.n_information or data_bit_errors > self.n_data:
            raise ValueError("information/data bit-error count exceeds its block length")
        if not np.isclose(ber, bit_errors / self.n_code, rtol=0.0, atol=1e-12):
            raise ValueError("coded BER is inconsistent with coded_bit_errors")
        syndrome = bool(info.get("crc_pass", False))
        verified = bool(info.get("verified_pass", syndrome))
        true_success = bit_errors == 0
        information_success = information_bit_errors == 0
        data_success = data_bit_errors == 0
        false_accept = verified and not true_success
        false_accept_information = verified and not information_success
        false_accept_data = verified and not data_success
        syndrome_alias = syndrome and not true_success
        work = info.get("executed_work", {})
        detector_calls = int(work.get("detector_calls", 0))
        bp_passes = int(work.get("bp_passes", 0))
        bp_inner_iterations = int(work.get("bp_inner_iterations_total", 0))
        action_cost = int(info.get("cost", 0))
        if min(detector_calls, bp_passes, bp_inner_iterations, action_cost) < 0:
            raise ValueError("executed-work counters and action cost must be non-negative")
        additional_work = {field: int(work.get(field, 0)) for field in _PACKET_COMPLEXITY_FIELDS}
        if min(additional_work.values(), default=0) < 0:
            raise ValueError("additional executed-work counters must be non-negative")

        episode = self._active
        episode["rewards"].append(float(reward))
        episode["actions"].append(action)
        episode["syndrome_pass"].append(int(syndrome))
        episode["verified_pass"].append(int(verified))
        episode["true_success"].append(int(true_success))
        episode["information_block_success"].append(int(information_success))
        episode["data_payload_success"].append(int(data_success))
        episode["bit_errors"].append(bit_errors)
        episode["information_bit_errors"].append(information_bit_errors)
        episode["data_bit_errors"].append(data_bit_errors)
        episode["action_cost"].append(action_cost)
        episode["detector_calls"].append(detector_calls)
        episode["bp_passes"].append(bp_passes)
        episode["bp_inner_iterations"].append(bp_inner_iterations)
        for field, value in additional_work.items():
            episode[field].append(value)

        self.total_packets += 1
        self.total_syndrome += int(syndrome)
        self.total_verified += int(verified)
        self.total_true_success += int(true_success)
        self.total_information_success += int(information_success)
        self.total_data_success += int(data_success)
        self.total_bit_errors += bit_errors
        self.total_information_bit_errors += information_bit_errors
        self.total_data_bit_errors += data_bit_errors
        self.total_false_accepts += int(false_accept)
        self.total_false_accepts_information += int(false_accept_information)
        self.total_false_accepts_data += int(false_accept_data)
        self.total_syndrome_aliases += int(syndrome_alias)
        self.total_positive_rewards += int(float(reward) > 0.0)
        self.total_reward += float(reward)
        self.total_action_cost += action_cost
        self.total_detector_calls += detector_calls
        self.total_bp_passes += bp_passes
        self.total_bp_inner_iterations += bp_inner_iterations
        for field, value in additional_work.items():
            self._total_additional_work[field] += value
        self.total_action_counts[action] += 1

    def finish_episode(self) -> None:
        """Close one exact-size episode cluster and compute its audit totals."""
        if self._active is None:
            raise RuntimeError("no evaluation episode is active")
        packet_count = len(self._active["actions"])
        if packet_count != self.packets_per_episode:
            raise ValueError(
                f"episode has {packet_count} packets; expected {self.packets_per_episode}"
            )
        active = self._active
        packet_outcomes = {
            "actions": active["actions"],
            "syndrome_pass": active["syndrome_pass"],
            "verified_pass": active["verified_pass"],
            "true_success": active["true_success"],
            "information_block_success": active["information_block_success"],
            "data_payload_success": active["data_payload_success"],
            "bit_errors": active["bit_errors"],
            "information_bit_errors": active["information_bit_errors"],
            "data_bit_errors": active["data_bit_errors"],
            "rewards": active["rewards"],
            "action_cost": active["action_cost"],
            "detector_calls": active["detector_calls"],
            "bp_passes": active["bp_passes"],
            "bp_inner_iterations": active["bp_inner_iterations"],
            **{field: active[field] for field in _PACKET_COMPLEXITY_FIELDS},
        }
        action_counts = np.bincount(active["actions"], minlength=self.n_actions)
        true_successes = int(sum(active["true_success"]))
        information_successes = int(sum(active["information_block_success"]))
        data_successes = int(sum(active["data_payload_success"]))
        verified_successes = int(sum(active["verified_pass"]))
        syndrome_successes = int(sum(active["syndrome_pass"]))
        bit_errors = int(sum(active["bit_errors"]))
        information_bit_errors = int(sum(active["information_bit_errors"]))
        data_bit_errors = int(sum(active["data_bit_errors"]))
        self.episodes.append(
            {
                "episode_index": active["episode_index"],
                "stream_seed": active["stream_seed"],
                "reset_work": dict(active["reset_work"]),
                "packet_count": packet_count,
                "scr": syndrome_successes / packet_count,
                "vsr": verified_successes / packet_count,
                "tps": true_successes / packet_count,
                "information_block_success_rate": information_successes / packet_count,
                "data_payload_success_rate": data_successes / packet_count,
                "coded_ber": bit_errors / (packet_count * self.n_code),
                "information_ber": information_bit_errors / (packet_count * self.n_information),
                "data_ber": data_bit_errors / (packet_count * self.n_data),
                "false_accept_count": int(
                    sum(
                        verified and not truth
                        for verified, truth in zip(
                            active["verified_pass"], active["true_success"], strict=True
                        )
                    )
                ),
                "false_accept_information_count": int(
                    sum(
                        verified and not truth
                        for verified, truth in zip(
                            active["verified_pass"],
                            active["information_block_success"],
                            strict=True,
                        )
                    )
                ),
                "false_accept_data_count": int(
                    sum(
                        verified and not truth
                        for verified, truth in zip(
                            active["verified_pass"],
                            active["data_payload_success"],
                            strict=True,
                        )
                    )
                ),
                "syndrome_alias_count": int(
                    sum(
                        syndrome and not truth
                        for syndrome, truth in zip(
                            active["syndrome_pass"], active["true_success"], strict=True
                        )
                    )
                ),
                "positive_reward_count": int(sum(value > 0.0 for value in active["rewards"])),
                "reward_sum": float(sum(active["rewards"])),
                "action_counts": action_counts.astype(int).tolist(),
                "action_cost": int(sum(active["action_cost"])),
                "detector_calls": int(sum(active["detector_calls"])),
                "bp_passes": int(sum(active["bp_passes"])),
                "bp_inner_iterations": int(sum(active["bp_inner_iterations"])),
                **{field: int(sum(active[field])) for field in _PACKET_COMPLEXITY_FIELDS},
                "packet_outcomes": packet_outcomes,
            }
        )
        self._active = None

    def summary(self) -> dict[str, Any]:
        """Aggregate endpoints without discarding the episode-clustered raw data."""
        packets = self.total_packets
        denominator = max(packets, 1)
        action_denominator = max(int(np.sum(self.total_action_counts)), 1)
        episode_denominator = max(len(self.episodes), 1)
        additional_work_summary = {
            f"mean_{field}_per_packet": self._total_additional_work[field] / denominator
            for field in _PACKET_COMPLEXITY_FIELDS
        }
        reset_work_summary: dict[str, int | float] = {}
        for field in _RESET_COUNT_FIELDS:
            total = self._total_reset_work[field]
            reset_work_summary[f"total_{field}"] = total
            reset_work_summary[f"mean_{field}_per_episode"] = total / episode_denominator
            reset_work_summary[f"amortized_{field}_per_packet"] = total / denominator
        return {
            "completed_episodes": len(self.episodes),
            "packets": packets,
            "scr": self.total_syndrome / denominator,
            "vsr": self.total_verified / denominator,
            "tps": self.total_true_success / denominator,
            "information_block_success_rate": self.total_information_success / denominator,
            "data_payload_success_rate": self.total_data_success / denominator,
            "coded_ber": self.total_bit_errors / (denominator * self.n_code),
            "information_ber": self.total_information_bit_errors
            / (denominator * self.n_information),
            "data_ber": self.total_data_bit_errors / (denominator * self.n_data),
            "false_accept_count": self.total_false_accepts,
            "false_accept_information_count": self.total_false_accepts_information,
            "false_accept_data_count": self.total_false_accepts_data,
            "syndrome_alias_count": self.total_syndrome_aliases,
            "positive_reward_rate": self.total_positive_rewards / denominator,
            "mean_reward_per_packet": self.total_reward / denominator,
            "action_distribution": (self.total_action_counts / action_denominator)
            .astype(float)
            .tolist(),
            "mean_action_cost_per_packet": self.total_action_cost / denominator,
            "mean_detector_calls_per_packet": self.total_detector_calls / denominator,
            "mean_bp_passes_per_packet": self.total_bp_passes / denominator,
            "mean_bp_inner_iterations_per_packet": (self.total_bp_inner_iterations / denominator),
            **additional_work_summary,
            **reset_work_summary,
        }

    def as_dict(self) -> dict[str, Any]:
        """Return complete episode-level raw evidence after all clusters close."""
        if self._active is not None:
            raise RuntimeError("cannot serialize an unfinished evaluation episode")
        return {
            "n_actions": self.n_actions,
            "n_code": self.n_code,
            "n_information": self.n_information,
            "n_data": self.n_data,
            "packets_per_episode": self.packets_per_episode,
            "episodes": list(self.episodes),
        }


def _coerce_action(value: Any) -> int:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError("action selector must return exactly one action")
    return int(array.reshape(-1)[0])


def run_policy_evaluation(
    env,
    *,
    action_selector: Callable[[np.ndarray], Any],
    evaluation_seed: int,
    episodes: int,
    packets_per_episode: int,
    controller_work_per_packet: Mapping[str, int] | None = None,
) -> EvaluationTrace:
    """Evaluate one policy on deterministic, policy-independent episode streams."""
    episodes = int(episodes)
    packets_per_episode = int(packets_per_episode)
    if episodes <= 0 or packets_per_episode <= 0:
        raise ValueError("episodes and packets_per_episode must be positive")
    if int(env.max_steps) != packets_per_episode:
        raise ValueError("environment max_steps must equal packets_per_episode")
    controller_work = {
        field: int((controller_work_per_packet or {}).get(field, 0))
        for field in _PACKET_COMPLEXITY_FIELDS
        if field.startswith("controller_")
    }
    if min(controller_work.values(), default=0) < 0:
        raise ValueError("controller-work counters must be non-negative")
    trace = EvaluationTrace(
        n_actions=int(env.action_space.n),
        n_code=int(env.n_code),
        n_information=int(env._ldpc_k),
        n_data=int(env.data_bits),
        packets_per_episode=packets_per_episode,
    )
    for episode_index in range(episodes):
        stream_seed = episode_stream_seed(evaluation_seed, episode_index)
        observation, reset_info = env.reset(seed=stream_seed)
        trace.start_episode(
            episode_index=episode_index,
            stream_seed=stream_seed,
            reset_work=reset_info.get("executed_reset_work", {}),
        )
        for packet_index in range(packets_per_episode):
            action = _coerce_action(action_selector(observation))
            observation, reward, terminated, truncated, info = env.step(action)
            packet_info = dict(info)
            executed_work = dict(packet_info.get("executed_work", {}))
            for field, value in controller_work.items():
                if field in executed_work and int(executed_work[field]) != 0:
                    raise ValueError(f"environment unexpectedly populated {field}")
                executed_work[field] = value
            packet_info["executed_work"] = executed_work
            trace.record_packet(action=action, reward=float(reward), info=packet_info)
            ended = bool(terminated or truncated)
            expected_end = packet_index == packets_per_episode - 1
            if ended != expected_end:
                raise RuntimeError(
                    "environment termination did not match the frozen packet budget: "
                    f"episode={episode_index}, packet={packet_index}, ended={ended}"
                )
        trace.finish_episode()
    return trace
