"""Frozen reviewer-facing analysis contract for JWCN R1 evidence."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dqn_mimo.experiments.jwcn_r1_evaluation_plan import EvaluationRunSpec
from dqn_mimo.experiments.jwcn_r1_training import training_variants
from dqn_mimo.experiments.provenance import sha256_bytes


ANALYSIS_PLAN_RELATIVE_PATH = Path("configs/jwcn_r1/analysis_plan.json")
ANALYSIS_PLAN_DIGEST_RELATIVE_PATH = Path("configs/jwcn_r1/analysis_plan.sha256")

_REQUIRED_EVIDENCE_GATE = {
    "complete_evaluation_matrix_required": True,
    "raw_episode_evidence_required": True,
    "aggregate_cross_check_required": True,
    "legacy_artifacts_admissible": False,
    "manual_numeric_transcription_allowed": False,
}
_REQUIRED_ESTIMATION_STRINGS = {
    "learned_policy_point_estimate": (
        "equal_mean_over_three_training_seed_estimates_each_pooling_all_declared_evaluation_streams"
    ),
    "learned_policy_interval": "student_t_over_three_training_seed_estimates",
    "fixed_policy_point_estimate": "equal_mean_over_three_evaluation_seed_estimates",
    "fixed_policy_interval": "student_t_over_three_evaluation_seed_estimates",
    "paired_difference_orientation": "left_minus_right",
    "paired_learned_episode_value": (
        "mean_over_matched_training_seed_episode_values_before_pairing"
    ),
    "paired_interval": "episode_cluster_bootstrap_within_cell_and_evaluation_seed",
    "primary_test": ("two_sided_one_sample_student_t_over_three_training_seed_paired_estimates"),
    "primary_multiplicity": "holm",
    "learned_false_accept_interval": (
        "two_sided_clopper_pearson_per_training_seed_with_maximum_upper_bound_reported"
    ),
    "fixed_false_accept_interval": ("two_sided_clopper_pearson_over_declared_evaluation_streams"),
}
_CELL_FIELDS = (
    "channel_model",
    "sigma2_e",
    "snr_db",
    "n_tx",
    "covariance_mode",
)
_PACKET_BASE_FIELDS = (
    "actions",
    "syndrome_pass",
    "verified_pass",
    "true_success",
    "information_block_success",
    "data_payload_success",
    "bit_errors",
    "information_bit_errors",
    "data_bit_errors",
    "rewards",
    "action_cost",
    "detector_calls",
    "bp_passes",
    "bp_inner_iterations",
)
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


@dataclass(frozen=True)
class AnalysisEpisode:
    """One independently resampled episode with rederived endpoint values."""

    episode_index: int
    stream_seed: int
    packet_count: int
    metrics: dict[str, float]
    event_counts: dict[str, int]
    action_counts: tuple[int, ...]
    packet_work_totals: dict[str, int]
    reset_work: dict[str, int]


@dataclass(frozen=True)
class EvaluationAnalysisRecord:
    """Semantically validated episode evidence for one frozen evaluation run."""

    run_id: str
    spec: EvaluationRunSpec
    n_actions: int
    n_code: int
    n_information: int
    n_data: int
    episodes: tuple[AnalysisEpisode, ...]
    aggregate_summary: dict[str, Any]


def load_analysis_plan(
    repo_root: str | Path,
    *,
    protocol: Mapping[str, Any],
    protocol_digest: str,
    evaluation_plan: Mapping[str, Any],
    evaluation_plan_digest: str,
    runs: Sequence[EvaluationRunSpec],
) -> tuple[dict[str, Any], str]:
    """Load the detached-hash-bound plan and validate every frozen selector."""
    root = Path(repo_root).resolve()
    plan_path = root / ANALYSIS_PLAN_RELATIVE_PATH
    digest_path = root / ANALYSIS_PLAN_DIGEST_RELATIVE_PATH
    payload = plan_path.read_bytes()
    tokens = digest_path.read_text(encoding="ascii").split()
    digest = sha256_bytes(payload)
    if len(tokens) < 2 or tokens[0].lower() != digest or tokens[1] != plan_path.name:
        raise ValueError(
            "analysis-plan digest mismatch: "
            f"expected {tokens[0].lower() if tokens else None}, observed {digest}"
        )
    try:
        analysis = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"invalid analysis-plan JSON: {plan_path}") from error
    if not isinstance(analysis, dict):
        raise ValueError("analysis plan must be a JSON object")
    _validate_analysis_plan(
        analysis,
        protocol=protocol,
        protocol_digest=protocol_digest,
        evaluation_plan=evaluation_plan,
        evaluation_plan_digest=evaluation_plan_digest,
        runs=runs,
    )
    return analysis, digest


def _validate_analysis_plan(
    analysis: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    protocol_digest: str,
    evaluation_plan: Mapping[str, Any],
    evaluation_plan_digest: str,
    runs: Sequence[EvaluationRunSpec],
) -> None:
    expected_top_level = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": str(protocol_digest),
        "evaluation_plan_id": evaluation_plan["plan_id"],
        "evaluation_plan_sha256": str(evaluation_plan_digest),
    }
    for field, expected in expected_top_level.items():
        _require_equal(analysis.get(field), expected, f"analysis.{field}")
    analysis_id = analysis.get("analysis_id")
    if not isinstance(analysis_id, str) or not analysis_id:
        raise ValueError("analysis.analysis_id must be non-empty")

    gate = _require_mapping(analysis.get("evidence_gate"), "analysis.evidence_gate")
    _require_equal(dict(gate), _REQUIRED_EVIDENCE_GATE, "analysis.evidence_gate")
    estimation = _require_mapping(analysis.get("estimation"), "analysis.estimation")
    _validate_estimation(estimation, evaluation_plan)

    endpoints = _require_mapping(analysis.get("episode_endpoints"), "analysis.episode_endpoints")
    if not endpoints or any(
        not isinstance(value, str) or not value for value in endpoints.values()
    ):
        raise ValueError("analysis.episode_endpoints must contain non-empty definitions")
    endpoint_names = set(str(name) for name in endpoints)

    primary = _require_mapping(
        analysis.get("primary_hypothesis_family"),
        "analysis.primary_hypothesis_family",
    )
    _validate_primary_family(
        primary,
        endpoint_names=endpoint_names,
        evaluation_plan=evaluation_plan,
        runs=runs,
    )
    _validate_reviewer_outputs(
        analysis.get("reviewer_outputs"),
        endpoint_names=endpoint_names,
        evaluation_plan=evaluation_plan,
    )
    boundaries = analysis.get("interpretation_boundaries")
    if (
        not isinstance(boundaries, list)
        or not boundaries
        or any(not isinstance(item, str) or not item for item in boundaries)
    ):
        raise ValueError("analysis.interpretation_boundaries must be a non-empty string list")


def _validate_estimation(
    estimation: Mapping[str, Any],
    evaluation_plan: Mapping[str, Any],
) -> None:
    statistics = _require_mapping(evaluation_plan.get("statistics"), "evaluation_plan.statistics")
    _require_equal(float(estimation.get("confidence", -1.0)), 0.95, "estimation.confidence")
    _require_equal(
        int(estimation.get("bootstrap_replicates", -1)),
        int(statistics["bootstrap_replicates"]),
        "estimation.bootstrap_replicates",
    )
    _require_equal(
        int(estimation.get("bootstrap_seed", -1)),
        int(statistics["bootstrap_seed"]),
        "estimation.bootstrap_seed",
    )
    _require_equal(estimation.get("primary_alpha"), 0.05, "estimation.primary_alpha")
    _require_equal(
        estimation.get("episode_is_resampling_cluster"),
        True,
        "estimation.episode_is_resampling_cluster",
    )
    _require_equal(
        estimation.get("packet_iid_intervals_allowed"),
        False,
        "estimation.packet_iid_intervals_allowed",
    )
    for field, expected in _REQUIRED_ESTIMATION_STRINGS.items():
        _require_equal(estimation.get(field), expected, f"estimation.{field}")


def _validate_primary_family(
    primary: Mapping[str, Any],
    *,
    endpoint_names: set[str],
    evaluation_plan: Mapping[str, Any],
    runs: Sequence[EvaluationRunSpec],
) -> None:
    family_id = primary.get("family_id")
    if not isinstance(family_id, str) or not family_id:
        raise ValueError("primary family_id must be non-empty")
    if primary.get("endpoint") not in endpoint_names:
        raise ValueError("primary endpoint is not declared in episode_endpoints")
    _require_equal(primary.get("alternative"), "two_sided", "primary.alternative")
    left = _require_mapping(primary.get("left_policy"), "primary.left_policy")
    right = _require_mapping(primary.get("right_policy"), "primary.right_policy")
    cells = primary.get("cells")
    if not isinstance(cells, list) or not cells:
        raise ValueError("primary.cells must be a non-empty list")

    hypothesis_ids: set[str] = set()
    cell_keys: set[tuple[Any, ...]] = set()
    for cell in cells:
        cell = _require_mapping(cell, "primary cell")
        hypothesis_id = cell.get("hypothesis_id")
        if not isinstance(hypothesis_id, str) or not hypothesis_id:
            raise ValueError("primary hypothesis_id must be non-empty")
        if hypothesis_id in hypothesis_ids:
            raise ValueError(f"duplicate primary hypothesis_id: {hypothesis_id}")
        hypothesis_ids.add(hypothesis_id)
        missing = set(_CELL_FIELDS) - set(cell)
        if missing:
            raise ValueError(f"primary cell is missing fields: {sorted(missing)}")
        key = _cell_key(cell)
        if key in cell_keys:
            raise ValueError(f"duplicate primary cell: {key}")
        cell_keys.add(key)
        _validate_complete_policy_runs(
            label="left_policy",
            selector=left,
            cell=cell,
            evaluation_plan=evaluation_plan,
            runs=runs,
        )
        _validate_complete_policy_runs(
            label="right_policy",
            selector=right,
            cell=cell,
            evaluation_plan=evaluation_plan,
            runs=runs,
        )


def _validate_complete_policy_runs(
    *,
    label: str,
    selector: Mapping[str, Any],
    cell: Mapping[str, Any],
    evaluation_plan: Mapping[str, Any],
    runs: Sequence[EvaluationRunSpec],
) -> None:
    kind = selector.get("kind")
    if kind not in {"dqn", "fixed"}:
        raise ValueError(f"{label}.kind must be dqn or fixed")
    variant = selector.get("variant")
    if not isinstance(variant, str) or not variant:
        raise ValueError(f"{label}.variant must be non-empty")
    action = selector.get("action")
    if kind == "dqn" and action is not None:
        raise ValueError(f"{label} DQN selector cannot contain an action")
    if kind == "fixed" and not isinstance(action, int):
        raise ValueError(f"{label} fixed selector requires an integer action")

    matches = [
        run
        for run in runs
        if run.policy_kind == kind
        and run.variant_id == variant
        and run.fixed_action == (action if kind == "fixed" else None)
        and _run_matches_cell(run, cell)
    ]
    execution = _require_mapping(evaluation_plan.get("execution"), "evaluation_plan.execution")
    evaluation_seeds = {int(seed) for seed in execution["evaluation_seeds"]}
    if kind == "dqn":
        training_seeds = {int(seed) for seed in execution["training_seeds"]}
        expected_pairs = {
            (training_seed, evaluation_seed)
            for training_seed in training_seeds
            for evaluation_seed in evaluation_seeds
        }
        observed_pairs = {(int(run.training_seed), run.evaluation_seed) for run in matches}
    else:
        expected_pairs = {(None, evaluation_seed) for evaluation_seed in evaluation_seeds}
        observed_pairs = {(None, run.evaluation_seed) for run in matches}
    if observed_pairs != expected_pairs:
        raise ValueError(
            f"{label} has no complete frozen run set for {_cell_key(cell)}: "
            f"expected {len(expected_pairs)}, observed {len(observed_pairs)}"
        )


def _validate_reviewer_outputs(
    value: Any,
    *,
    endpoint_names: set[str],
    evaluation_plan: Mapping[str, Any],
) -> None:
    if not isinstance(value, list) or not value:
        raise ValueError("analysis.reviewer_outputs must be a non-empty list")
    group_ids = {str(group["group_id"]) for group in evaluation_plan["groups"]}
    output_ids: set[str] = set()
    for output in value:
        output = _require_mapping(output, "reviewer output")
        output_id = output.get("output_id")
        if not isinstance(output_id, str) or not output_id:
            raise ValueError("reviewer output_id must be non-empty")
        if output_id in output_ids:
            raise ValueError(f"duplicate reviewer output_id: {output_id}")
        output_ids.add(output_id)
        requested_groups = output.get("evaluation_groups")
        if not isinstance(requested_groups, list) or not requested_groups:
            raise ValueError(f"{output_id} evaluation_groups must be non-empty")
        unknown_groups = set(str(item) for item in requested_groups) - group_ids
        if unknown_groups:
            raise ValueError(f"{output_id} has unknown evaluation groups: {sorted(unknown_groups)}")
        _require_equal(
            output.get("retain_all_declared_rows"),
            True,
            f"{output_id}.retain_all_declared_rows",
        )
        requested_endpoints = output.get("endpoints", [])
        if not isinstance(requested_endpoints, list):
            raise ValueError(f"{output_id}.endpoints must be a list")
        unknown_endpoints = set(str(item) for item in requested_endpoints) - endpoint_names
        if unknown_endpoints:
            raise ValueError(f"{output_id} has unknown endpoints: {sorted(unknown_endpoints)}")


def _run_matches_cell(run: EvaluationRunSpec, cell: Mapping[str, Any]) -> bool:
    return (
        run.channel_model == str(cell["channel_model"])
        and math.isclose(run.sigma2_e, float(cell["sigma2_e"]), rel_tol=0.0, abs_tol=1e-12)
        and math.isclose(run.snr_db, float(cell["snr_db"]), rel_tol=0.0, abs_tol=1e-12)
        and run.n_tx == int(cell["n_tx"])
        and run.covariance_mode == str(cell["covariance_mode"])
    )


def _cell_key(cell: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(cell["channel_model"]),
        float(cell["sigma2_e"]),
        float(cell["snr_db"]),
        int(cell["n_tx"]),
        str(cell["covariance_mode"]),
    )


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _require_equal(observed: Any, expected: Any, label: str) -> None:
    if observed != expected:
        raise ValueError(f"{label} mismatch: expected {expected!r}, observed {observed!r}")


def validate_evaluation_payloads(
    *,
    protocol: Mapping[str, Any],
    spec: EvaluationRunSpec,
    raw: Mapping[str, Any],
    aggregate: Mapping[str, Any],
) -> EvaluationAnalysisRecord:
    """Rederive every endpoint from packet arrays and cross-check cached summaries."""
    raw = _require_mapping(raw, "raw evaluation")
    aggregate = _require_mapping(aggregate, "aggregate evaluation")
    _require_equal(raw.get("run_id"), spec.run_id, "raw.run_id")
    _require_equal(aggregate.get("run_id"), spec.run_id, "aggregate.run_id")
    trace = _require_mapping(raw.get("trace"), "raw.trace")
    summary = _require_mapping(aggregate.get("summary"), "aggregate.summary")

    n_actions = _require_positive_int(trace.get("n_actions"), "trace.n_actions")
    _require_equal(n_actions, len(protocol["actions"]), "trace.n_actions")
    n_code = _require_positive_int(trace.get("n_code"), "trace.n_code")
    n_information = _require_positive_int(trace.get("n_information"), "trace.n_information")
    n_data = _require_positive_int(trace.get("n_data"), "trace.n_data")
    _require_equal(n_code, int(protocol["code"]["n"]), "trace.n_code")
    _require_equal(n_information, int(protocol["code"]["k"]), "trace.n_information")
    _require_equal(
        n_data,
        _expected_data_bits(protocol, spec.variant_id),
        "trace.n_data",
    )
    _require_equal(
        trace.get("packets_per_episode"),
        spec.packets_per_episode,
        "trace.packets_per_episode",
    )
    raw_episodes = trace.get("episodes")
    if not isinstance(raw_episodes, list) or len(raw_episodes) != spec.episodes:
        raise ValueError(
            f"raw episode count mismatch: expected {spec.episodes}, "
            f"observed {len(raw_episodes) if isinstance(raw_episodes, list) else None}"
        )

    cap = int(protocol["code"]["decoder"]["max_inner_iterations_per_pass"])
    episodes = tuple(
        _validate_analysis_episode(
            episode,
            expected_index=index,
            spec=spec,
            n_actions=n_actions,
            n_code=n_code,
            n_information=n_information,
            n_data=n_data,
            max_inner_iterations_per_pass=cap,
        )
        for index, episode in enumerate(raw_episodes)
    )
    expected_summary = _summarize_analysis_episodes(
        episodes,
        n_actions=n_actions,
        n_code=n_code,
        n_information=n_information,
        n_data=n_data,
    )
    _require_json_equal(summary, expected_summary, "aggregate.summary")
    return EvaluationAnalysisRecord(
        run_id=spec.run_id,
        spec=spec,
        n_actions=n_actions,
        n_code=n_code,
        n_information=n_information,
        n_data=n_data,
        episodes=episodes,
        aggregate_summary=expected_summary,
    )


def _validate_analysis_episode(
    value: Any,
    *,
    expected_index: int,
    spec: EvaluationRunSpec,
    n_actions: int,
    n_code: int,
    n_information: int,
    n_data: int,
    max_inner_iterations_per_pass: int,
) -> AnalysisEpisode:
    episode = _require_mapping(value, f"episode {expected_index}")
    _require_equal(episode.get("episode_index"), expected_index, f"episode {expected_index}.index")
    expected_stream_seed = spec.evaluation_seed * 10_000 + expected_index
    _require_equal(
        episode.get("stream_seed"),
        expected_stream_seed,
        f"episode {expected_index}.stream_seed",
    )
    packet_count = _require_positive_int(
        episode.get("packet_count"),
        f"episode {expected_index}.packet_count",
    )
    _require_equal(
        packet_count,
        spec.packets_per_episode,
        f"episode {expected_index}.packet_count",
    )
    reset_work_raw = _require_mapping(
        episode.get("reset_work"),
        f"episode {expected_index}.reset_work",
    )
    _require_equal(
        set(reset_work_raw),
        set(_RESET_WORK_FIELDS),
        f"episode {expected_index}.reset_work keys",
    )
    reset_work = {
        field: _require_nonnegative_int(
            reset_work_raw[field],
            f"episode {expected_index}.reset_work.{field}",
        )
        for field in _RESET_WORK_FIELDS
    }

    packet_raw = _require_mapping(
        episode.get("packet_outcomes"),
        f"episode {expected_index}.packet_outcomes",
    )
    expected_packet_fields = set(_PACKET_BASE_FIELDS) | set(_PACKET_COMPLEXITY_FIELDS)
    _require_equal(
        set(packet_raw),
        expected_packet_fields,
        f"episode {expected_index}.packet_outcomes keys",
    )
    packet_arrays: dict[str, list[Any]] = {}
    for field in (*_PACKET_BASE_FIELDS, *_PACKET_COMPLEXITY_FIELDS):
        array = packet_raw[field]
        if not isinstance(array, list) or len(array) != packet_count:
            raise ValueError(
                f"episode {expected_index}.{field} packet array length mismatch: "
                f"expected {packet_count}, observed "
                f"{len(array) if isinstance(array, list) else None}"
            )
        packet_arrays[field] = list(array)

    actions = _integer_array(packet_arrays["actions"], f"episode {expected_index}.actions")
    for action in actions:
        if not 0 <= action < n_actions:
            raise ValueError(
                f"episode {expected_index} action {action} is outside the action space"
            )
    binary_fields = (
        "syndrome_pass",
        "verified_pass",
        "true_success",
        "information_block_success",
        "data_payload_success",
    )
    binaries = {
        field: _binary_array(packet_arrays[field], f"episode {expected_index}.{field}")
        for field in binary_fields
    }
    bit_errors = _integer_array(
        packet_arrays["bit_errors"],
        f"episode {expected_index}.bit_errors",
    )
    information_bit_errors = _integer_array(
        packet_arrays["information_bit_errors"],
        f"episode {expected_index}.information_bit_errors",
    )
    data_bit_errors = _integer_array(
        packet_arrays["data_bit_errors"],
        f"episode {expected_index}.data_bit_errors",
    )
    rewards = _finite_float_array(
        packet_arrays["rewards"],
        f"episode {expected_index}.rewards",
    )
    nonnegative_packet_fields = (
        "action_cost",
        "detector_calls",
        "bp_passes",
        "bp_inner_iterations",
        *_PACKET_COMPLEXITY_FIELDS,
    )
    work_arrays = {
        field: _nonnegative_integer_array(
            packet_arrays[field],
            f"episode {expected_index}.{field}",
        )
        for field in nonnegative_packet_fields
    }

    for packet_index in range(packet_count):
        coded_errors = bit_errors[packet_index]
        information_errors = information_bit_errors[packet_index]
        data_errors = data_bit_errors[packet_index]
        if not 0 <= data_errors <= information_errors <= coded_errors <= n_code:
            raise ValueError(
                f"episode {expected_index} packet {packet_index} has inconsistent bit errors"
            )
        if information_errors > n_information or data_errors > n_data:
            raise ValueError(
                f"episode {expected_index} packet {packet_index} bit errors exceed field length"
            )
        _require_equal(
            binaries["true_success"][packet_index],
            int(coded_errors == 0),
            f"episode {expected_index} packet {packet_index}.true_success",
        )
        _require_equal(
            binaries["information_block_success"][packet_index],
            int(information_errors == 0),
            f"episode {expected_index} packet {packet_index}.information_block_success",
        )
        _require_equal(
            binaries["data_payload_success"][packet_index],
            int(data_errors == 0),
            f"episode {expected_index} packet {packet_index}.data_payload_success",
        )
        if binaries["verified_pass"][packet_index] > binaries["syndrome_pass"][packet_index]:
            raise ValueError(
                f"episode {expected_index} packet {packet_index} verifies without zero syndrome"
            )
        bp_passes = work_arrays["bp_passes"][packet_index]
        bp_iterations = work_arrays["bp_inner_iterations"][packet_index]
        if bp_iterations > bp_passes * max_inner_iterations_per_pass:
            raise ValueError(
                f"episode {expected_index} packet {packet_index} exceeds "
                f"{max_inner_iterations_per_pass} inner iterations per BP pass"
            )

    syndrome_successes = sum(binaries["syndrome_pass"])
    verified_successes = sum(binaries["verified_pass"])
    true_successes = sum(binaries["true_success"])
    information_successes = sum(binaries["information_block_success"])
    data_successes = sum(binaries["data_payload_success"])
    coded_error_total = sum(bit_errors)
    information_error_total = sum(information_bit_errors)
    data_error_total = sum(data_bit_errors)
    false_accepts = sum(
        verified and not truth
        for verified, truth in zip(
            binaries["verified_pass"],
            binaries["true_success"],
            strict=True,
        )
    )
    false_accepts_information = sum(
        verified and not truth
        for verified, truth in zip(
            binaries["verified_pass"],
            binaries["information_block_success"],
            strict=True,
        )
    )
    false_accepts_data = sum(
        verified and not truth
        for verified, truth in zip(
            binaries["verified_pass"],
            binaries["data_payload_success"],
            strict=True,
        )
    )
    syndrome_aliases = sum(
        syndrome and not truth
        for syndrome, truth in zip(
            binaries["syndrome_pass"],
            binaries["true_success"],
            strict=True,
        )
    )
    positive_rewards = sum(reward > 0.0 for reward in rewards)
    reward_sum = float(sum(rewards))
    action_counts = tuple(actions.count(action) for action in range(n_actions))
    packet_work_totals = {
        field: int(sum(work_arrays[field]))
        for field in (
            "action_cost",
            "detector_calls",
            "bp_passes",
            "bp_inner_iterations",
            *_PACKET_COMPLEXITY_FIELDS,
        )
    }
    metrics = {
        "scr": syndrome_successes / packet_count,
        "vsr": verified_successes / packet_count,
        "tps": true_successes / packet_count,
        "information_block_success_rate": information_successes / packet_count,
        "data_payload_success_rate": data_successes / packet_count,
        "coded_ber": coded_error_total / (packet_count * n_code),
        "information_ber": information_error_total / (packet_count * n_information),
        "data_ber": data_error_total / (packet_count * n_data),
        "false_accept_rate": false_accepts / packet_count,
        "false_accept_information_rate": false_accepts_information / packet_count,
        "false_accept_data_rate": false_accepts_data / packet_count,
        "syndrome_alias_rate": syndrome_aliases / packet_count,
        "positive_reward_rate": positive_rewards / packet_count,
        "mean_reward_per_packet": reward_sum / packet_count,
        "mean_action_cost_per_packet": packet_work_totals["action_cost"] / packet_count,
        "mean_detector_calls_per_packet": packet_work_totals["detector_calls"] / packet_count,
        "mean_bp_passes_per_packet": packet_work_totals["bp_passes"] / packet_count,
        "mean_bp_inner_iterations_per_packet": (
            packet_work_totals["bp_inner_iterations"] / packet_count
        ),
        **{
            f"mean_{field}_per_packet": packet_work_totals[field] / packet_count
            for field in _PACKET_COMPLEXITY_FIELDS
        },
    }
    event_counts = {
        "syndrome_success_count": syndrome_successes,
        "verified_success_count": verified_successes,
        "true_success_count": true_successes,
        "information_success_count": information_successes,
        "data_success_count": data_successes,
        "coded_bit_error_count": coded_error_total,
        "information_bit_error_count": information_error_total,
        "data_bit_error_count": data_error_total,
        "false_accept_count": false_accepts,
        "false_accept_information_count": false_accepts_information,
        "false_accept_data_count": false_accepts_data,
        "syndrome_alias_count": syndrome_aliases,
        "positive_reward_count": positive_rewards,
    }
    expected_episode = {
        "episode_index": expected_index,
        "stream_seed": expected_stream_seed,
        "reset_work": reset_work,
        "packet_count": packet_count,
        "scr": metrics["scr"],
        "vsr": metrics["vsr"],
        "tps": metrics["tps"],
        "information_block_success_rate": metrics["information_block_success_rate"],
        "data_payload_success_rate": metrics["data_payload_success_rate"],
        "coded_ber": metrics["coded_ber"],
        "information_ber": metrics["information_ber"],
        "data_ber": metrics["data_ber"],
        "false_accept_count": false_accepts,
        "false_accept_information_count": false_accepts_information,
        "false_accept_data_count": false_accepts_data,
        "syndrome_alias_count": syndrome_aliases,
        "positive_reward_count": positive_rewards,
        "reward_sum": reward_sum,
        "action_counts": list(action_counts),
        "action_cost": packet_work_totals["action_cost"],
        "detector_calls": packet_work_totals["detector_calls"],
        "bp_passes": packet_work_totals["bp_passes"],
        "bp_inner_iterations": packet_work_totals["bp_inner_iterations"],
        **{field: packet_work_totals[field] for field in _PACKET_COMPLEXITY_FIELDS},
        "packet_outcomes": {
            **{field: packet_arrays[field] for field in _PACKET_BASE_FIELDS},
            **{field: packet_arrays[field] for field in _PACKET_COMPLEXITY_FIELDS},
        },
    }
    _require_json_equal(episode, expected_episode, f"episode {expected_index}")
    return AnalysisEpisode(
        episode_index=expected_index,
        stream_seed=expected_stream_seed,
        packet_count=packet_count,
        metrics=metrics,
        event_counts=event_counts,
        action_counts=action_counts,
        packet_work_totals=packet_work_totals,
        reset_work=reset_work,
    )


def _summarize_analysis_episodes(
    episodes: Sequence[AnalysisEpisode],
    *,
    n_actions: int,
    n_code: int,
    n_information: int,
    n_data: int,
) -> dict[str, Any]:
    packets = sum(episode.packet_count for episode in episodes)
    if packets <= 0:
        raise ValueError("analysis record contains no packets")
    action_counts = [
        sum(episode.action_counts[action] for episode in episodes) for action in range(n_actions)
    ]
    event_totals = {
        field: sum(episode.event_counts[field] for episode in episodes)
        for field in episodes[0].event_counts
    }
    work_totals = {
        field: sum(episode.packet_work_totals[field] for episode in episodes)
        for field in episodes[0].packet_work_totals
    }
    reward_sum = sum(
        episode.metrics["mean_reward_per_packet"] * episode.packet_count for episode in episodes
    )
    additional_work_summary = {
        f"mean_{field}_per_packet": work_totals[field] / packets
        for field in _PACKET_COMPLEXITY_FIELDS
    }
    reset_work_summary: dict[str, int | float] = {}
    for field in _RESET_COUNT_FIELDS:
        total = sum(episode.reset_work[field] for episode in episodes)
        reset_work_summary[f"total_{field}"] = total
        reset_work_summary[f"mean_{field}_per_episode"] = total / len(episodes)
        reset_work_summary[f"amortized_{field}_per_packet"] = total / packets
    return {
        "completed_episodes": len(episodes),
        "packets": packets,
        "scr": event_totals["syndrome_success_count"] / packets,
        "vsr": event_totals["verified_success_count"] / packets,
        "tps": event_totals["true_success_count"] / packets,
        "information_block_success_rate": (event_totals["information_success_count"] / packets),
        "data_payload_success_rate": event_totals["data_success_count"] / packets,
        "coded_ber": event_totals["coded_bit_error_count"] / (packets * n_code),
        "information_ber": (
            event_totals["information_bit_error_count"] / (packets * n_information)
        ),
        "data_ber": event_totals["data_bit_error_count"] / (packets * n_data),
        "false_accept_count": event_totals["false_accept_count"],
        "false_accept_information_count": event_totals["false_accept_information_count"],
        "false_accept_data_count": event_totals["false_accept_data_count"],
        "syndrome_alias_count": event_totals["syndrome_alias_count"],
        "positive_reward_rate": event_totals["positive_reward_count"] / packets,
        "mean_reward_per_packet": reward_sum / packets,
        "action_distribution": [count / packets for count in action_counts],
        "mean_action_cost_per_packet": work_totals["action_cost"] / packets,
        "mean_detector_calls_per_packet": work_totals["detector_calls"] / packets,
        "mean_bp_passes_per_packet": work_totals["bp_passes"] / packets,
        "mean_bp_inner_iterations_per_packet": work_totals["bp_inner_iterations"] / packets,
        **additional_work_summary,
        **reset_work_summary,
    }


def _expected_data_bits(protocol: Mapping[str, Any], variant_id: str) -> int:
    variants = training_variants(protocol)
    if variant_id not in variants:
        raise ValueError(f"unknown analysis variant: {variant_id}")
    crc_width = int(variants[variant_id].crc_width)
    matches = [
        int(item["data_bits"])
        for item in protocol["crc"]["variants"]
        if int(item["width"]) == crc_width
    ]
    if len(matches) != 1:
        raise ValueError(f"CRC-{crc_width} has no unique data-bit declaration")
    return matches[0]


def _integer_array(values: Sequence[Any], label: str) -> list[int]:
    result: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{label} must contain JSON integers")
        result.append(value)
    return result


def _nonnegative_integer_array(values: Sequence[Any], label: str) -> list[int]:
    result = _integer_array(values, label)
    if any(value < 0 for value in result):
        raise ValueError(f"{label} must be non-negative")
    return result


def _binary_array(values: Sequence[Any], label: str) -> list[int]:
    result = _integer_array(values, label)
    if any(value not in {0, 1} for value in result):
        raise ValueError(f"{label} must contain only zero or one")
    return result


def _finite_float_array(values: Sequence[Any], label: str) -> list[float]:
    result: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} must contain finite numbers")
        normalized = float(value)
        if not math.isfinite(normalized):
            raise ValueError(f"{label} must contain finite numbers")
        result.append(normalized)
    return result


def _require_positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _require_nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _require_json_equal(observed: Any, expected: Any, label: str) -> None:
    if isinstance(expected, Mapping):
        if not isinstance(observed, Mapping):
            raise ValueError(f"{label} mismatch: expected an object")
        if set(observed) != set(expected):
            raise ValueError(
                f"{label} keys mismatch: expected {sorted(expected)}, observed {sorted(observed)}"
            )
        for field, expected_value in expected.items():
            _require_json_equal(observed[field], expected_value, f"{label}.{field}")
        return
    if isinstance(expected, (list, tuple)):
        if not isinstance(observed, (list, tuple)) or len(observed) != len(expected):
            raise ValueError(f"{label} mismatch: sequence length or type differs")
        for index, (observed_value, expected_value) in enumerate(
            zip(observed, expected, strict=True)
        ):
            _require_json_equal(observed_value, expected_value, f"{label}[{index}]")
        return
    if isinstance(expected, float):
        if (
            isinstance(observed, bool)
            or not isinstance(observed, (int, float))
            or not math.isfinite(float(observed))
            or not math.isclose(float(observed), expected, rel_tol=0.0, abs_tol=1e-12)
        ):
            raise ValueError(f"{label} mismatch: expected {expected!r}, observed {observed!r}")
        return
    if observed != expected:
        raise ValueError(f"{label} mismatch: expected {expected!r}, observed {observed!r}")
