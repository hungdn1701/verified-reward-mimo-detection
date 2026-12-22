"""Seed-aware estimators and predeclared primary contrasts for JWCN R1."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from dqn_mimo.experiments.jwcn_r1_analysis import (
    AnalysisEpisode,
    EvaluationAnalysisRecord,
)
from dqn_mimo.experiments.jwcn_r1_statistics import (
    clopper_pearson_interval,
    holm_adjust,
    learned_policy_interval,
    one_sample_student_t_test,
    paired_cluster_bootstrap,
    student_t_interval,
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
_RESET_COUNT_FIELDS = {
    "condition_number_svd_calls",
    "pilot_residual_evaluations",
    "pilot_receiver_model_builds",
    "pilot_covariance_eigendecomposition_2n_rx_calls",
    "initial_observation_assemblies",
}


def estimate_policy_endpoint(
    records: Sequence[EvaluationAnalysisRecord],
    *,
    selector: Mapping[str, Any],
    cell: Mapping[str, Any],
    endpoint: str,
    protocol: Mapping[str, Any],
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Estimate one cell without treating packets or episodes as seed replicates."""
    selected = _complete_policy_records(
        records,
        selector=selector,
        cell=cell,
        protocol=protocol,
    )
    normalized_selector = _normalize_selector(selector)
    if normalized_selector["kind"] == "dqn":
        estimates_by_training_seed = {
            training_seed: _mean_episode_endpoint(
                [record for record in selected if record.spec.training_seed == training_seed],
                endpoint,
            )
            for training_seed in _training_seeds(protocol)
        }
        interval = learned_policy_interval(
            protocol,
            estimates_by_training_seed,
            confidence=confidence,
        )
        replicate_axis = "training_seed"
        replicate_estimates = [
            {"training_seed": seed, "estimate": estimates_by_training_seed[seed]}
            for seed in _training_seeds(protocol)
        ]
    else:
        estimates_by_evaluation_seed = {
            evaluation_seed: _mean_episode_endpoint(
                [record for record in selected if record.spec.evaluation_seed == evaluation_seed],
                endpoint,
            )
            for evaluation_seed in _evaluation_seeds(protocol)
        }
        interval = student_t_interval(
            [
                estimates_by_evaluation_seed[evaluation_seed]
                for evaluation_seed in _evaluation_seeds(protocol)
            ],
            confidence=confidence,
        )
        replicate_axis = "evaluation_seed"
        replicate_estimates = [
            {
                "evaluation_seed": evaluation_seed,
                "estimate": estimates_by_evaluation_seed[evaluation_seed],
            }
            for evaluation_seed in _evaluation_seeds(protocol)
        ]
    return {
        "policy": normalized_selector,
        "cell": _normalized_cell(cell),
        "endpoint": str(endpoint),
        "point_estimate": interval["mean"],
        "interval": interval,
        "replicate_axis": replicate_axis,
        "replicate_estimates": replicate_estimates,
        "run_count": len(selected),
        "episode_clusters": sum(len(record.episodes) for record in selected),
        "packet_iid_used": False,
    }


def estimate_false_accept_interval(
    records: Sequence[EvaluationAnalysisRecord],
    *,
    selector: Mapping[str, Any],
    cell: Mapping[str, Any],
    event_count: str,
    protocol: Mapping[str, Any],
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Apply the frozen exact bound without pooling learned training seeds."""
    allowed = {
        "false_accept_count",
        "false_accept_information_count",
        "false_accept_data_count",
    }
    if event_count not in allowed:
        raise ValueError(f"unsupported false-accept event count: {event_count!r}")
    selected = _complete_policy_records(
        records,
        selector=selector,
        cell=cell,
        protocol=protocol,
    )
    normalized_selector = _normalize_selector(selector)
    common = {
        "policy": normalized_selector,
        "cell": _normalized_cell(cell),
        "event_count": event_count,
        "interval_method": "two_sided_clopper_pearson",
        "confidence": float(confidence),
    }
    if normalized_selector["kind"] == "dqn":
        intervals = []
        for training_seed in _training_seeds(protocol):
            seed_records = [
                record for record in selected if record.spec.training_seed == training_seed
            ]
            events, trials = _event_count_and_trials(seed_records, event_count)
            intervals.append(
                {
                    "training_seed": training_seed,
                    **clopper_pearson_interval(
                        events=events,
                        trials=trials,
                        confidence=confidence,
                    ),
                }
            )
        return {
            **common,
            "replicate_axis": "training_seed",
            "intervals": intervals,
            "reported_upper_bound": max(float(item["upper"]) for item in intervals),
            "training_seeds_pooled": False,
        }
    events, trials = _event_count_and_trials(selected, event_count)
    return {
        **common,
        "replicate_axis": "none",
        **clopper_pearson_interval(
            events=events,
            trials=trials,
            confidence=confidence,
        ),
    }


def estimate_action_distribution(
    records: Sequence[EvaluationAnalysisRecord],
    *,
    selector: Mapping[str, Any],
    cell: Mapping[str, Any],
    protocol: Mapping[str, Any],
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Estimate each action probability on the same seed axis as policy endpoints."""
    selected = _complete_policy_records(
        records,
        selector=selector,
        cell=cell,
        protocol=protocol,
    )
    normalized_selector = _normalize_selector(selector)
    actions = []
    for action in protocol["actions"]:
        action_id = int(action["id"])

        def action_fraction(episode: AnalysisEpisode, *, index: int = action_id) -> float:
            if len(episode.action_counts) != len(protocol["actions"]):
                raise ValueError("episode action-count dimension mismatch")
            if sum(episode.action_counts) != episode.packet_count:
                raise ValueError("episode action counts do not sum to packet_count")
            return episode.action_counts[index] / episode.packet_count

        estimate = _estimate_episode_quantity(
            selected,
            selector=normalized_selector,
            protocol=protocol,
            accessor=action_fraction,
            confidence=confidence,
        )
        actions.append(
            {
                "action_id": action_id,
                "action_name": str(action["name"]),
                **estimate,
            }
        )
    return {
        "policy": normalized_selector,
        "cell": _normalized_cell(cell),
        "actions": actions,
        "probabilities_sum_to_one": math.isclose(
            sum(float(item["point_estimate"]) for item in actions),
            1.0,
            rel_tol=0.0,
            abs_tol=1e-12,
        ),
        "packet_iid_used": False,
    }


def estimate_reset_work(
    records: Sequence[EvaluationAnalysisRecord],
    *,
    selector: Mapping[str, Any],
    cell: Mapping[str, Any],
    protocol: Mapping[str, Any],
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Report reset counters separately from their per-packet amortization."""
    selected = _complete_policy_records(
        records,
        selector=selector,
        cell=cell,
        protocol=protocol,
    )
    normalized_selector = _normalize_selector(selector)
    observed_keys = {
        tuple(episode.reset_work) for record in selected for episode in record.episodes
    }
    if observed_keys != {_RESET_WORK_FIELDS}:
        raise ValueError(
            "reset-work fields differ from the frozen analysis schema: "
            f"observed={sorted(observed_keys)}"
        )
    fields: dict[str, Any] = {}
    for field in _RESET_WORK_FIELDS:
        per_episode = _estimate_episode_quantity(
            selected,
            selector=normalized_selector,
            protocol=protocol,
            accessor=lambda episode, field=field: float(episode.reset_work[field]),
            confidence=confidence,
        )
        field_report: dict[str, Any] = {"per_episode": per_episode}
        if field in _RESET_COUNT_FIELDS:
            field_report["amortized_per_packet"] = _estimate_episode_quantity(
                selected,
                selector=normalized_selector,
                protocol=protocol,
                accessor=lambda episode, field=field: (
                    episode.reset_work[field] / episode.packet_count
                ),
                confidence=confidence,
            )
        fields[field] = field_report
    return {
        "policy": normalized_selector,
        "cell": _normalized_cell(cell),
        "fields": fields,
        "condition_number_update_frequency": "once_per_episode_reset",
        "pilot_residual_update_frequency": "once_per_episode_reset",
        "packet_iid_used": False,
    }


def paired_policy_contrast(
    records: Sequence[EvaluationAnalysisRecord],
    *,
    left_selector: Mapping[str, Any],
    right_selector: Mapping[str, Any],
    cell: Mapping[str, Any],
    endpoint: str,
    protocol: Mapping[str, Any],
    bootstrap_replicates: int,
    bootstrap_seed: int,
    confidence: float = 0.95,
    right_cell: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute left-minus-right episode contrasts on identical random streams."""
    right_cell = cell if right_cell is None else right_cell
    left_records = _complete_policy_records(
        records,
        selector=left_selector,
        cell=cell,
        protocol=protocol,
    )
    right_records = _complete_policy_records(
        records,
        selector=right_selector,
        cell=right_cell,
        protocol=protocol,
    )
    left_selector = _normalize_selector(left_selector)
    right_selector = _normalize_selector(right_selector)
    left_episode_values = _averaged_episode_values(
        left_records,
        selector=left_selector,
        endpoint=endpoint,
        protocol=protocol,
    )
    right_episode_values = _averaged_episode_values(
        right_records,
        selector=right_selector,
        endpoint=endpoint,
        protocol=protocol,
    )
    if set(left_episode_values) != set(right_episode_values):
        raise ValueError("paired policies do not contain identical episode stream identities")
    keys = sorted(left_episode_values)
    strata = [
        (*_cell_key(cell), *_cell_key(right_cell), evaluation_seed) for evaluation_seed, _ in keys
    ]
    paired_interval = paired_cluster_bootstrap(
        [left_episode_values[key] for key in keys],
        [right_episode_values[key] for key in keys],
        strata=strata,
        replicates=bootstrap_replicates,
        rng_seed=bootstrap_seed,
        confidence=confidence,
    )
    seed_differences = _training_seed_differences(
        left_records,
        right_records,
        left_selector=left_selector,
        right_selector=right_selector,
        endpoint=endpoint,
        protocol=protocol,
    )
    primary_test = (
        one_sample_student_t_test(
            [item["difference"] for item in seed_differences],
        )
        if seed_differences
        else None
    )
    return {
        "left_policy": left_selector,
        "right_policy": right_selector,
        "cell": _normalized_cell(cell),
        "left_cell": _normalized_cell(cell),
        "right_cell": _normalized_cell(right_cell),
        "endpoint": str(endpoint),
        "orientation": "left_minus_right",
        "paired_episode_clusters": len(keys),
        "training_seed_differences": seed_differences,
        "paired_interval": paired_interval,
        "primary_test": primary_test,
        "packet_iid_used": False,
    }


def build_primary_hypothesis_report(
    records: Sequence[EvaluationAnalysisRecord],
    *,
    analysis_plan: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate every predeclared primary row, then apply one Holm family."""
    primary = _mapping(
        analysis_plan.get("primary_hypothesis_family"),
        "primary_hypothesis_family",
    )
    estimation = _mapping(analysis_plan.get("estimation"), "estimation")
    endpoint = str(primary["endpoint"])
    left_selector = _mapping(primary.get("left_policy"), "primary.left_policy")
    right_selector = _mapping(primary.get("right_policy"), "primary.right_policy")
    confidence = float(estimation["confidence"])
    rows: list[dict[str, Any]] = []
    raw_p_values: dict[str, float] = {}
    for cell_value in primary["cells"]:
        cell = _mapping(cell_value, "primary cell")
        hypothesis_id = str(cell["hypothesis_id"])
        left = estimate_policy_endpoint(
            records,
            selector=left_selector,
            cell=cell,
            endpoint=endpoint,
            protocol=protocol,
            confidence=confidence,
        )
        right = estimate_policy_endpoint(
            records,
            selector=right_selector,
            cell=cell,
            endpoint=endpoint,
            protocol=protocol,
            confidence=confidence,
        )
        contrast = paired_policy_contrast(
            records,
            left_selector=left_selector,
            right_selector=right_selector,
            cell=cell,
            endpoint=endpoint,
            protocol=protocol,
            bootstrap_replicates=int(estimation["bootstrap_replicates"]),
            bootstrap_seed=int(estimation["bootstrap_seed"]),
            confidence=confidence,
        )
        primary_test = contrast["primary_test"]
        if not isinstance(primary_test, Mapping):
            raise ValueError("primary contrast does not define a training-seed test")
        raw_p_values[hypothesis_id] = float(primary_test["p_value"])
        rows.append(
            {
                "hypothesis_id": hypothesis_id,
                "cell": _normalized_cell(cell),
                "left": left,
                "right": right,
                "contrast": contrast,
            }
        )
    multiplicity = holm_adjust(
        raw_p_values,
        alpha=float(estimation["primary_alpha"]),
    )
    for row in rows:
        row["multiplicity"] = multiplicity[row["hypothesis_id"]]
    return {
        "analysis_id": analysis_plan["analysis_id"],
        "family_id": primary["family_id"],
        "endpoint": endpoint,
        "alternative": primary["alternative"],
        "orientation": "left_minus_right",
        "multiplicity_method": "holm",
        "alpha": float(estimation["primary_alpha"]),
        "hypothesis_count": len(rows),
        "hypotheses": rows,
        "complete": True,
    }


def _complete_policy_records(
    records: Sequence[EvaluationAnalysisRecord],
    *,
    selector: Mapping[str, Any],
    cell: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> tuple[EvaluationAnalysisRecord, ...]:
    selector = _normalize_selector(selector)
    selected = tuple(
        record
        for record in records
        if _record_matches_selector(record, selector) and _record_matches_cell(record, cell)
    )
    observed: dict[tuple[int | None, int], EvaluationAnalysisRecord] = {}
    for record in selected:
        key = (record.spec.training_seed, record.spec.evaluation_seed)
        if key in observed:
            raise ValueError(f"duplicate policy run for seed pair {key}")
        observed[key] = record
    evaluation_seeds = _evaluation_seeds(protocol)
    if selector["kind"] == "dqn":
        expected = {
            (training_seed, evaluation_seed)
            for training_seed in _training_seeds(protocol)
            for evaluation_seed in evaluation_seeds
        }
    else:
        expected = {(None, evaluation_seed) for evaluation_seed in evaluation_seeds}
    if set(observed) != expected:
        raise ValueError(
            "analysis requires a complete policy run set: "
            f"expected {len(expected)}, observed {len(observed)}"
        )
    identities_by_evaluation_seed: dict[int, set[tuple[tuple[int, int], ...]]] = {}
    for record in selected:
        identities_by_evaluation_seed.setdefault(record.spec.evaluation_seed, set()).add(
            tuple((episode.episode_index, episode.stream_seed) for episode in record.episodes)
        )
    if any(
        len(identities) != 1 or not next(iter(identities), ())
        for identities in identities_by_evaluation_seed.values()
    ):
        raise ValueError(
            "policy runs do not share one complete episode identity set within each evaluation seed"
        )
    index_sets = {
        tuple(index for index, _ in next(iter(identities)))
        for identities in identities_by_evaluation_seed.values()
    }
    if len(index_sets) != 1:
        raise ValueError("evaluation seeds do not share one episode-index grid")
    return tuple(sorted(selected, key=lambda record: record.run_id))


def _averaged_episode_values(
    records: Sequence[EvaluationAnalysisRecord],
    *,
    selector: Mapping[str, Any],
    endpoint: str,
    protocol: Mapping[str, Any],
) -> dict[tuple[int, int], float]:
    grouped: dict[tuple[int, int], list[float]] = {}
    for record in records:
        for episode in record.episodes:
            key = (record.spec.evaluation_seed, episode.episode_index)
            grouped.setdefault(key, []).append(_episode_endpoint(episode, endpoint))
    expected_replicates = len(_training_seeds(protocol)) if selector["kind"] == "dqn" else 1
    if any(len(values) != expected_replicates for values in grouped.values()):
        raise ValueError("episode stream lacks the required policy-seed replicates")
    return {key: sum(values) / len(values) for key, values in grouped.items()}


def _training_seed_differences(
    left_records: Sequence[EvaluationAnalysisRecord],
    right_records: Sequence[EvaluationAnalysisRecord],
    *,
    left_selector: Mapping[str, Any],
    right_selector: Mapping[str, Any],
    endpoint: str,
    protocol: Mapping[str, Any],
) -> list[dict[str, float | int]]:
    if left_selector["kind"] == "fixed" and right_selector["kind"] == "fixed":
        return []
    differences: list[dict[str, float | int]] = []
    for training_seed in _training_seeds(protocol):
        left_values = _episode_values_for_training_seed(
            left_records,
            selector=left_selector,
            training_seed=training_seed,
            endpoint=endpoint,
        )
        right_values = _episode_values_for_training_seed(
            right_records,
            selector=right_selector,
            training_seed=training_seed,
            endpoint=endpoint,
        )
        if set(left_values) != set(right_values):
            raise ValueError("training-seed contrast lacks identical episode streams")
        keys = sorted(left_values)
        difference = sum(left_values[key] - right_values[key] for key in keys) / len(keys)
        differences.append({"training_seed": training_seed, "difference": difference})
    return differences


def _episode_values_for_training_seed(
    records: Sequence[EvaluationAnalysisRecord],
    *,
    selector: Mapping[str, Any],
    training_seed: int,
    endpoint: str,
) -> dict[tuple[int, int], float]:
    selected = (
        records
        if selector["kind"] == "fixed"
        else [record for record in records if record.spec.training_seed == training_seed]
    )
    values: dict[tuple[int, int], float] = {}
    for record in selected:
        for episode in record.episodes:
            key = (record.spec.evaluation_seed, episode.episode_index)
            if key in values:
                raise ValueError(f"duplicate episode stream in seed contrast: {key}")
            values[key] = _episode_endpoint(episode, endpoint)
    if not values:
        raise ValueError(f"no episodes for training seed {training_seed}")
    return values


def _mean_episode_endpoint(
    records: Sequence[EvaluationAnalysisRecord],
    endpoint: str,
) -> float:
    values = [
        _episode_endpoint(episode, endpoint) for record in records for episode in record.episodes
    ]
    if not values:
        raise ValueError(f"no episode values for endpoint {endpoint!r}")
    return sum(values) / len(values)


def _event_count_and_trials(
    records: Sequence[EvaluationAnalysisRecord],
    event_count: str,
) -> tuple[int, int]:
    events = 0
    trials = 0
    for record in records:
        for episode in record.episodes:
            if event_count not in episode.event_counts:
                raise ValueError(f"episode does not contain event count {event_count!r}")
            count = episode.event_counts[event_count]
            if (
                isinstance(count, bool)
                or not isinstance(count, int)
                or not 0 <= count <= episode.packet_count
            ):
                raise ValueError(
                    f"invalid {event_count!r} for episode {episode.episode_index}: {count!r}"
                )
            events += count
            trials += episode.packet_count
    if trials <= 0:
        raise ValueError("false-accept interval contains no packet trials")
    return events, trials


def _estimate_episode_quantity(
    records: Sequence[EvaluationAnalysisRecord],
    *,
    selector: Mapping[str, Any],
    protocol: Mapping[str, Any],
    accessor,
    confidence: float,
) -> dict[str, Any]:
    if selector["kind"] == "dqn":
        estimates = {
            training_seed: _mean_episode_quantity(
                [record for record in records if record.spec.training_seed == training_seed],
                accessor,
            )
            for training_seed in _training_seeds(protocol)
        }
        interval = learned_policy_interval(
            protocol,
            estimates,
            confidence=confidence,
        )
        replicate_axis = "training_seed"
        replicate_estimates = [
            {"training_seed": seed, "estimate": estimates[seed]}
            for seed in _training_seeds(protocol)
        ]
    else:
        estimates = {
            evaluation_seed: _mean_episode_quantity(
                [record for record in records if record.spec.evaluation_seed == evaluation_seed],
                accessor,
            )
            for evaluation_seed in _evaluation_seeds(protocol)
        }
        interval = student_t_interval(
            [estimates[seed] for seed in _evaluation_seeds(protocol)],
            confidence=confidence,
        )
        replicate_axis = "evaluation_seed"
        replicate_estimates = [
            {"evaluation_seed": seed, "estimate": estimates[seed]}
            for seed in _evaluation_seeds(protocol)
        ]
    return {
        "point_estimate": interval["mean"],
        "interval": interval,
        "replicate_axis": replicate_axis,
        "replicate_estimates": replicate_estimates,
        "episode_clusters": sum(len(record.episodes) for record in records),
    }


def _mean_episode_quantity(records, accessor) -> float:
    values = [float(accessor(episode)) for record in records for episode in record.episodes]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("episode quantity must contain finite values")
    return sum(values) / len(values)


def _episode_endpoint(episode: AnalysisEpisode, endpoint: str) -> float:
    if endpoint not in episode.metrics:
        raise ValueError(f"episode does not contain endpoint {endpoint!r}")
    value = float(episode.metrics[endpoint])
    if not math.isfinite(value):
        raise ValueError(f"episode endpoint {endpoint!r} is non-finite")
    return value


def _record_matches_selector(
    record: EvaluationAnalysisRecord,
    selector: Mapping[str, Any],
) -> bool:
    return (
        record.spec.policy_kind == selector["kind"]
        and record.spec.variant_id == selector["variant"]
        and record.spec.fixed_action == selector.get("action")
    )


def _record_matches_cell(
    record: EvaluationAnalysisRecord,
    cell: Mapping[str, Any],
) -> bool:
    spec = record.spec
    return (
        spec.channel_model == str(cell["channel_model"])
        and math.isclose(spec.sigma2_e, float(cell["sigma2_e"]), rel_tol=0.0, abs_tol=1e-12)
        and math.isclose(spec.snr_db, float(cell["snr_db"]), rel_tol=0.0, abs_tol=1e-12)
        and spec.n_tx == int(cell["n_tx"])
        and spec.covariance_mode == str(cell["covariance_mode"])
    )


def _normalize_selector(selector: Mapping[str, Any]) -> dict[str, Any]:
    selector = _mapping(selector, "policy selector")
    kind = selector.get("kind")
    variant = selector.get("variant")
    if kind not in {"dqn", "fixed"} or not isinstance(variant, str) or not variant:
        raise ValueError("policy selector requires kind in {dqn,fixed} and a variant")
    if kind == "dqn":
        if selector.get("action") is not None:
            raise ValueError("DQN selector cannot declare an action")
        return {"kind": "dqn", "variant": variant}
    action = selector.get("action")
    if isinstance(action, bool) or not isinstance(action, int):
        raise ValueError("fixed selector requires an integer action")
    return {"kind": "fixed", "variant": variant, "action": action}


def _normalized_cell(cell: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "channel_model": str(cell["channel_model"]),
        "sigma2_e": float(cell["sigma2_e"]),
        "snr_db": float(cell["snr_db"]),
        "n_tx": int(cell["n_tx"]),
        "covariance_mode": str(cell["covariance_mode"]),
    }


def _cell_key(cell: Mapping[str, Any]) -> tuple[Any, ...]:
    normalized = _normalized_cell(cell)
    return (
        normalized["channel_model"],
        normalized["sigma2_e"],
        normalized["snr_db"],
        normalized["n_tx"],
        normalized["covariance_mode"],
    )


def _training_seeds(protocol: Mapping[str, Any]) -> tuple[int, ...]:
    return tuple(int(seed) for seed in protocol["training"]["seeds"])


def _evaluation_seeds(protocol: Mapping[str, Any]) -> tuple[int, ...]:
    return tuple(int(seed) for seed in protocol["evaluation"]["stream_seeds"])


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value
