"""Frozen uncertainty calculations for JWCN R1 evaluation evidence."""

from __future__ import annotations

import re
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import beta, t


def _confidence(value: float) -> float:
    confidence = float(value)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between zero and one")
    return confidence


def student_t_interval(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
) -> dict[str, float | int]:
    """Two-sided interval over independent replicate-level estimates."""
    samples = np.asarray(values, dtype=float)
    if samples.ndim != 1 or samples.size < 2 or not np.all(np.isfinite(samples)):
        raise ValueError("student_t_interval requires at least two finite one-dimensional values")
    confidence = _confidence(confidence)
    mean = float(np.mean(samples))
    sample_std = float(np.std(samples, ddof=1))
    critical = float(t.ppf(0.5 + confidence / 2.0, df=samples.size - 1))
    half_width = critical * sample_std / float(np.sqrt(samples.size))
    return {
        "n": int(samples.size),
        "mean": mean,
        "sample_std": sample_std,
        "confidence": confidence,
        "lower": mean - half_width,
        "upper": mean + half_width,
    }


def learned_policy_interval(
    protocol: Mapping[str, Any],
    estimates_by_training_seed: Mapping[int, float],
    *,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Apply Student-t only after all three frozen training seeds are present."""
    declared = tuple(int(seed) for seed in protocol["training"]["seeds"])
    observed = tuple(sorted(int(seed) for seed in estimates_by_training_seed))
    if observed != tuple(sorted(declared)):
        raise ValueError(f"learned-policy interval requires training seeds {declared}")
    result = student_t_interval(
        [float(estimates_by_training_seed[seed]) for seed in declared],
        confidence=confidence,
    )
    return {"training_seeds": list(declared), **result}


def one_sample_student_t_test(
    values: Sequence[float],
    *,
    null_value: float = 0.0,
) -> dict[str, float | int | bool | None]:
    """Two-sided replicate-level t-test with conservative zero-variance handling."""
    samples = np.asarray(values, dtype=float)
    null_value = float(null_value)
    if (
        samples.ndim != 1
        or samples.size < 2
        or not np.all(np.isfinite(samples))
        or not np.isfinite(null_value)
    ):
        raise ValueError(
            "one_sample_student_t_test requires at least two finite "
            "one-dimensional values and a finite null"
        )
    mean = float(np.mean(samples))
    sample_std = float(np.std(samples, ddof=1))
    zero_tolerance = float(
        np.finfo(float).eps * max(1.0, abs(null_value), float(np.max(np.abs(samples))))
    )
    if sample_std <= zero_tolerance:
        statistic: float | None = None
        p_value = 1.0
        degenerate = True
    else:
        statistic = (mean - null_value) / (sample_std / float(np.sqrt(samples.size)))
        p_value = float(2.0 * t.sf(abs(statistic), df=samples.size - 1))
        degenerate = False
    return {
        "n": int(samples.size),
        "df": int(samples.size - 1),
        "mean_difference": mean,
        "sample_std": sample_std,
        "null_value": null_value,
        "t_statistic": statistic,
        "p_value": p_value,
        "two_sided": True,
        "degenerate_conservative": degenerate,
    }


def clopper_pearson_interval(
    *,
    events: int,
    trials: int,
    confidence: float = 0.95,
) -> dict[str, float | int]:
    """Exact two-sided binomial interval, including zero-event boundaries."""
    events = int(events)
    trials = int(trials)
    confidence = _confidence(confidence)
    if trials <= 0 or not 0 <= events <= trials:
        raise ValueError("require trials > 0 and 0 <= events <= trials")
    alpha = 1.0 - confidence
    lower = 0.0 if events == 0 else float(beta.ppf(alpha / 2.0, events, trials - events + 1))
    upper = (
        1.0 if events == trials else float(beta.ppf(1.0 - alpha / 2.0, events + 1, trials - events))
    )
    return {
        "events": events,
        "trials": trials,
        "rate": events / trials,
        "confidence": confidence,
        "lower": lower,
        "upper": upper,
    }


def holm_adjust(
    p_values: Mapping[str, float],
    *,
    alpha: float = 0.05,
) -> dict[str, dict[str, float | bool]]:
    """Holm step-down adjusted p-values with monotonicity enforced."""
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between zero and one")
    if not p_values:
        raise ValueError("p_values must not be empty")
    normalized: dict[str, float] = {}
    for name, value in p_values.items():
        p_value = float(value)
        if not np.isfinite(p_value) or not 0.0 <= p_value <= 1.0:
            raise ValueError(f"invalid p-value for {name!r}: {value!r}")
        normalized[str(name)] = p_value

    ordered = sorted(normalized.items(), key=lambda item: (item[1], item[0]))
    count = len(ordered)
    running_max = 0.0
    adjusted: dict[str, float] = {}
    for rank, (name, p_value) in enumerate(ordered):
        candidate = min(1.0, (count - rank) * p_value)
        running_max = max(running_max, candidate)
        adjusted[name] = running_max
    return {
        name: {
            "raw_p": normalized[name],
            "adjusted_p": adjusted[name],
            "reject": adjusted[name] <= alpha,
        }
        for name in normalized
    }


def paired_cluster_bootstrap(
    left: Sequence[float] | np.ndarray,
    right: Sequence[float] | np.ndarray,
    *,
    strata: Sequence[Hashable],
    replicates: int,
    rng_seed: int,
    confidence: float = 0.95,
) -> dict[str, float | int]:
    """Bootstrap paired episode differences within each declared stratum."""
    left_array = np.asarray(left, dtype=float)
    right_array = np.asarray(right, dtype=float)
    if left_array.ndim != 1 or right_array.ndim != 1 or left_array.shape != right_array.shape:
        raise ValueError("left and right must be one-dimensional arrays with identical shape")
    if left_array.size == 0 or not np.all(np.isfinite(left_array - right_array)):
        raise ValueError("paired episode values must be non-empty and finite")
    if len(strata) != left_array.size:
        raise ValueError("one stratum label is required per paired episode")
    replicates = int(replicates)
    rng_seed = int(rng_seed)
    confidence = _confidence(confidence)
    if replicates <= 0:
        raise ValueError("replicates must be positive")
    if not 0 <= rng_seed <= np.iinfo(np.uint32).max:
        raise ValueError("rng_seed must fit uint32")

    indices_by_stratum: dict[Hashable, list[int]] = {}
    for index, label in enumerate(strata):
        if not isinstance(label, Hashable):
            raise ValueError("stratum labels must be hashable")
        indices_by_stratum.setdefault(label, []).append(index)
    if not indices_by_stratum:
        raise ValueError("at least one stratum is required")

    differences = left_array - right_array
    rng = np.random.default_rng(rng_seed)
    bootstrap_totals = np.zeros(replicates, dtype=float)
    cluster_count = 0
    for indices in indices_by_stratum.values():
        index_array = np.asarray(indices, dtype=int)
        selected_offsets = rng.integers(
            0,
            index_array.size,
            size=(replicates, index_array.size),
        )
        selected = index_array[selected_offsets]
        bootstrap_totals += np.sum(differences[selected], axis=1)
        cluster_count += int(index_array.size)
    bootstrap_means = bootstrap_totals / cluster_count

    alpha = 1.0 - confidence
    lower, upper = np.quantile(bootstrap_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "observed_difference": float(np.mean(differences)),
        "confidence": confidence,
        "lower": float(lower),
        "upper": float(upper),
        "replicates": replicates,
        "rng_seed": rng_seed,
        "clusters": int(left_array.size),
        "strata": len(indices_by_stratum),
    }


def validate_statistics_request(
    protocol: Mapping[str, Any],
    *,
    bootstrap_replicates: int,
    bootstrap_seed: int | None,
    smoke: bool,
) -> None:
    """Enforce the frozen table-grade replicate budget and an explicit RNG seed."""
    descriptor = str(protocol["evaluation"]["uncertainty"]["paired_difference_interval"])
    match = re.fullmatch(
        r"(\d+)_replicate_episode_cluster_bootstrap_stratified_by_cell_and_seed", descriptor
    )
    if match is None:
        raise ValueError(f"unrecognized paired bootstrap descriptor: {descriptor}")
    expected_replicates = int(match.group(1))
    bootstrap_replicates = int(bootstrap_replicates)
    if bootstrap_replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    if not smoke and bootstrap_replicates != expected_replicates:
        raise ValueError(f"table-grade bootstrap_replicates must equal {expected_replicates:_}")
    if bootstrap_seed is None:
        raise ValueError("bootstrap_seed is required and has no hidden default")
    seed = int(bootstrap_seed)
    if not 0 <= seed <= np.iinfo(np.uint32).max:
        raise ValueError("bootstrap_seed must fit uint32")
