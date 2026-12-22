"""Deterministic reviewer-facing tables derived from the frozen JWCN matrix."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from dqn_mimo.experiments.jwcn_r1_analysis import EvaluationAnalysisRecord
from dqn_mimo.experiments.jwcn_r1_analysis_results import (
    estimate_action_distribution,
    estimate_false_accept_interval,
    estimate_policy_endpoint,
    estimate_reset_work,
    paired_policy_contrast,
)
from dqn_mimo.experiments.jwcn_r1_training import training_variants


_FALSE_ACCEPT_EVENTS = {
    "false_accept_rate": "false_accept_count",
    "false_accept_information_rate": "false_accept_information_count",
    "false_accept_data_rate": "false_accept_data_count",
}
_MEASURED_WORK_ENDPOINTS = (
    "mean_action_cost_per_packet",
    "mean_detector_calls_per_packet",
    "mean_bp_passes_per_packet",
    "mean_bp_inner_iterations_per_packet",
    "mean_linear_solve_calls_per_packet",
    "mean_linear_solve_2n_rx_calls_per_packet",
    "mean_linear_solve_2n_tx_calls_per_packet",
    "mean_receiver_model_builds_per_packet",
    "mean_receiver_covariance_eigendecomposition_2n_rx_calls_per_packet",
    "mean_controller_inference_calls_per_packet",
    "mean_controller_dense_multiply_accumulates_per_packet",
    "mean_controller_bias_additions_per_packet",
    "mean_controller_relu_evaluations_per_packet",
    "mean_observation_assemblies_per_packet",
)


def build_declared_reviewer_outputs(
    records: Sequence[EvaluationAnalysisRecord],
    *,
    analysis_plan: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Materialize every declared reviewer row without outcome-based filtering."""
    outputs = analysis_plan.get("reviewer_outputs")
    if not isinstance(outputs, list) or not outputs:
        raise ValueError("analysis plan has no reviewer outputs")
    reports = [
        _build_one_output(
            records,
            output=_mapping(output, "reviewer output"),
            estimation=_mapping(
                analysis_plan.get("estimation", {}),
                "analysis estimation",
            ),
            protocol=protocol,
        )
        for output in outputs
    ]
    return reports


def _build_one_output(
    records: Sequence[EvaluationAnalysisRecord],
    *,
    output: Mapping[str, Any],
    estimation: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    output_id = str(output["output_id"])
    groups = {str(group) for group in output["evaluation_groups"]}
    group_records = [
        record for record in records if groups.intersection(record.spec.requested_by_groups)
    ]
    if not group_records:
        raise ValueError(f"{output_id} has no records in its declared evaluation groups")
    selectors = _declared_selectors(output, group_records)
    endpoints = tuple(str(value) for value in output.get("endpoints", ()))
    include_reset_work = output.get("report_all_recorded_packet_and_reset_counters") is True
    if include_reset_work:
        endpoints = _MEASURED_WORK_ENDPOINTS
    rows: list[dict[str, Any]] = []
    for selector in selectors:
        selector_records = [
            record for record in group_records if _matches_selector(record, selector)
        ]
        if not selector_records:
            raise ValueError(f"{output_id} has no records for {_policy_id(selector)}")
        cells = sorted(
            {_cell_key(record) for record in selector_records},
            key=_cell_sort_key,
        )
        for cell_key in cells:
            cell = _cell_from_key(cell_key)
            source_records = [
                record for record in selector_records if _cell_key(record) == cell_key
            ]
            endpoint_reports = {
                endpoint: estimate_policy_endpoint(
                    records,
                    selector=selector,
                    cell=cell,
                    endpoint=endpoint,
                    protocol=protocol,
                )
                for endpoint in endpoints
            }
            exact_bounds = {
                endpoint: estimate_false_accept_interval(
                    records,
                    selector=selector,
                    cell=cell,
                    event_count=event_count,
                    protocol=protocol,
                )
                for endpoint, event_count in _FALSE_ACCEPT_EVENTS.items()
                if endpoint in endpoints
            }
            sample = source_records[0]
            variant = training_variants(protocol)[sample.spec.variant_id]
            row: dict[str, Any] = {
                "policy_id": _policy_id(selector),
                "policy": selector,
                "cell": cell,
                "source_run_ids": sorted(record.run_id for record in source_records),
                "endpoints": endpoint_reports,
                "exact_false_accept_bounds": exact_bounds,
                "action_distribution": estimate_action_distribution(
                    records,
                    selector=selector,
                    cell=cell,
                    protocol=protocol,
                ),
                "block_layout": {
                    "coded_bits": sample.n_code,
                    "information_bits": sample.n_information,
                    "data_bits": sample.n_data,
                    "crc_bits": int(variant.crc_width),
                    "payload_fraction_of_information": (sample.n_data / sample.n_information),
                    "payload_fraction_of_coded_block": sample.n_data / sample.n_code,
                    "crc_fraction_of_information": (int(variant.crc_width) / sample.n_information),
                },
                "snr_extrapolation": (
                    sample.spec.snr_db > float(protocol["system"]["training_snr_db"]["high"])
                ),
            }
            if "held_out_load" in output:
                row["held_out_load"] = sample.spec.n_tx == int(output["held_out_load"])
            if include_reset_work:
                row["reset_work"] = estimate_reset_work(
                    records,
                    selector=selector,
                    cell=cell,
                    protocol=protocol,
                )
            rows.append(row)
    rows.sort(key=lambda row: (row["policy_id"], _cell_sort_key(_tuple_from_cell(row["cell"]))))
    _validate_declared_crc_layout(output, rows)
    paired_contrasts = _build_paired_mode_contrasts(
        records,
        group_records=group_records,
        output=output,
        selectors=selectors,
        endpoints=endpoints,
        estimation=estimation,
        protocol=protocol,
    )
    return {
        "output_id": output_id,
        "evaluation_groups": sorted(groups),
        "row_count": len(rows),
        "rows": rows,
        "paired_contrast_count": len(paired_contrasts),
        "paired_contrasts": paired_contrasts,
        "retain_all_declared_rows": output.get("retain_all_declared_rows") is True,
        "complete": True,
    }


def _build_paired_mode_contrasts(
    records: Sequence[EvaluationAnalysisRecord],
    *,
    group_records: Sequence[EvaluationAnalysisRecord],
    output: Mapping[str, Any],
    selectors: Sequence[Mapping[str, Any]],
    endpoints: Sequence[str],
    estimation: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    declared_pairs = output.get("paired_modes", ())
    if not declared_pairs:
        return []
    if (
        "bootstrap_replicates" not in estimation
        or "bootstrap_seed" not in estimation
        or "confidence" not in estimation
    ):
        raise ValueError("paired reviewer output lacks frozen bootstrap settings")
    parsed_pairs: list[tuple[str, str, str]] = []
    for descriptor in declared_pairs:
        descriptor = str(descriptor)
        match = re.fullmatch(
            r"(diagonal|colored|scalar)_minus_(diagonal|colored|scalar)", descriptor
        )
        if match is None or match.group(1) == match.group(2):
            raise ValueError(f"invalid paired receiver-mode descriptor: {descriptor!r}")
        parsed_pairs.append((descriptor, match.group(1), match.group(2)))

    contrasts: list[dict[str, Any]] = []
    for selector in selectors:
        selector_records = [
            record for record in group_records if _matches_selector(record, selector)
        ]
        bases: dict[tuple[Any, ...], set[str]] = {}
        for record in selector_records:
            spec = record.spec
            base = (
                spec.channel_model,
                float(spec.sigma2_e),
                float(spec.snr_db),
                int(spec.n_tx),
            )
            bases.setdefault(base, set()).add(spec.covariance_mode)
        for descriptor, left_mode, right_mode in parsed_pairs:
            for base in sorted(bases, key=_base_cell_sort_key):
                if not {left_mode, right_mode}.issubset(bases[base]):
                    continue
                channel, sigma2_e, snr_db, n_tx = base
                left_cell = {
                    "channel_model": channel,
                    "sigma2_e": sigma2_e,
                    "snr_db": snr_db,
                    "n_tx": n_tx,
                    "covariance_mode": left_mode,
                }
                right_cell = {**left_cell, "covariance_mode": right_mode}
                endpoint_contrasts = {
                    endpoint: paired_policy_contrast(
                        records,
                        left_selector=selector,
                        right_selector=selector,
                        cell=left_cell,
                        right_cell=right_cell,
                        endpoint=endpoint,
                        protocol=protocol,
                        bootstrap_replicates=int(estimation["bootstrap_replicates"]),
                        bootstrap_seed=int(estimation["bootstrap_seed"]),
                        confidence=float(estimation["confidence"]),
                    )
                    for endpoint in endpoints
                }
                contrasts.append(
                    {
                        "contrast_id": (
                            f"{_policy_id(selector)}_{channel}_s{sigma2_e:g}"
                            f"_snr{snr_db:g}_k{n_tx}_{descriptor}"
                        ),
                        "policy_id": _policy_id(selector),
                        "descriptor": descriptor,
                        "left_cell": left_cell,
                        "right_cell": right_cell,
                        "endpoints": endpoint_contrasts,
                        "descriptive_only": True,
                        "multiplicity_adjusted": False,
                    }
                )
    contrasts.sort(key=lambda item: item["contrast_id"])
    if not contrasts:
        raise ValueError(f"{output['output_id']} produced no declared paired-mode contrasts")
    return contrasts


def _declared_selectors(
    output: Mapping[str, Any],
    records: Sequence[EvaluationAnalysisRecord],
) -> tuple[dict[str, Any], ...]:
    if "policies" in output:
        policies = output["policies"]
        if not isinstance(policies, list) or not policies:
            raise ValueError("reviewer output policies must be non-empty")
        selectors = [_parse_policy_id(str(policy)) for policy in policies]
        reject_duplicates = True
    elif "learned_variants" in output or "fixed_mmse_variants" in output:
        selectors = [
            {"kind": "dqn", "variant": str(variant)}
            for variant in output.get("learned_variants", ())
        ]
        selectors.extend(
            {
                "kind": "fixed",
                "variant": str(variant),
                "action": 0,
            }
            for variant in output.get("fixed_mmse_variants", ())
        )
        reject_duplicates = True
    else:
        selectors = [_selector_from_record(record) for record in records]
        reject_duplicates = False
    unique = {_policy_id(selector): selector for selector in selectors}
    if reject_duplicates and len(unique) != len(selectors):
        raise ValueError("reviewer output contains duplicate policy selectors")
    return tuple(unique[key] for key in sorted(unique))


def _parse_policy_id(value: str) -> dict[str, Any]:
    if value.startswith("dqn_") and len(value) > 4:
        return {"kind": "dqn", "variant": value[4:]}
    match = re.fullmatch(r"fixed_(.+)_a([0-9]+)", value)
    if match is not None:
        return {
            "kind": "fixed",
            "variant": match.group(1),
            "action": int(match.group(2)),
        }
    raise ValueError(f"unrecognized reviewer policy ID: {value!r}")


def _selector_from_record(record: EvaluationAnalysisRecord) -> dict[str, Any]:
    if record.spec.policy_kind == "dqn":
        return {"kind": "dqn", "variant": record.spec.variant_id}
    return {
        "kind": "fixed",
        "variant": record.spec.variant_id,
        "action": int(record.spec.fixed_action),
    }


def _matches_selector(
    record: EvaluationAnalysisRecord,
    selector: Mapping[str, Any],
) -> bool:
    return (
        record.spec.policy_kind == selector["kind"]
        and record.spec.variant_id == selector["variant"]
        and record.spec.fixed_action == selector.get("action")
    )


def _policy_id(selector: Mapping[str, Any]) -> str:
    if selector["kind"] == "dqn":
        return f"dqn_{selector['variant']}"
    return f"fixed_{selector['variant']}_a{selector['action']}"


def _cell_key(record: EvaluationAnalysisRecord) -> tuple[Any, ...]:
    spec = record.spec
    return (
        spec.channel_model,
        float(spec.sigma2_e),
        float(spec.snr_db),
        int(spec.n_tx),
        spec.covariance_mode,
    )


def _tuple_from_cell(cell: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(cell["channel_model"]),
        float(cell["sigma2_e"]),
        float(cell["snr_db"]),
        int(cell["n_tx"]),
        str(cell["covariance_mode"]),
    )


def _cell_from_key(key: tuple[Any, ...]) -> dict[str, Any]:
    channel, sigma2_e, snr_db, n_tx, covariance_mode = key
    return {
        "channel_model": str(channel),
        "sigma2_e": float(sigma2_e),
        "snr_db": float(snr_db),
        "n_tx": int(n_tx),
        "covariance_mode": str(covariance_mode),
    }


def _cell_sort_key(key: tuple[Any, ...]) -> tuple[Any, ...]:
    channel, sigma2_e, snr_db, n_tx, covariance_mode = key
    channel_order = {"rayleigh": 0, "umi_nlos": 1, "umi_los": 2}
    covariance_order = {"diagonal": 0, "colored": 1, "scalar": 2}
    return (
        channel_order.get(str(channel), 99),
        float(sigma2_e),
        float(snr_db),
        int(n_tx),
        covariance_order.get(str(covariance_mode), 99),
    )


def _base_cell_sort_key(key: tuple[Any, ...]) -> tuple[Any, ...]:
    channel, sigma2_e, snr_db, n_tx = key
    channel_order = {"rayleigh": 0, "umi_nlos": 1, "umi_los": 2}
    return (
        channel_order.get(str(channel), 99),
        float(sigma2_e),
        float(snr_db),
        int(n_tx),
    )


def _validate_declared_crc_layout(
    output: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    if "crc_widths" not in output and "data_bits" not in output:
        return
    observed_crc = {int(row["block_layout"]["crc_bits"]) for row in rows}
    observed_data = {int(row["block_layout"]["data_bits"]) for row in rows}
    expected_crc = {int(value) for value in output.get("crc_widths", ())}
    expected_data = {int(value) for value in output.get("data_bits", ())}
    if observed_crc != expected_crc or observed_data != expected_data:
        raise ValueError(
            "reviewer CRC layout mismatch: "
            f"expected CRC/data {sorted(expected_crc)}/{sorted(expected_data)}, "
            f"observed {sorted(observed_crc)}/{sorted(observed_data)}"
        )


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value
