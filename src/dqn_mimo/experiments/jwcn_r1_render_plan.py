"""Frozen, outcome-independent render contract for JWCN R1 paper assets."""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from dqn_mimo.experiments.jwcn_r1_evaluation_plan import EvaluationRunSpec
from dqn_mimo.experiments.provenance import sha256_bytes


RENDER_PLAN_RELATIVE_PATH = Path("configs/jwcn_r1/render_plan.json")
RENDER_PLAN_DIGEST_RELATIVE_PATH = Path("configs/jwcn_r1/render_plan.sha256")

_REQUIRED_INPUT_GATE = {
    "complete_analysis_report_required": True,
    "semantic_validation_complete_required": True,
    "manual_numeric_transcription_used_must_be": False,
    "analysis_report_sha256_required": True,
}
_ROW_SELECTOR_FIELDS = {
    "policy_ids",
    "channel_models",
    "sigma2_e",
    "snr_db",
    "n_tx",
    "covariance_modes",
}
_PAIRED_SELECTOR_FIELDS = {
    "descriptors",
    "policy_ids",
    "channel_models",
    "sigma2_e",
    "snr_db",
    "n_tx",
}
_CELL_FIELDS = (
    "channel_models",
    "sigma2_e",
    "snr_db",
    "n_tx",
    "covariance_modes",
)
_RESET_WORK_FIELDS = {
    "condition_number_svd_calls",
    "condition_number_svd_rows",
    "condition_number_svd_columns",
    "pilot_residual_evaluations",
    "pilot_length_symbols",
    "pilot_receiver_model_builds",
    "pilot_covariance_eigendecomposition_2n_rx_calls",
    "initial_observation_assemblies",
}


def load_render_plan(
    repo_root: str | Path,
    *,
    protocol: Mapping[str, Any],
    protocol_digest: str,
    evaluation_plan: Mapping[str, Any],
    evaluation_plan_digest: str,
    analysis_plan: Mapping[str, Any],
    analysis_plan_digest: str,
    runs: Sequence[EvaluationRunSpec],
) -> tuple[dict[str, Any], str]:
    """Load and semantically validate the detached-hash-bound render plan."""
    root = Path(repo_root).resolve()
    plan_path = root / RENDER_PLAN_RELATIVE_PATH
    digest_path = root / RENDER_PLAN_DIGEST_RELATIVE_PATH
    payload = plan_path.read_bytes()
    tokens = digest_path.read_text(encoding="ascii").split()
    digest = sha256_bytes(payload)
    if len(tokens) < 2 or tokens[0].lower() != digest or tokens[1] != plan_path.name:
        raise ValueError(
            "render-plan digest mismatch: "
            f"expected {tokens[0].lower() if tokens else None}, observed {digest}"
        )
    try:
        plan = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"invalid render-plan JSON: {plan_path}") from error
    if not isinstance(plan, dict):
        raise ValueError("render plan must be a JSON object")
    _validate_render_plan(
        plan,
        protocol=protocol,
        protocol_digest=protocol_digest,
        evaluation_plan=evaluation_plan,
        evaluation_plan_digest=evaluation_plan_digest,
        analysis_plan=analysis_plan,
        analysis_plan_digest=analysis_plan_digest,
        runs=runs,
    )
    return plan, digest


def _validate_render_plan(
    plan: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    protocol_digest: str,
    evaluation_plan: Mapping[str, Any],
    evaluation_plan_digest: str,
    analysis_plan: Mapping[str, Any],
    analysis_plan_digest: str,
    runs: Sequence[EvaluationRunSpec],
) -> None:
    expected = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": str(protocol_digest),
        "evaluation_plan_id": evaluation_plan["plan_id"],
        "evaluation_plan_sha256": str(evaluation_plan_digest),
        "analysis_id": analysis_plan["analysis_id"],
        "analysis_plan_sha256": str(analysis_plan_digest),
    }
    for field, value in expected.items():
        _require_equal(plan.get(field), value, f"render_plan.{field}")

    render_id = plan.get("render_id")
    if not isinstance(render_id, str) or not render_id:
        raise ValueError("render_plan.render_id must be non-empty")
    if not re.fullmatch(r"[0-9a-f]{40}", str(plan.get("source_commit", ""))):
        raise ValueError("render_plan.source_commit must be a full Git commit")

    input_gate = _require_mapping(plan.get("input_gate"), "render_plan.input_gate")
    _require_equal(dict(input_gate), _REQUIRED_INPUT_GATE, "render_plan.input_gate")
    _validate_output_roots(
        plan.get("output_roots"),
        artifact_root=str(protocol["artifact_root"]),
        render_id=render_id,
    )

    reviewer_outputs = _reviewer_output_map(analysis_plan)
    _validate_full_exports(plan.get("full_reviewer_exports"), reviewer_outputs)
    _validate_assets(
        plan.get("main_tables"),
        label="main_tables",
        reviewer_outputs=reviewer_outputs,
        analysis_plan=analysis_plan,
        runs=runs,
    )
    _validate_assets(
        plan.get("main_figures"),
        label="main_figures",
        reviewer_outputs=reviewer_outputs,
        analysis_plan=analysis_plan,
        runs=runs,
    )
    _validate_formatting(plan.get("formatting"))

    boundaries = plan.get("interpretation_boundaries")
    if (
        not isinstance(boundaries, list)
        or not boundaries
        or any(not isinstance(item, str) or not item for item in boundaries)
    ):
        raise ValueError("render_plan.interpretation_boundaries must be non-empty strings")


def _validate_output_roots(
    raw_roots: Any,
    *,
    artifact_root: str,
    render_id: str,
) -> None:
    roots = _require_mapping(raw_roots, "render_plan.output_roots")
    expected = {
        "immutable_paper_assets": f"{artifact_root}/paper_assets/{render_id}",
        "manuscript_tables": "paper/generated/jwcn_r1",
        "manuscript_figures": "paper/figures",
    }
    if set(roots) != set(expected):
        raise ValueError("render_plan.output_roots has unsupported fields")
    for name, value in roots.items():
        if not _is_safe_relative_path(value):
            raise ValueError(f"render_plan.output_roots.{name} must be a safe relative path")
        _require_equal(value, expected[name], f"render_plan.output_roots.{name}")


def _is_safe_relative_path(value: Any) -> bool:
    if not isinstance(value, str) or not value or chr(92) in value:
        return False
    posix = PurePosixPath(value)
    windows = PureWindowsPath(value)
    return (
        not posix.is_absolute()
        and not windows.is_absolute()
        and ".." not in posix.parts
        and "." not in posix.parts
    )


def _reviewer_output_map(
    analysis_plan: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    outputs = analysis_plan.get("reviewer_outputs")
    if not isinstance(outputs, list) or not outputs:
        raise ValueError("analysis_plan.reviewer_outputs must be non-empty")
    mapped: dict[str, Mapping[str, Any]] = {}
    for raw_output in outputs:
        output = _require_mapping(raw_output, "analysis_plan.reviewer_outputs[]")
        output_id = output.get("output_id")
        if not isinstance(output_id, str) or not output_id or output_id in mapped:
            raise ValueError("analysis_plan reviewer output IDs must be unique")
        mapped[output_id] = output
    return mapped


def _validate_full_exports(
    raw_exports: Any,
    reviewer_outputs: Mapping[str, Mapping[str, Any]],
) -> None:
    if not isinstance(raw_exports, list) or not raw_exports:
        raise ValueError("render_plan.full_reviewer_exports must be non-empty")
    seen: set[str] = set()
    for raw_export in raw_exports:
        export = _require_mapping(raw_export, "render_plan.full_reviewer_exports[]")
        output_id = export.get("output_id")
        if not isinstance(output_id, str) or output_id not in reviewer_outputs:
            raise ValueError(f"unknown full reviewer export: {output_id!r}")
        if output_id in seen:
            raise ValueError(f"duplicate full reviewer export: {output_id}")
        seen.add(output_id)
        if export.get("formats") != ["canonical_json", "csv"]:
            raise ValueError(f"{output_id} must retain canonical_json and csv")
        _require_equal(export.get("retain_all_rows"), True, f"{output_id}.retain_all_rows")
        if reviewer_outputs[output_id].get("paired_modes"):
            _require_equal(
                export.get("retain_all_paired_contrasts"),
                True,
                f"{output_id}.retain_all_paired_contrasts",
            )
    _require_equal(
        seen,
        set(reviewer_outputs),
        "render_plan.full_reviewer_exports output IDs",
    )


def _validate_assets(
    raw_assets: Any,
    *,
    label: str,
    reviewer_outputs: Mapping[str, Mapping[str, Any]],
    analysis_plan: Mapping[str, Any],
    runs: Sequence[EvaluationRunSpec],
) -> None:
    if not isinstance(raw_assets, list) or not raw_assets:
        raise ValueError(f"render_plan.{label} must be non-empty")
    seen: set[str] = set()
    for raw_asset in raw_assets:
        asset = _require_mapping(raw_asset, f"render_plan.{label}[]")
        asset_id = asset.get("asset_id")
        if not isinstance(asset_id, str) or not asset_id or asset_id in seen:
            raise ValueError(f"render_plan.{label} asset IDs must be non-empty and unique")
        seen.add(asset_id)
        if asset.get("source") == "primary_hypothesis_family":
            _require_equal(
                asset.get("retain_all_hypotheses"),
                True,
                f"{asset_id}.retain_all_hypotheses",
            )
            if "row_selector" in asset or "paired_contrast_selector" in asset:
                raise ValueError(f"{asset_id} primary family must not be filtered")
            continue

        output_id = asset.get("source_output_id")
        if not isinstance(output_id, str) or output_id not in reviewer_outputs:
            raise ValueError(f"{asset_id} has unknown source_output_id: {output_id!r}")
        output = reviewer_outputs[output_id]
        _validate_asset_endpoints(asset, output, analysis_plan)
        has_rows = "row_selector" in asset
        has_pairs = "paired_contrast_selector" in asset
        if has_rows == has_pairs:
            raise ValueError(f"{asset_id} must declare exactly one selector")
        if has_rows:
            selector = _require_mapping(asset["row_selector"], f"{asset_id}.row_selector")
            _validate_row_selector(
                selector,
                asset_id=asset_id,
                output=output,
                runs=runs,
            )
            _require_equal(
                asset.get("retain_every_selected_row"),
                True,
                f"{asset_id}.retain_every_selected_row",
            )
        else:
            selector = _require_mapping(
                asset["paired_contrast_selector"],
                f"{asset_id}.paired_contrast_selector",
            )
            _validate_paired_selector(
                selector,
                asset_id=asset_id,
                output=output,
                runs=runs,
            )
            _require_equal(
                asset.get("retain_every_selected_contrast"),
                True,
                f"{asset_id}.retain_every_selected_contrast",
            )


def _validate_asset_endpoints(
    asset: Mapping[str, Any],
    output: Mapping[str, Any],
    analysis_plan: Mapping[str, Any],
) -> None:
    endpoints = asset.get("endpoints")
    if not isinstance(endpoints, list) or not endpoints or len(endpoints) != len(set(endpoints)):
        raise ValueError(f"{asset.get('asset_id')} endpoints must be non-empty and unique")
    declared = output.get("endpoints")
    allowed = (
        {str(value) for value in declared}
        if isinstance(declared, list)
        else {str(value) for value in analysis_plan["episode_endpoints"]}
    )
    unknown = set(str(value) for value in endpoints) - allowed
    if unknown:
        raise ValueError(f"{asset.get('asset_id')} has undeclared endpoints: {sorted(unknown)}")
    reset_fields = asset.get("reset_fields")
    if reset_fields is not None:
        if (
            not isinstance(reset_fields, list)
            or not reset_fields
            or set(reset_fields) - _RESET_WORK_FIELDS
        ):
            raise ValueError(f"{asset.get('asset_id')} has invalid reset_fields")


def _validate_row_selector(
    selector: Mapping[str, Any],
    *,
    asset_id: str,
    output: Mapping[str, Any],
    runs: Sequence[EvaluationRunSpec],
) -> None:
    unsupported = set(selector) - _ROW_SELECTOR_FIELDS
    if unsupported:
        raise ValueError(f"{asset_id} has unsupported selector fields: {sorted(unsupported)}")
    missing = _ROW_SELECTOR_FIELDS - set(selector)
    if missing:
        raise ValueError(f"{asset_id} is missing selector fields: {sorted(missing)}")
    values = {
        field: _unique_nonempty_list(selector[field], f"{asset_id}.{field}")
        for field in _CELL_FIELDS
    }
    policies = _unique_nonempty_list(selector["policy_ids"], f"{asset_id}.policy_ids")
    available = _available_signatures(output, runs)
    for policy_id, channel, sigma2_e, snr_db, n_tx, covariance_mode in itertools.product(
        policies,
        values["channel_models"],
        values["sigma2_e"],
        values["snr_db"],
        values["n_tx"],
        values["covariance_modes"],
    ):
        signature = (
            str(policy_id),
            str(channel),
            float(sigma2_e),
            float(snr_db),
            int(n_tx),
            str(covariance_mode),
        )
        if signature not in available:
            raise ValueError(f"{asset_id} selector has no frozen run: {signature!r}")


def _validate_paired_selector(
    selector: Mapping[str, Any],
    *,
    asset_id: str,
    output: Mapping[str, Any],
    runs: Sequence[EvaluationRunSpec],
) -> None:
    unsupported = set(selector) - _PAIRED_SELECTOR_FIELDS
    if unsupported:
        raise ValueError(f"{asset_id} has unsupported selector fields: {sorted(unsupported)}")
    missing = _PAIRED_SELECTOR_FIELDS - set(selector)
    if missing:
        raise ValueError(f"{asset_id} is missing selector fields: {sorted(missing)}")
    descriptors = _unique_nonempty_list(selector["descriptors"], f"{asset_id}.descriptors")
    declared_modes = output.get("paired_modes")
    if not isinstance(declared_modes, list) or set(descriptors) - set(declared_modes):
        raise ValueError(f"{asset_id} has undeclared paired descriptors")
    policies = _unique_nonempty_list(selector["policy_ids"], f"{asset_id}.policy_ids")
    channels = _unique_nonempty_list(selector["channel_models"], f"{asset_id}.channel_models")
    sigmas = _unique_nonempty_list(selector["sigma2_e"], f"{asset_id}.sigma2_e")
    snrs = _unique_nonempty_list(selector["snr_db"], f"{asset_id}.snr_db")
    loads = _unique_nonempty_list(selector["n_tx"], f"{asset_id}.n_tx")
    available = _available_signatures(output, runs)
    for descriptor, policy_id, channel, sigma2_e, snr_db, n_tx in itertools.product(
        descriptors,
        policies,
        channels,
        sigmas,
        snrs,
        loads,
    ):
        match = re.fullmatch(r"([^_]+)_minus_([^_]+)", str(descriptor))
        if match is None:
            raise ValueError(f"{asset_id} has invalid paired descriptor: {descriptor!r}")
        for covariance_mode in match.groups():
            signature = (
                str(policy_id),
                str(channel),
                float(sigma2_e),
                float(snr_db),
                int(n_tx),
                covariance_mode,
            )
            if signature not in available:
                raise ValueError(f"{asset_id} paired selector has no frozen run: {signature!r}")


def _available_signatures(
    output: Mapping[str, Any],
    runs: Sequence[EvaluationRunSpec],
) -> set[tuple[Any, ...]]:
    groups = output.get("evaluation_groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"{output.get('output_id')} has no evaluation_groups")
    group_ids = set(str(group) for group in groups)
    return {
        (
            _policy_id(run),
            run.channel_model,
            float(run.sigma2_e),
            float(run.snr_db),
            int(run.n_tx),
            run.covariance_mode,
        )
        for run in runs
        if group_ids.intersection(run.requested_by_groups)
    }


def _policy_id(run: EvaluationRunSpec) -> str:
    if run.policy_kind == "dqn":
        return f"dqn_{run.variant_id}"
    return f"fixed_{run.variant_id}_a{run.fixed_action}"


def _validate_formatting(raw_formatting: Any) -> None:
    formatting = _require_mapping(raw_formatting, "render_plan.formatting")
    required = {
        "bold_or_shade_winner": False,
        "outcome_dependent_row_filtering_allowed": False,
        "manual_numeric_transcription_allowed": False,
    }
    for field, value in required.items():
        _require_equal(formatting.get(field), value, f"render_plan.formatting.{field}")


def _unique_nonempty_list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty list")
    normalized = [json.dumps(item, sort_keys=True) for item in value]
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{label} contains duplicates")
    return value


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _require_equal(observed: Any, expected: Any, label: str) -> None:
    if observed != expected:
        raise ValueError(f"{label} mismatch: expected {expected!r}, observed {observed!r}")
