"""Select JWCN R1 paper-asset data from one complete hash-bound report."""

from __future__ import annotations

import copy
import csv
import io
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dqn_mimo.experiments.provenance import (
    sha256_bytes,
    sha256_file,
    write_bytes_exclusive,
    write_manifest_exclusive,
)


_ROW_FIELDS = (
    ("policy_ids", "policy_id"),
    ("channel_models", "channel_model"),
    ("sigma2_e", "sigma2_e"),
    ("snr_db", "snr_db"),
    ("n_tx", "n_tx"),
    ("covariance_modes", "covariance_mode"),
)
_PAIR_FIELDS = (
    ("descriptors", "descriptor"),
    ("policy_ids", "policy_id"),
    ("channel_models", "channel_model"),
    ("sigma2_e", "sigma2_e"),
    ("snr_db", "snr_db"),
    ("n_tx", "n_tx"),
)


def load_bound_analysis_report(
    repo_root: str | Path,
    *,
    protocol: Mapping[str, Any],
    analysis_plan: Mapping[str, Any],
) -> tuple[dict[str, Any], str, Path]:
    """Load the canonical analysis report after checking its detached digest."""
    root = Path(repo_root).resolve()
    report_path = (
        root
        / str(protocol["artifact_root"])
        / "paper_assets"
        / f"{analysis_plan['analysis_id']}.analysis.json"
    )
    digest_path = report_path.with_suffix(report_path.suffix + ".sha256")
    payload = report_path.read_bytes()
    tokens = digest_path.read_text(encoding="ascii").split()
    digest = sha256_bytes(payload)
    if len(tokens) < 2 or tokens[0].lower() != digest or tokens[1] != report_path.name:
        raise ValueError(
            "analysis-report digest mismatch: "
            f"expected {tokens[0].lower() if tokens else None}, observed {digest}"
        )
    try:
        report = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"invalid analysis-report JSON: {report_path}") from error
    if not isinstance(report, dict):
        raise ValueError("analysis report must be a JSON object")
    return report, digest, report_path


def build_render_bundle(
    plan: Mapping[str, Any],
    *,
    render_plan_digest: str,
    report: Mapping[str, Any],
    report_digest: str,
    render_source_commit: str,
) -> dict[str, Any]:
    """Select every frozen asset without inspecting effect direction or significance."""
    _require_digest(render_plan_digest, "render-plan")
    _require_digest(report_digest, "analysis-report")
    if not re.fullmatch(r"[0-9a-f]{40}", str(render_source_commit)):
        raise ValueError("render-source commit is invalid")
    _validate_report_gate(plan, report)
    outputs = _report_output_map(report)
    expected_output_ids = {str(item["output_id"]) for item in plan["full_reviewer_exports"]}
    if set(outputs) != expected_output_ids:
        raise ValueError(
            "analysis report reviewer-output inventory mismatch: "
            f"expected={sorted(expected_output_ids)}, observed={sorted(outputs)}"
        )

    full_exports = []
    for declaration in plan["full_reviewer_exports"]:
        output_id = str(declaration["output_id"])
        output = outputs[output_id]
        full_exports.append(
            {
                "output_id": output_id,
                "formats": list(declaration["formats"]),
                "row_count": int(output["row_count"]),
                "paired_contrast_count": int(output["paired_contrast_count"]),
                "payload": copy.deepcopy(output),
            }
        )
    main_tables = [
        _select_asset(asset, report=report, outputs=outputs) for asset in plan["main_tables"]
    ]
    main_figures = [
        _select_asset(asset, report=report, outputs=outputs) for asset in plan["main_figures"]
    ]
    return {
        "schema_version": 1,
        "run_kind": "jwcn_r1_paper_asset_selection",
        "render_id": plan["render_id"],
        "render_plan_sha256": str(render_plan_digest),
        "frozen_selector_source_commit": plan["source_commit"],
        "render_source_commit": str(render_source_commit),
        "analysis_id": report["analysis_id"],
        "analysis_plan_sha256": report["analysis_plan_sha256"],
        "analysis_report_sha256": str(report_digest),
        "protocol_id": report["protocol_id"],
        "protocol_sha256": report["protocol_sha256"],
        "evaluation_plan_id": report["evaluation_plan_id"],
        "evaluation_plan_sha256": report["evaluation_plan_sha256"],
        "full_reviewer_exports": full_exports,
        "main_tables": main_tables,
        "main_figures": main_figures,
        "outcome_dependent_row_filtering_used": False,
        "manual_numeric_transcription_used": False,
        "complete": True,
    }


def write_render_bundle(
    repo_root: str | Path,
    *,
    plan: Mapping[str, Any],
    bundle: Mapping[str, Any],
) -> tuple[Path, Path]:
    """Write one immutable, hash-inventoried paper-asset selection tree."""
    if bundle.get("complete") is not True:
        raise ValueError("cannot write an incomplete render bundle")
    if bundle.get("render_id") != plan.get("render_id"):
        raise ValueError("render bundle render_id does not match the plan")
    root = Path(repo_root).resolve()
    relative_root = Path(str(plan["output_roots"]["immutable_paper_assets"]))
    if relative_root.is_absolute():
        raise ValueError("immutable paper-asset root must be relative")
    output_root = (root / relative_root).resolve()
    try:
        output_root.relative_to(root)
    except ValueError as error:
        raise ValueError("immutable paper-asset root escapes repository") from error
    if output_root.exists():
        raise FileExistsError(output_root)
    output_root.mkdir(parents=True, exist_ok=False)

    written: list[Path] = []
    written.extend(
        _write_json_with_digest(
            output_root / "selection.bundle.json",
            bundle,
        )
    )
    for export in bundle["full_reviewer_exports"]:
        output_id = _safe_filename(export["output_id"], "reviewer output ID")
        payload = export["payload"]
        written.extend(
            _write_json_with_digest(
                output_root / "full" / f"{output_id}.json",
                payload,
            )
        )
        written.extend(
            _write_bytes_with_digest(
                output_root / "full" / f"{output_id}.csv",
                _reviewer_csv_bytes(output_id, payload),
            )
        )
    for kind, assets in (
        ("tables", bundle["main_tables"]),
        ("figures", bundle["main_figures"]),
    ):
        for asset in assets:
            asset_id = _safe_filename(asset["asset_id"], "asset ID")
            written.extend(
                _write_json_with_digest(
                    output_root / "selected" / kind / f"{asset_id}.json",
                    asset,
                )
            )

    inventory = [
        {
            "path": path.relative_to(output_root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(written)
    ]
    manifest = {
        "schema_version": 1,
        "run_kind": "jwcn_r1_paper_asset_manifest",
        "render_id": bundle["render_id"],
        "render_plan_sha256": bundle["render_plan_sha256"],
        "analysis_id": bundle["analysis_id"],
        "analysis_report_sha256": bundle["analysis_report_sha256"],
        "render_source_commit": bundle["render_source_commit"],
        "file_count": len(inventory),
        "files": inventory,
        "complete": True,
    }
    manifest_path = output_root / "artifact_manifest.json"
    write_manifest_exclusive(manifest_path, manifest)
    return output_root, manifest_path


def _write_json_with_digest(
    path: Path,
    payload: Mapping[str, Any],
) -> tuple[Path, Path]:
    digest_path = write_manifest_exclusive(path, payload)
    return path, digest_path


def _write_bytes_with_digest(path: Path, payload: bytes) -> tuple[Path, Path]:
    digest_path = path.with_suffix(path.suffix + ".sha256")
    if path.exists():
        raise FileExistsError(path)
    if digest_path.exists():
        raise FileExistsError(digest_path)
    write_bytes_exclusive(path, payload)
    digest_payload = f"{sha256_bytes(payload)}  {path.name}\n".encode("ascii")
    write_bytes_exclusive(digest_path, digest_payload)
    return path, digest_path


def _reviewer_csv_bytes(
    output_id: str,
    output: Mapping[str, Any],
) -> bytes:
    fields = (
        "record_kind",
        "output_id",
        "record_id",
        "policy_id",
        "channel_model",
        "sigma2_e",
        "snr_db",
        "n_tx",
        "covariance_mode",
        "descriptor",
        "record_json",
    )
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in output["rows"]:
        cell = row["cell"]
        writer.writerow(
            {
                "record_kind": "row",
                "output_id": output_id,
                "record_id": _row_record_id(row),
                "policy_id": row["policy_id"],
                "channel_model": cell["channel_model"],
                "sigma2_e": cell["sigma2_e"],
                "snr_db": cell["snr_db"],
                "n_tx": cell["n_tx"],
                "covariance_mode": cell["covariance_mode"],
                "descriptor": "",
                "record_json": _compact_json(row),
            }
        )
    for contrast in output["paired_contrasts"]:
        cell = contrast["left_cell"]
        writer.writerow(
            {
                "record_kind": "paired_contrast",
                "output_id": output_id,
                "record_id": contrast["contrast_id"],
                "policy_id": contrast["policy_id"],
                "channel_model": cell["channel_model"],
                "sigma2_e": cell["sigma2_e"],
                "snr_db": cell["snr_db"],
                "n_tx": cell["n_tx"],
                "covariance_mode": cell["covariance_mode"],
                "descriptor": contrast["descriptor"],
                "record_json": _compact_json(contrast),
            }
        )
    return buffer.getvalue().encode("utf-8")


def _row_record_id(row: Mapping[str, Any]) -> str:
    cell = row["cell"]
    return (
        f"{row['policy_id']}:{cell['channel_model']}:s{cell['sigma2_e']:g}:"
        f"snr{cell['snr_db']:g}:k{cell['n_tx']}:{cell['covariance_mode']}"
    )


def _compact_json(value: Mapping[str, Any]) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def _safe_filename(value: Any, label: str) -> str:
    normalized = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", normalized):
        raise ValueError(f"{label} is not filename-safe: {normalized!r}")
    return normalized


def _validate_report_gate(
    plan: Mapping[str, Any],
    report: Mapping[str, Any],
) -> None:
    expected = {
        "schema_version": 1,
        "run_kind": "jwcn_r1_reviewer_analysis",
        "analysis_id": plan["analysis_id"],
        "analysis_plan_sha256": plan["analysis_plan_sha256"],
        "protocol_id": plan["protocol_id"],
        "protocol_sha256": plan["protocol_sha256"],
        "evaluation_plan_id": plan["evaluation_plan_id"],
        "evaluation_plan_sha256": plan["evaluation_plan_sha256"],
    }
    for field, value in expected.items():
        if report.get(field) != value:
            raise ValueError(
                f"analysis report {field} mismatch: "
                f"expected {value!r}, observed {report.get(field)!r}"
            )
    if report.get("complete") is not True:
        raise ValueError("rendering requires a complete analysis report")
    if report.get("semantic_validation_complete") is not True:
        raise ValueError("analysis report has not completed semantic validation")
    if report.get("manual_numeric_transcription_used") is not False:
        raise ValueError("analysis report permits or used manual numeric transcription")
    primary = report.get("primary_hypothesis_family")
    if not isinstance(primary, Mapping) or primary.get("complete") is not True:
        raise ValueError("analysis report primary family is incomplete")
    hypotheses = primary.get("hypotheses")
    if not isinstance(hypotheses, list) or primary.get("hypothesis_count") != len(hypotheses):
        raise ValueError("analysis report primary hypothesis count mismatch")


def _report_output_map(
    report: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    raw_outputs = report.get("reviewer_outputs")
    if not isinstance(raw_outputs, list) or not raw_outputs:
        raise ValueError("analysis report reviewer_outputs must be non-empty")
    outputs: dict[str, Mapping[str, Any]] = {}
    for raw_output in raw_outputs:
        if not isinstance(raw_output, Mapping):
            raise ValueError("analysis report reviewer output must be an object")
        output_id = raw_output.get("output_id")
        if not isinstance(output_id, str) or not output_id or output_id in outputs:
            raise ValueError("analysis report reviewer output IDs must be unique")
        if (
            raw_output.get("complete") is not True
            or raw_output.get("retain_all_declared_rows") is not True
        ):
            raise ValueError(f"{output_id} is not a complete retained reviewer output")
        rows = raw_output.get("rows")
        contrasts = raw_output.get("paired_contrasts")
        if not isinstance(rows, list) or raw_output.get("row_count") != len(rows):
            raise ValueError(f"{output_id} row count mismatch")
        if not isinstance(contrasts, list) or raw_output.get("paired_contrast_count") != len(
            contrasts
        ):
            raise ValueError(f"{output_id} paired-contrast count mismatch")
        outputs[output_id] = raw_output
    return outputs


def _select_asset(
    asset: Mapping[str, Any],
    *,
    report: Mapping[str, Any],
    outputs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    asset_id = str(asset["asset_id"])
    base = {
        "asset_id": asset_id,
        "source": asset.get("source"),
        "source_output_id": asset.get("source_output_id"),
        "endpoints": list(asset.get("endpoints", ())),
    }
    if asset.get("source") == "primary_hypothesis_family":
        primary = report["primary_hypothesis_family"]
        rows = copy.deepcopy(primary["hypotheses"])
        expected = int(primary["hypothesis_count"])
        if len(rows) != expected or asset.get("retain_all_hypotheses") is not True:
            raise ValueError(f"{asset_id} does not retain the full primary family")
        return {**base, "selected_count": len(rows), "rows": rows}

    output_id = str(asset["source_output_id"])
    output = outputs[output_id]
    if "row_selector" in asset:
        selector = asset["row_selector"]
        rows = [_project_row(row, asset) for row in output["rows"] if _row_matches(row, selector)]
        expected = math.prod(len(selector[field]) for field, _ in _ROW_FIELDS)
        _require_selection_count(rows, expected, asset_id, paired=False)
        return {
            **base,
            "selector": copy.deepcopy(selector),
            "selected_count": len(rows),
            "rows": rows,
        }

    selector = asset["paired_contrast_selector"]
    contrasts = [
        _project_contrast(contrast, asset)
        for contrast in output["paired_contrasts"]
        if _pair_matches(contrast, selector)
    ]
    expected = math.prod(len(selector[field]) for field, _ in _PAIR_FIELDS)
    _require_selection_count(contrasts, expected, asset_id, paired=True)
    return {
        **base,
        "selector": copy.deepcopy(selector),
        "selected_count": len(contrasts),
        "paired_contrasts": contrasts,
    }


def _row_matches(row: Mapping[str, Any], selector: Mapping[str, Any]) -> bool:
    cell = row.get("cell")
    if not isinstance(cell, Mapping):
        raise ValueError("reviewer row has no cell object")
    return all(
        _equivalent(
            row.get(field) if field == "policy_id" else cell.get(field),
            selector[selector_field],
        )
        for selector_field, field in _ROW_FIELDS
    )


def _pair_matches(
    contrast: Mapping[str, Any],
    selector: Mapping[str, Any],
) -> bool:
    cell = contrast.get("left_cell")
    if not isinstance(cell, Mapping):
        raise ValueError("paired contrast has no left_cell object")
    return all(
        _equivalent(
            contrast.get(field) if field in {"descriptor", "policy_id"} else cell.get(field),
            selector[selector_field],
        )
        for selector_field, field in _PAIR_FIELDS
    )


def _equivalent(observed: Any, candidates: Any) -> bool:
    if not isinstance(candidates, list):
        raise ValueError("render selector values must be lists")
    if isinstance(observed, (int, float)) and not isinstance(observed, bool):
        return any(
            isinstance(candidate, (int, float))
            and not isinstance(candidate, bool)
            and float(observed) == float(candidate)
            for candidate in candidates
        )
    return observed in candidates


def _project_row(row: Mapping[str, Any], asset: Mapping[str, Any]) -> dict[str, Any]:
    projected = copy.deepcopy(dict(row))
    projected["endpoints"] = _selected_endpoints(row, asset)
    if asset.get("include_block_layout") is True and not isinstance(
        row.get("block_layout"), Mapping
    ):
        raise ValueError(f"{asset['asset_id']} selected row lacks block_layout")
    if asset.get("include_exact_false_accept_bounds") is True and not isinstance(
        row.get("exact_false_accept_bounds"), Mapping
    ):
        raise ValueError(f"{asset['asset_id']} selected row lacks exact_false_accept_bounds")
    reset_fields = asset.get("reset_fields")
    if reset_fields is not None:
        reset_work = row.get("reset_work")
        work_fields = reset_work.get("fields") if isinstance(reset_work, Mapping) else None
        if not isinstance(work_fields, Mapping) or set(reset_fields) - set(work_fields):
            raise ValueError(f"{asset['asset_id']} selected row lacks reset work")
        projected_reset_work = copy.deepcopy(dict(reset_work))
        projected_reset_work["fields"] = {
            field: copy.deepcopy(work_fields[field]) for field in reset_fields
        }
        projected["reset_work"] = projected_reset_work
    return projected


def _project_contrast(
    contrast: Mapping[str, Any],
    asset: Mapping[str, Any],
) -> dict[str, Any]:
    if contrast.get("descriptive_only") is not True:
        raise ValueError(f"{asset['asset_id']} receiver contrast is not descriptive")
    if contrast.get("multiplicity_adjusted") is not False:
        raise ValueError(f"{asset['asset_id']} receiver contrast has significance framing")
    projected = copy.deepcopy(dict(contrast))
    projected["endpoints"] = _selected_endpoints(contrast, asset)
    return projected


def _selected_endpoints(
    record: Mapping[str, Any],
    asset: Mapping[str, Any],
) -> dict[str, Any]:
    available = record.get("endpoints")
    if not isinstance(available, Mapping):
        raise ValueError(f"{asset['asset_id']} selected record has no endpoints")
    names = [str(endpoint) for endpoint in asset["endpoints"]]
    missing = set(names) - set(available)
    if missing:
        raise ValueError(f"{asset['asset_id']} selected record lacks endpoints: {sorted(missing)}")
    return {name: copy.deepcopy(available[name]) for name in names}


def _require_selection_count(
    records: list[dict[str, Any]],
    expected: int,
    asset_id: str,
    *,
    paired: bool,
) -> None:
    if len(records) != expected:
        kind = "paired contrast" if paired else "row"
        raise ValueError(
            f"{asset_id} selected {kind} count mismatch: "
            f"expected {expected}, observed {len(records)}"
        )
    signatures = [
        (
            record.get("contrast_id")
            if paired
            else (
                record.get("policy_id"),
                tuple(sorted(record.get("cell", {}).items())),
            )
        )
        for record in records
    ]
    if len(signatures) != len(set(signatures)):
        raise ValueError(f"{asset_id} contains duplicate selected records")


def _require_digest(value: str, label: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{64}", str(value)):
        raise ValueError(f"{label} SHA-256 is invalid")
