"""Completeness and hash gate from JWCN evaluation evidence to analysis records."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dqn_mimo.experiments.jwcn_r1_analysis import (
    EvaluationAnalysisRecord,
    validate_evaluation_payloads,
)
from dqn_mimo.experiments.jwcn_r1_analysis_results import (
    build_primary_hypothesis_report,
)
from dqn_mimo.experiments.jwcn_r1_evaluation_matrix import evaluation_artifact_paths
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import EvaluationRunSpec
from dqn_mimo.experiments.provenance import sha256_bytes
from dqn_mimo.experiments.jwcn_r1_reviewer_analysis import (
    build_declared_reviewer_outputs,
)


def load_semantic_evaluation_records(
    *,
    evidence_repo_root: str | Path,
    protocol: Mapping[str, Any],
    protocol_digest: str,
    plan_id: str,
    plan_digest: str,
    runs: Sequence[EvaluationRunSpec],
    matrix_validation: Mapping[str, Any],
) -> tuple[EvaluationAnalysisRecord, ...]:
    """Require an exact complete inventory, recheck hashes, and rederive endpoints."""
    validation = _mapping(matrix_validation, "matrix_validation")
    if validation.get("complete") is not True:
        raise ValueError("evaluation matrix validation is not complete")
    expected_top = {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": str(protocol_digest),
        "plan_id": str(plan_id),
        "plan_sha256": str(plan_digest),
        "run_count": len(runs),
        "packet_count": sum(run.packet_count for run in runs),
    }
    for field, expected in expected_top.items():
        observed = validation.get(field)
        if observed != expected:
            raise ValueError(
                f"matrix_validation.{field} mismatch: expected {expected!r}, observed {observed!r}"
            )
    run_inventory = validation.get("runs")
    if not isinstance(run_inventory, list):
        raise ValueError("matrix_validation.runs must be a list")
    inventory_by_id: dict[str, Mapping[str, Any]] = {}
    for item in run_inventory:
        item = _mapping(item, "matrix_validation run")
        run_id = item.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("matrix_validation run_id must be non-empty")
        if run_id in inventory_by_id:
            raise ValueError(f"duplicate matrix-validation run_id: {run_id}")
        inventory_by_id[run_id] = item
    expected_run_ids = {run.run_id for run in runs}
    if set(inventory_by_id) != expected_run_ids:
        missing = sorted(expected_run_ids - set(inventory_by_id))
        extra = sorted(set(inventory_by_id) - expected_run_ids)
        raise ValueError(
            f"matrix-validation run inventory mismatch: missing={missing}, extra={extra}"
        )

    evidence_root = Path(evidence_repo_root).resolve()
    records: list[EvaluationAnalysisRecord] = []
    for spec in sorted(runs, key=lambda run: run.run_id):
        inventory = inventory_by_id[spec.run_id]
        hashes = _mapping(
            inventory.get("artifact_sha256"),
            f"matrix_validation[{spec.run_id}].artifact_sha256",
        )
        paths = evaluation_artifact_paths(evidence_root, protocol, spec.run_id)
        raw = _read_hash_bound_json(
            paths.raw,
            expected_digest=hashes.get("raw"),
            label=f"{spec.run_id} raw",
        )
        aggregate = _read_hash_bound_json(
            paths.aggregate,
            expected_digest=hashes.get("aggregate"),
            label=f"{spec.run_id} aggregate",
        )
        records.append(
            validate_evaluation_payloads(
                protocol=protocol,
                spec=spec,
                raw=raw,
                aggregate=aggregate,
            )
        )
    return tuple(records)


def build_analysis_report(
    records: Sequence[EvaluationAnalysisRecord],
    *,
    analysis_plan: Mapping[str, Any],
    analysis_plan_digest: str,
    protocol: Mapping[str, Any],
    protocol_digest: str,
    evaluation_plan_id: str,
    evaluation_plan_digest: str,
    matrix_validation: Mapping[str, Any],
    analysis_source_commit: str,
) -> dict[str, Any]:
    """Build one deterministic report binding statistics to the validated inventory."""
    if not records:
        raise ValueError("cannot build a JWCN analysis report without records")
    run_ids = [record.run_id for record in records]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("analysis records contain duplicate run IDs")
    episode_count = sum(len(record.episodes) for record in records)
    packet_count = sum(episode.packet_count for record in records for episode in record.episodes)
    if matrix_validation.get("run_count") not in {None, len(records)}:
        raise ValueError("analysis record count differs from matrix validation")
    if matrix_validation.get("packet_count") not in {None, packet_count}:
        raise ValueError("analysis packet count differs from matrix validation")
    validation_binding = {
        field: matrix_validation.get(field)
        for field in (
            "evaluation_source_commit",
            "training_source_commit",
            "launch_receipt_sha256",
            "matrix_binding_sha256",
            "run_manifest_inventory_sha256",
        )
        if matrix_validation.get(field) is not None
    }
    required_binding = {
        "evaluation_source_commit",
        "launch_receipt_sha256",
        "matrix_binding_sha256",
        "run_manifest_inventory_sha256",
    }
    if not required_binding.issubset(validation_binding):
        raise ValueError("matrix validation lacks immutable analysis bindings")

    primary = build_primary_hypothesis_report(
        records,
        analysis_plan=analysis_plan,
        protocol=protocol,
    )
    reviewer_outputs = build_declared_reviewer_outputs(
        records,
        analysis_plan=analysis_plan,
        protocol=protocol,
    )
    complete = bool(primary["complete"]) and all(
        output["complete"] and output["retain_all_declared_rows"] for output in reviewer_outputs
    )
    return {
        "schema_version": 1,
        "run_kind": "jwcn_r1_reviewer_analysis",
        "analysis_id": analysis_plan["analysis_id"],
        "analysis_plan_sha256": str(analysis_plan_digest),
        "analysis_source_commit": str(analysis_source_commit),
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": str(protocol_digest),
        "evaluation_plan_id": str(evaluation_plan_id),
        "evaluation_plan_sha256": str(evaluation_plan_digest),
        "matrix_validation": validation_binding,
        "run_count": len(records),
        "episode_cluster_count": episode_count,
        "packet_count": packet_count,
        "semantic_validation_complete": True,
        "primary_hypothesis_family": primary,
        "reviewer_outputs": reviewer_outputs,
        "interpretation_boundaries": list(analysis_plan.get("interpretation_boundaries", ())),
        "manual_numeric_transcription_used": False,
        "complete": complete,
    }


def _read_hash_bound_json(
    path: Path,
    *,
    expected_digest: Any,
    label: str,
) -> dict[str, Any]:
    if not isinstance(expected_digest, str) or len(expected_digest) != 64:
        raise ValueError(f"{label} has no valid expected SHA-256")
    try:
        payload = path.read_bytes()
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{label} evidence is missing: {path}") from error
    observed_digest = sha256_bytes(payload)
    if observed_digest != expected_digest:
        role = "raw" if label.endswith(" raw") else "aggregate"
        raise ValueError(
            f"{label} SHA-256 mismatch ({role} SHA-256 mismatch): "
            f"expected {expected_digest}, observed {observed_digest}"
        )
    try:
        value = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"{label} is not valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value
