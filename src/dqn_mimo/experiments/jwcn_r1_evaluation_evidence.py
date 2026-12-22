"""Completeness and provenance validation for JWCN R1 evaluation evidence."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from dqn_mimo.experiments.jwcn_r1_evaluation_matrix import (
    _recorded_absolute_path,
    build_matrix_binding,
    discover_training_models,
    evaluation_artifact_paths,
    validate_completed_evaluation,
)
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import EvaluationRunSpec
from dqn_mimo.experiments.provenance import (
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)


def load_evaluation_launch_receipt(
    repo_root: str | Path,
    *,
    protocol: Mapping[str, Any],
    protocol_digest: str,
    plan: Mapping[str, Any],
    plan_digest: str,
    runs: Sequence[EvaluationRunSpec],
) -> tuple[dict[str, Any], str]:
    """Load and semantically validate the immutable evaluation launch receipt."""
    root = Path(repo_root).resolve()
    manifest_root = (root / str(protocol["artifact_root"]) / "manifests").resolve()
    try:
        manifest_root.relative_to(root)
    except ValueError as error:
        raise ValueError("launch receipt path escapes repository root") from error
    receipt_path = manifest_root / f"{plan['plan_id']}.evaluation-launch.json"
    digest_path = receipt_path.with_suffix(receipt_path.suffix + ".sha256")
    if not receipt_path.is_file() or not digest_path.is_file():
        raise FileNotFoundError("evaluation launch receipt or detached digest is missing")

    receipt_digest = sha256_file(receipt_path)
    digest_tokens = digest_path.read_text(encoding="ascii").split()
    if (
        len(digest_tokens) < 2
        or digest_tokens[0].lower() != receipt_digest
        or digest_tokens[1] != receipt_path.name
    ):
        raise ValueError("evaluation launch receipt detached SHA-256 mismatch")
    receipt = _read_json_object(receipt_path, label="evaluation launch receipt")

    expected = {
        "schema_version": 1,
        "run_kind": "evaluation_launch_receipt",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": str(protocol_digest),
        "plan_id": plan["plan_id"],
        "plan_sha256": str(plan_digest),
        "source_clean": True,
    }
    for field, value in expected.items():
        _require_equal(receipt.get(field), value, f"receipt.{field}")

    evaluation_source_commit = receipt.get("evaluation_source_commit")
    if not isinstance(evaluation_source_commit, str) or re.fullmatch(
        r"[0-9a-f]{40}", evaluation_source_commit
    ) is None:
        raise ValueError("receipt.evaluation_source_commit must be a lowercase 40-hex commit")

    bundle = _require_object(receipt.get("source_bundle"), "receipt.source_bundle")
    bundle_sha256 = bundle.get("sha256")
    if not isinstance(bundle_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", bundle_sha256) is None:
        raise ValueError("receipt.source_bundle.sha256 must be lowercase 64-hex")
    if int(bundle.get("bytes", 0)) <= 0:
        raise ValueError("receipt.source_bundle.bytes must be positive")
    _require_equal(bundle.get("complete_history"), True, "receipt.source_bundle.complete_history")
    if not isinstance(bundle.get("ref"), str) or not str(bundle["ref"]).startswith("refs/heads/"):
        raise ValueError("receipt.source_bundle.ref must name a branch ref")

    recorded = _require_object(receipt.get("recorded_paths"), "receipt.recorded_paths")
    source_path = _recorded_absolute_path(
        recorded.get("source_repo_root"),
        default=root,
        label="receipt.recorded_paths.source_repo_root",
    )
    staging_path = _recorded_absolute_path(
        recorded.get("staging_repo_root"),
        default=root,
        label="receipt.recorded_paths.staging_repo_root",
    )
    if source_path == staging_path:
        raise ValueError("receipt source and staging roots must be distinct")

    run_by_id = {run.run_id: run for run in runs}
    if len(run_by_id) != len(runs):
        raise ValueError("expanded evaluation run IDs are not unique")
    full_packet_count = sum(run.packet_count for run in runs)
    benchmark = _require_object(receipt.get("benchmark"), "receipt.benchmark")
    benchmark_id = benchmark.get("run_id")
    if benchmark_id not in run_by_id:
        raise ValueError("receipt benchmark run is absent from the frozen plan")
    _require_equal(
        benchmark.get("packets"),
        run_by_id[str(benchmark_id)].packet_count,
        "receipt.benchmark.packets",
    )
    _require_equal(
        benchmark.get("validated_complete"),
        True,
        "receipt.benchmark.validated_complete",
    )
    benchmark_manifest_digest = benchmark.get("manifest_sha256")
    if not isinstance(benchmark_manifest_digest, str) or re.fullmatch(
        r"[0-9a-f]{64}", benchmark_manifest_digest
    ) is None:
        raise ValueError("receipt.benchmark.manifest_sha256 must be lowercase 64-hex")

    launch = _require_object(receipt.get("matrix_launch"), "receipt.matrix_launch")
    _require_equal(launch.get("full_run_count"), len(runs), "receipt.matrix_launch.full_run_count")
    _require_equal(
        launch.get("full_packet_count"),
        full_packet_count,
        "receipt.matrix_launch.full_packet_count",
    )
    completed_before = int(launch.get("validated_complete_before_launch", -1))
    pending_before = int(launch.get("pending_before_launch", -1))
    if completed_before < 0 or pending_before < 0 or completed_before + pending_before != len(runs):
        raise ValueError("receipt pre-launch complete/pending counts do not cover the frozen matrix")
    max_workers = int(launch.get("max_workers", 0))
    if not 1 <= max_workers <= 64:
        raise ValueError("receipt.matrix_launch.max_workers must be in [1, 64]")
    host = _require_object(receipt.get("execution_host"), "receipt.execution_host")
    python_executable = host.get("python_executable")
    if not isinstance(python_executable, str) or not python_executable:
        raise ValueError("receipt.execution_host.python_executable must be non-empty")
    expected_command = [
        python_executable,
        "scripts/launch_jwcn_r1_evaluation.py",
        "--evidence-repo-root",
        staging_path,
        "--max-workers",
        str(max_workers),
    ]
    _require_equal(launch.get("command"), expected_command, "receipt.matrix_launch.command")
    return receipt, receipt_digest


def validate_evaluation_matrix(
    *,
    repo_root: str | Path,
    evidence_repo_root: str | Path,
    protocol: Mapping[str, Any],
    protocol_digest: str,
    plan: Mapping[str, Any],
    plan_digest: str,
    runs: Sequence[EvaluationRunSpec],
) -> dict[str, Any]:
    """Validate the launch authority, matrix binding, and every planned run."""
    source_root = Path(repo_root).resolve()
    evidence_root = Path(evidence_repo_root).resolve()
    receipt, receipt_digest = load_evaluation_launch_receipt(
        source_root,
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan=plan,
        plan_digest=plan_digest,
        runs=runs,
    )
    evaluation_source_commit = str(receipt["evaluation_source_commit"])
    model_index = discover_training_models(
        source_root,
        protocol,
        runs,
        training_source_commit=str(plan["training_source_commit"]),
    )
    expected_binding = build_matrix_binding(
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan=plan,
        plan_digest=plan_digest,
        evaluation_source_commit=evaluation_source_commit,
        runs=runs,
        model_index=model_index,
    )
    binding_path, binding_digest = _validate_matrix_binding(
        evidence_root,
        protocol=protocol,
        plan_id=str(plan["plan_id"]),
        expected=expected_binding,
    )
    recorded = _require_object(receipt.get("recorded_paths"), "receipt.recorded_paths")
    recorded_source = str(recorded["source_repo_root"])
    recorded_staging = str(recorded["staging_repo_root"])

    run_reports: list[dict[str, Any]] = []
    for spec in runs:
        manifest = validate_completed_evaluation(
            repo_root=source_root,
            evidence_repo_root=evidence_root,
            recorded_source_repo_root=recorded_source,
            recorded_staging_repo_root=recorded_staging,
            protocol=protocol,
            protocol_digest=protocol_digest,
            plan_id=str(plan["plan_id"]),
            plan_digest=plan_digest,
            evaluation_source_commit=evaluation_source_commit,
            spec=spec,
            model_index=model_index,
        )
        artifact_hashes = manifest.get("sha256")
        if not isinstance(artifact_hashes, dict):
            raise ValueError(f"validated manifest has no SHA-256 map: {spec.run_id}")
        run_reports.append(
            {
                "run_id": spec.run_id,
                "policy_kind": spec.policy_kind,
                "variant_id": spec.variant_id,
                "fixed_action": spec.fixed_action,
                "training_seed": spec.training_seed,
                "evaluation_seed": spec.evaluation_seed,
                "channel_model": spec.channel_model,
                "sigma2_e": spec.sigma2_e,
                "snr_db": spec.snr_db,
                "n_tx": spec.n_tx,
                "covariance_mode": spec.covariance_mode,
                "packet_count": spec.packet_count,
                "requested_by_groups": list(spec.requested_by_groups),
                "manifest_sha256": _validated_manifest_digest(
                    evidence_root,
                    protocol,
                    spec.run_id,
                ),
                "artifact_sha256": dict(sorted(artifact_hashes.items())),
            }
        )
    inventory_digest = sha256_bytes(canonical_json_bytes(run_reports))
    return {
        "schema_version": 1,
        "run_kind": "evaluation_matrix_validation",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": str(protocol_digest),
        "plan_id": plan["plan_id"],
        "plan_sha256": str(plan_digest),
        "training_source_commit": plan["training_source_commit"],
        "evaluation_source_commit": evaluation_source_commit,
        "launch_receipt_sha256": receipt_digest,
        "matrix_binding_path": binding_path.relative_to(evidence_root).as_posix(),
        "matrix_binding_sha256": binding_digest,
        "recorded_source_repo_root": recorded_source,
        "recorded_staging_repo_root": recorded_staging,
        "model_count": len(model_index),
        "run_count": len(run_reports),
        "packet_count": sum(run.packet_count for run in runs),
        "run_manifest_inventory_sha256": inventory_digest,
        "runs": run_reports,
        "complete": True,
    }


def _validate_matrix_binding(
    evidence_root: Path,
    *,
    protocol: Mapping[str, Any],
    plan_id: str,
    expected: Mapping[str, Any],
) -> tuple[Path, str]:
    manifest_root = evidence_root / str(protocol["artifact_root"]) / "manifests"
    binding_path = manifest_root / f"{plan_id}.evaluation-matrix.json"
    digest_path = binding_path.with_suffix(binding_path.suffix + ".sha256")
    present = (binding_path.is_file(), digest_path.is_file())
    if not all(present):
        raise FileNotFoundError(
            "evaluation matrix binding or detached digest is missing; "
            f"present={present!r}"
        )
    actual_digest = sha256_file(binding_path)
    tokens = digest_path.read_text(encoding="ascii").split()
    if len(tokens) < 2 or tokens[0].lower() != actual_digest or tokens[1] != binding_path.name:
        raise ValueError("evaluation matrix binding detached SHA-256 mismatch")
    if binding_path.read_bytes() != canonical_json_bytes(expected):
        raise ValueError("evaluation matrix binding differs from launch receipt, plan, or models")
    return binding_path, actual_digest


def _validated_manifest_digest(
    evidence_root: str | Path,
    protocol: Mapping[str, Any],
    run_id: str,
) -> str:
    paths = evaluation_artifact_paths(evidence_root, protocol, run_id)
    tokens = paths.manifest_digest.read_text(encoding="ascii").split()
    if len(tokens) < 2 or tokens[1] != paths.manifest.name:
        raise ValueError(f"invalid detached evaluation-manifest digest: {paths.manifest_digest}")
    return tokens[0].lower()


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"invalid JSON for {label}: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return value


def _require_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _require_equal(observed: Any, expected: Any, label: str) -> None:
    if observed != expected:
        raise ValueError(f"{label} mismatch: expected {expected!r}, observed {observed!r}")
