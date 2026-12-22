"""Provenance-safe orchestration primitives for the JWCN R1 evaluation matrix."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable, Mapping, Sequence

from dqn_mimo.experiments.jwcn_r1_evaluation import (
    TrainingModelInput,
    build_evaluation_cell,
    validate_training_model,
)
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import (
    EvaluationRunSpec,
    validate_plan_invocation,
)
from dqn_mimo.experiments.jwcn_r1_training import training_variants
from dqn_mimo.experiments.provenance import (
    canonical_json_bytes,
    prepare_evidence_tree,
    sha256_bytes,
    sha256_file,
    write_manifest_exclusive,
)


THREAD_ENVIRONMENT = {
    "BLIS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
}


@dataclass(frozen=True)
class EvaluationArtifactPaths:
    """All immutable outputs that make one evaluation run complete."""

    raw: Path
    aggregate: Path
    dependencies: Path
    manifest: Path
    manifest_digest: Path

    @property
    def all(self) -> tuple[Path, ...]:
        return (
            self.raw,
            self.aggregate,
            self.dependencies,
            self.manifest,
            self.manifest_digest,
        )


def evaluation_artifact_paths(
    evidence_repo_root: str | Path,
    protocol: Mapping[str, Any],
    run_id: str,
) -> EvaluationArtifactPaths:
    """Return expected paths without creating or modifying the evidence tree."""
    root = Path(evidence_repo_root).resolve()
    artifact_root_value = protocol.get("artifact_root")
    if not isinstance(artifact_root_value, str) or not artifact_root_value:
        raise ValueError("protocol artifact_root must be a non-empty relative path")
    artifact_root_fragment = Path(artifact_root_value)
    if artifact_root_fragment.is_absolute():
        raise ValueError("protocol artifact_root must be relative")
    artifact_root = (root / artifact_root_fragment).resolve()
    try:
        artifact_root.relative_to(root)
    except ValueError as error:
        raise ValueError("protocol artifact_root escapes the evidence repository root") from error

    manifest = artifact_root / "manifests" / f"{run_id}.manifest.json"
    return EvaluationArtifactPaths(
        raw=artifact_root / "raw" / f"{run_id}.evaluation.json",
        aggregate=artifact_root / "aggregate" / f"{run_id}.json",
        dependencies=artifact_root / "manifests" / f"{run_id}.dependencies.txt",
        manifest=manifest,
        manifest_digest=manifest.with_suffix(manifest.suffix + ".sha256"),
    )


def artifact_completion_state(paths: EvaluationArtifactPaths) -> str:
    """Return pending/complete and reject every partial immutable output set."""
    present = [path for path in paths.all if path.exists()]
    if not present:
        return "pending"
    if len(present) == len(paths.all):
        return "complete"
    missing = [str(path) for path in paths.all if not path.exists()]
    raise ValueError(
        "partial immutable evaluation evidence; refusing overwrite or automatic repair: "
        f"present={[str(path) for path in present]!r}; missing={missing!r}"
    )


def required_training_model_keys(
    runs: Sequence[EvaluationRunSpec],
) -> tuple[tuple[str, int], ...]:
    """Return the learned variant/seed pairs required by a run selection."""
    return tuple(
        sorted(
            {
                (run.variant_id, int(run.training_seed))
                for run in runs
                if run.policy_kind == "dqn" and run.training_seed is not None
            }
        )
    )


def select_required_training_models(
    runs: Sequence[EvaluationRunSpec],
    candidates: Iterable[TrainingModelInput],
    *,
    training_source_commit: str,
) -> dict[tuple[str, int], TrainingModelInput]:
    """Select exactly one admissible model for every learned variant/seed pair."""
    required = set(required_training_model_keys(runs))
    grouped: dict[tuple[str, int], list[TrainingModelInput]] = {key: [] for key in required}
    for candidate in candidates:
        key = (candidate.variant_id, int(candidate.training_seed))
        if key not in required or candidate.smoke:
            continue
        if candidate.git_commit != str(training_source_commit):
            raise ValueError(
                "table-grade model training source commit mismatch for "
                f"{key}: expected {training_source_commit}, observed {candidate.git_commit}"
            )
        grouped[key].append(candidate)

    missing = sorted(key for key, values in grouped.items() if not values)
    if missing:
        raise ValueError(f"missing table-grade training models: {missing}")
    ambiguous = {
        key: [candidate.run_id for candidate in values]
        for key, values in grouped.items()
        if len(values) != 1
    }
    if ambiguous:
        raise ValueError(f"ambiguous table-grade training models: {ambiguous}")
    return {key: values[0] for key, values in sorted(grouped.items())}


def discover_training_models(
    repo_root: str | Path,
    protocol: Mapping[str, Any],
    runs: Sequence[EvaluationRunSpec],
    *,
    training_source_commit: str,
) -> dict[tuple[str, int], TrainingModelInput]:
    """Validate table-grade checkpoints found in the frozen raw evidence namespace."""
    root = Path(repo_root).resolve()
    raw_root = root / str(protocol["artifact_root"]) / "raw"
    manifest_root = root / str(protocol["artifact_root"]) / "manifests"
    required = set(required_training_model_keys(runs))
    candidates: list[TrainingModelInput] = []
    for model_path in sorted(raw_root.glob("*.model.zip")):
        run_id = model_path.name[: -len(".model.zip")]
        manifest_path = manifest_root / f"{run_id}.manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"model has no training manifest: {model_path}")
        try:
            manifest = json.loads(manifest_path.read_bytes())
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError(f"invalid training manifest JSON: {manifest_path}") from error
        if manifest.get("run_kind") != "dqn_training":
            raise ValueError(f"model manifest is not dqn_training: {manifest_path}")
        variant_id = manifest.get("cell", {}).get("variant", {}).get("variant_id")
        training_seed = manifest.get("training_seed")
        try:
            key = (str(variant_id), int(training_seed))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"training manifest has an invalid model key: {manifest_path}"
            ) from error
        if key not in required or bool(manifest.get("smoke", False)):
            continue
        candidates.append(
            validate_training_model(
                root,
                protocol,
                model_path=model_path,
                variant_id=key[0],
                training_seed=key[1],
                allow_smoke=False,
            )
        )
    return select_required_training_models(
        runs,
        candidates,
        training_source_commit=training_source_commit,
    )


def build_evaluation_command(
    spec: EvaluationRunSpec,
    *,
    python_executable: str | Path,
    repo_root: str | Path,
    evidence_repo_root: str | Path,
    model_index: Mapping[tuple[str, int], TrainingModelInput],
) -> tuple[str, ...]:
    """Render one shell-free command whose coordinates exactly match the plan."""
    command = [
        str(python_executable),
        str((Path(repo_root).resolve() / "scripts" / "run_jwcn_r1_evaluation.py")),
        "--policy-kind",
        spec.policy_kind,
        "--variant",
        spec.variant_id,
    ]
    if spec.policy_kind == "fixed":
        if spec.fixed_action is None:
            raise ValueError(f"fixed run {spec.run_id} has no action")
        command.extend(("--fixed-action", str(spec.fixed_action)))
    elif spec.policy_kind == "dqn":
        if spec.training_seed is None:
            raise ValueError(f"DQN run {spec.run_id} has no training seed")
        key = (spec.variant_id, int(spec.training_seed))
        try:
            model = model_index[key]
        except KeyError as error:
            raise ValueError(f"no validated training model for {key}") from error
        command.extend(
            (
                "--model",
                str(model.model_path.resolve()),
                "--training-seed",
                str(spec.training_seed),
            )
        )
    else:
        raise ValueError(f"unknown policy kind: {spec.policy_kind}")
    command.extend(
        (
            "--evaluation-seed",
            str(spec.evaluation_seed),
            "--channel",
            spec.channel_model,
            "--sigma2-e",
            str(spec.sigma2_e),
            "--snr-db",
            str(spec.snr_db),
            "--n-tx",
            str(spec.n_tx),
            "--covariance-mode",
            spec.covariance_mode,
            "--episodes",
            str(spec.episodes),
            "--packets-per-episode",
            str(spec.packets_per_episode),
            "--plan-run-id",
            spec.run_id,
            "--evidence-repo-root",
            str(Path(evidence_repo_root).resolve()),
        )
    )
    return tuple(command)


def build_matrix_binding(
    *,
    protocol: Mapping[str, Any],
    protocol_digest: str,
    plan: Mapping[str, Any],
    plan_digest: str,
    evaluation_source_commit: str,
    runs: Sequence[EvaluationRunSpec],
    model_index: Mapping[tuple[str, int], TrainingModelInput],
) -> dict[str, Any]:
    """Bind the frozen plan to exact evaluation source and model artifacts."""
    run_ids = [run.run_id for run in runs]
    group_counts: dict[str, int] = {}
    for run in runs:
        for group_id in run.requested_by_groups:
            group_counts[group_id] = group_counts.get(group_id, 0) + 1
    return {
        "schema_version": 1,
        "run_kind": "evaluation_matrix_binding",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": str(protocol_digest),
        "plan_id": plan["plan_id"],
        "plan_sha256": str(plan_digest),
        "plan_source_commit": plan["source_commit"],
        "training_source_commit": plan["training_source_commit"],
        "evaluation_source_commit": str(evaluation_source_commit),
        "evaluation_runner": "scripts/run_jwcn_r1_evaluation.py",
        "run_count": len(runs),
        "packet_count": sum(run.packet_count for run in runs),
        "run_ids_sha256": sha256_bytes(canonical_json_bytes(run_ids)),
        "group_membership_counts": dict(sorted(group_counts.items())),
        "thread_environment": dict(THREAD_ENVIRONMENT),
        "training_models": [model_index[key].as_dict() for key in sorted(model_index)],
    }


def ensure_matrix_binding(
    evidence_repo_root: str | Path,
    protocol: Mapping[str, Any],
    binding: Mapping[str, Any],
) -> tuple[Path, Path, bool]:
    """Create one immutable matrix binding, or verify its exact existing bytes."""
    paths = prepare_evidence_tree(evidence_repo_root, protocol)
    destination = paths["manifests"] / f"{binding['plan_id']}.evaluation-matrix.json"
    digest_path = destination.with_suffix(destination.suffix + ".sha256")
    present = (destination.exists(), digest_path.exists())
    payload = canonical_json_bytes(binding)
    if not any(present):
        write_manifest_exclusive(destination, binding)
        return destination, digest_path, True
    if not all(present):
        raise ValueError("partial immutable evaluation-matrix binding")
    _validate_detached_digest(destination, digest_path, label="evaluation-matrix binding")
    if destination.read_bytes() != payload:
        raise ValueError(
            "existing evaluation-matrix binding differs from current source, plan, or models"
        )
    return destination, digest_path, False


def validate_completed_evaluation(
    *,
    repo_root: str | Path,
    evidence_repo_root: str | Path,
    recorded_source_repo_root: str | Path | None = None,
    recorded_staging_repo_root: str | Path | None = None,
    protocol: Mapping[str, Any],
    protocol_digest: str,
    plan_id: str,
    plan_digest: str,
    evaluation_source_commit: str,
    spec: EvaluationRunSpec,
    model_index: Mapping[tuple[str, int], TrainingModelInput],
) -> dict[str, Any]:
    """Validate every binding needed before an existing run may be skipped.

    The optional recorded roots support an explicitly audited relocation of an
    immutable evidence tree between hosts. Launcher resume omits them and keeps
    the existing strict current-path checks.
    """
    source_root = Path(repo_root).resolve()
    staging_root = Path(evidence_repo_root).resolve()
    expected_recorded_source = _recorded_absolute_path(
        recorded_source_repo_root,
        default=source_root,
        label="recorded_source_repo_root",
    )
    expected_recorded_staging = _recorded_absolute_path(
        recorded_staging_repo_root,
        default=staging_root,
        label="recorded_staging_repo_root",
    )
    paths = evaluation_artifact_paths(staging_root, protocol, spec.run_id)
    state = artifact_completion_state(paths)
    if state != "complete":
        raise FileNotFoundError(f"evaluation evidence is not complete: {spec.run_id}")
    _validate_detached_digest(paths.manifest, paths.manifest_digest, label="run manifest")
    manifest = _read_json_object(paths.manifest, label="run manifest")

    expected_top_level = {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": str(protocol_digest),
        "run_id": spec.run_id,
        "run_kind": "policy_evaluation",
        "smoke": False,
        "dirty_worktree": False,
        "git_commit": str(evaluation_source_commit),
        "training_seed": spec.training_seed,
        "evaluation_seed": spec.evaluation_seed,
    }
    for field, expected in expected_top_level.items():
        _require_equal(manifest.get(field), expected, f"manifest.{field}")
    _require_equal(
        manifest.get("packet_counts"),
        {
            "attempted": spec.packet_count,
            "completed": spec.packet_count,
            "completed_episodes": spec.episodes,
        },
        "manifest.packet_counts",
    )

    config = manifest.get("cell")
    if not isinstance(config, dict):
        raise ValueError("manifest.cell must be an object")
    policy = config.get("policy")
    cell = config.get("cell")
    if not isinstance(policy, dict) or not isinstance(cell, dict):
        raise ValueError("manifest evaluation policy/cell is missing")
    expected_model = None
    if spec.policy_kind == "dqn":
        if spec.training_seed is None:
            raise ValueError(f"DQN plan run has no training seed: {spec.run_id}")
        try:
            expected_model = model_index[(spec.variant_id, int(spec.training_seed))]
        except KeyError as error:
            raise ValueError(f"validated model is missing for {spec.run_id}") from error
    expected_policy = {
        "fixed_action": spec.fixed_action,
        "kind": spec.policy_kind,
        "policy_id": (
            f"dqn_{spec.variant_id}_seed{spec.training_seed}"
            if spec.policy_kind == "dqn"
            else f"fixed_a{spec.fixed_action}_{spec.variant_id}"
        ),
        "training_model": expected_model.as_dict() if expected_model is not None else None,
        "training_seed": spec.training_seed,
        "variant_id": spec.variant_id,
    }
    _require_equal(policy, expected_policy, "manifest.cell.policy")
    variant = training_variants(protocol)[spec.variant_id]
    expected_cell = build_evaluation_cell(
        protocol,
        variant,
        channel_model=spec.channel_model,
        sigma2_e=spec.sigma2_e,
        snr_db=spec.snr_db,
        n_tx=spec.n_tx,
        covariance_mode=spec.covariance_mode,
    ).as_dict()
    _require_equal(cell, expected_cell, "manifest.cell.cell")
    _require_equal(config.get("evaluation_seed"), spec.evaluation_seed, "config.evaluation_seed")
    _require_equal(config.get("episodes"), spec.episodes, "config.episodes")
    _require_equal(
        config.get("packets_per_episode"),
        spec.packets_per_episode,
        "config.packets_per_episode",
    )
    _require_equal(
        config.get("evaluation_plan"),
        {
            "plan_id": str(plan_id),
            "plan_sha256": str(plan_digest),
            "plan_run_id": spec.run_id,
            "requested_by_groups": list(spec.requested_by_groups),
        },
        "config.evaluation_plan",
    )
    storage = config.get("evidence_storage")
    if not isinstance(storage, dict):
        raise ValueError("config.evidence_storage must be an object")
    _require_equal(
        storage.get("source_repo_root"),
        expected_recorded_source,
        "storage.source_repo_root",
    )
    _require_equal(
        storage.get("staging_repo_root"),
        expected_recorded_staging,
        "storage.staging_repo_root",
    )
    _require_equal(
        storage.get("logical_artifact_root"),
        protocol["artifact_root"],
        "storage.logical_artifact_root",
    )
    _require_equal(storage.get("external_staging"), True, "storage.external_staging")
    validate_plan_invocation(
        spec,
        policy_kind=policy["kind"],
        variant_id=policy["variant_id"],
        fixed_action=policy["fixed_action"],
        training_seed=policy["training_seed"],
        evaluation_seed=config["evaluation_seed"],
        channel_model=cell["channel_model"],
        sigma2_e=cell["sigma2_e"],
        snr_db=cell["snr_db"],
        n_tx=cell["n_tx"],
        covariance_mode=cell["covariance_mode"],
        episodes=config["episodes"],
        packets_per_episode=config["packets_per_episode"],
    )

    expected_artifact_paths = {
        "aggregate": paths.aggregate.relative_to(staging_root).as_posix(),
        "dependencies": paths.dependencies.relative_to(staging_root).as_posix(),
        "raw": paths.raw.relative_to(staging_root).as_posix(),
    }
    _require_equal(
        manifest.get("artifact_paths"),
        expected_artifact_paths,
        "manifest.artifact_paths",
    )
    expected_input_paths = (
        {
            "model": expected_model.model_relative_path,
            "model_manifest": expected_model.manifest_relative_path,
        }
        if expected_model is not None
        else {}
    )
    _require_equal(manifest.get("input_paths"), expected_input_paths, "manifest.input_paths")

    artifacts: dict[str, Path] = {
        "aggregate": paths.aggregate,
        "dependencies": paths.dependencies,
        "raw": paths.raw,
    }
    if expected_model is not None:
        artifacts.update(
            {
                "input_model": expected_model.model_path,
                "input_model_manifest": expected_model.manifest_path,
            }
        )
    observed_hashes = manifest.get("sha256")
    if not isinstance(observed_hashes, dict):
        raise ValueError("manifest.sha256 must be an object")
    _require_equal(set(observed_hashes), set(artifacts), "manifest.sha256 roles")
    for role, artifact in artifacts.items():
        actual = sha256_file(artifact)
        if observed_hashes.get(role) != actual:
            raise ValueError(
                f"artifact SHA-256 mismatch for {spec.run_id}/{role}: "
                f"expected {observed_hashes.get(role)}, observed {actual}"
            )

    raw = _read_json_object(paths.raw, label="raw evaluation")
    aggregate = _read_json_object(paths.aggregate, label="aggregate evaluation")
    for label, payload in (("raw", raw), ("aggregate", aggregate)):
        for field, expected in {
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": str(protocol_digest),
            "run_id": spec.run_id,
            "run_kind": "policy_evaluation",
            "smoke": False,
            "config": config,
        }.items():
            _require_equal(payload.get(field), expected, f"{label}.{field}")
    episodes = raw.get("trace", {}).get("episodes")
    if not isinstance(episodes, list) or len(episodes) != spec.episodes:
        raise ValueError(f"raw evaluation episode count mismatch for {spec.run_id}")
    summary = aggregate.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("aggregate.summary must be an object")
    _require_equal(summary.get("packets"), spec.packet_count, "aggregate.summary.packets")
    _require_equal(
        summary.get("completed_episodes"),
        spec.episodes,
        "aggregate.summary.completed_episodes",
    )
    return manifest


def _recorded_absolute_path(
    value: str | Path | None,
    *,
    default: Path,
    label: str,
) -> str:
    if value is None:
        return str(default)
    if isinstance(value, Path):
        return str(value.resolve())
    text = str(value)
    if not text or text != text.strip():
        raise ValueError(f"{label} must be a non-empty absolute path")
    if not (PurePosixPath(text).is_absolute() or PureWindowsPath(text).is_absolute()):
        raise ValueError(f"{label} must be an absolute POSIX or Windows path")
    return text


def _validate_detached_digest(path: Path, digest_path: Path, *, label: str) -> None:
    tokens = digest_path.read_text(encoding="ascii").split()
    if not tokens:
        raise ValueError(f"empty detached SHA-256 for {label}: {digest_path}")
    actual = sha256_file(path)
    if tokens[0].lower() != actual:
        raise ValueError(
            f"detached SHA-256 mismatch for {label}: expected {tokens[0]}, observed {actual}"
        )


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_bytes())
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"invalid JSON for {label}: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return payload


def _require_equal(observed: Any, expected: Any, label: str) -> None:
    if observed != expected:
        raise ValueError(f"{label} mismatch: expected {expected!r}, observed {observed!r}")
