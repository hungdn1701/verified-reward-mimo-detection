"""Completeness validation for immutable JWCN R1 training evidence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from dqn_mimo.experiments.jwcn_r1_evaluation import TrainingModelInput
from dqn_mimo.experiments.jwcn_r1_evaluation_matrix import discover_training_models
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import EvaluationRunSpec
from dqn_mimo.experiments.provenance import sha256_file


@dataclass(frozen=True)
class TrainingArtifactPaths:
    """All immutable outputs required for one table-grade training run."""

    model: Path
    raw: Path
    aggregate: Path
    dependencies: Path
    manifest: Path
    manifest_digest: Path

    @property
    def all(self) -> tuple[Path, ...]:
        return (
            self.model,
            self.raw,
            self.aggregate,
            self.dependencies,
            self.manifest,
            self.manifest_digest,
        )


def training_artifact_paths(
    repo_root: str | Path,
    protocol: Mapping[str, Any],
    run_id: str,
) -> TrainingArtifactPaths:
    """Return the exact frozen paths for one training run."""
    root = Path(repo_root).resolve()
    artifact_root = (root / str(protocol["artifact_root"])).resolve()
    try:
        artifact_root.relative_to(root)
    except ValueError as error:
        raise ValueError("training artifact root escapes repository root") from error
    manifest = artifact_root / "manifests" / f"{run_id}.manifest.json"
    return TrainingArtifactPaths(
        model=artifact_root / "raw" / f"{run_id}.model.zip",
        raw=artifact_root / "raw" / f"{run_id}.training.json",
        aggregate=artifact_root / "aggregate" / f"{run_id}.json",
        dependencies=artifact_root / "manifests" / f"{run_id}.dependencies.txt",
        manifest=manifest,
        manifest_digest=manifest.with_suffix(manifest.suffix + ".sha256"),
    )


def validate_training_evidence(
    *,
    repo_root: str | Path,
    protocol: Mapping[str, Any],
    protocol_digest: str,
    training_source_commit: str,
    model: TrainingModelInput,
) -> dict[str, Any]:
    """Verify all six artifacts, hashes, configurations, and trace counts."""
    root = Path(repo_root).resolve()
    paths = training_artifact_paths(root, protocol, model.run_id)
    present = [path for path in paths.all if path.exists()]
    if len(present) != len(paths.all):
        missing = [str(path) for path in paths.all if not path.exists()]
        raise ValueError(
            "partial immutable training evidence; refusing inference or repair: "
            f"present={[str(path) for path in present]!r}; missing={missing!r}"
        )
    _validate_detached_digest(paths.manifest, paths.manifest_digest)
    manifest = _read_json_object(paths.manifest, label="training manifest")

    if paths.model.resolve() != model.model_path.resolve():
        raise ValueError("validated model path does not match the training artifact set")
    if paths.manifest.resolve() != model.manifest_path.resolve():
        raise ValueError("validated manifest path does not match the training artifact set")
    _require_equal(sha256_file(paths.model), model.model_sha256, "model input SHA-256")
    _require_equal(sha256_file(paths.manifest), model.manifest_sha256, "manifest input SHA-256")

    expected_top_level = {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": str(protocol_digest),
        "run_id": model.run_id,
        "run_kind": "dqn_training",
        "smoke": False,
        "dirty_worktree": False,
        "git_commit": str(training_source_commit),
        "training_seed": int(model.training_seed),
        "evaluation_seed": None,
    }
    for field, expected in expected_top_level.items():
        _require_equal(manifest.get(field), expected, f"manifest.{field}")
    if model.smoke:
        raise ValueError("table-grade training evidence cannot use a smoke model")
    _require_equal(model.git_commit, str(training_source_commit), "model training source commit")

    timesteps = int(protocol["training"]["timesteps_per_seed"])
    episode_steps = int(protocol["training"]["episode_steps"])
    if timesteps % episode_steps:
        raise ValueError("frozen training budget does not contain complete episodes")
    completed_episodes = timesteps // episode_steps
    expected_counts = {
        "attempted": timesteps,
        "completed": timesteps,
        "completed_episodes": completed_episodes,
    }
    _require_equal(manifest.get("packet_counts"), expected_counts, "manifest.packet_counts")
    config = manifest.get("cell")
    if not isinstance(config, dict):
        raise ValueError("manifest.cell must be an object")
    _require_equal(config.get("training_seed"), model.training_seed, "config.training_seed")
    _require_equal(config.get("timesteps"), timesteps, "config.timesteps")
    _require_equal(config.get("episode_steps"), episode_steps, "config.episode_steps")
    _require_equal(
        config.get("variant", {}).get("variant_id"),
        model.variant_id,
        "config.variant.variant_id",
    )

    expected_paths = {
        "aggregate": paths.aggregate.relative_to(root).as_posix(),
        "dependencies": paths.dependencies.relative_to(root).as_posix(),
        "model": paths.model.relative_to(root).as_posix(),
        "raw": paths.raw.relative_to(root).as_posix(),
    }
    _require_equal(manifest.get("artifact_paths"), expected_paths, "manifest.artifact_paths")
    artifacts = {
        "aggregate": paths.aggregate,
        "dependencies": paths.dependencies,
        "model": paths.model,
        "raw": paths.raw,
    }
    hashes = manifest.get("sha256")
    if not isinstance(hashes, dict):
        raise ValueError("manifest.sha256 must be an object")
    _require_equal(set(hashes), set(artifacts), "manifest.sha256 roles")
    for role, path in artifacts.items():
        actual = sha256_file(path)
        if hashes.get(role) != actual:
            raise ValueError(
                f"artifact SHA-256 mismatch for {model.run_id}/{role}: "
                f"expected {hashes.get(role)}, observed {actual}"
            )
    _require_equal(
        manifest.get("dependency_lock_hash"),
        hashes["dependencies"],
        "manifest.dependency_lock_hash",
    )

    raw = _read_json_object(paths.raw, label="raw training evidence")
    aggregate = _read_json_object(paths.aggregate, label="aggregate training evidence")
    for label, payload in (("raw", raw), ("aggregate", aggregate)):
        for field, expected in {
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": str(protocol_digest),
            "run_id": model.run_id,
            "run_kind": "dqn_training",
            "smoke": False,
            "config": config,
        }.items():
            _require_equal(payload.get(field), expected, f"{label}.{field}")

    trace = raw.get("trace")
    if not isinstance(trace, dict):
        raise ValueError("raw.trace must be an object")
    _require_equal(trace.get("total_steps"), timesteps, "raw.trace.total_steps")
    if "partial_episode" in trace:
        raise ValueError("table-grade training trace contains a partial episode")
    action_counts = trace.get("total_action_counts")
    if not isinstance(action_counts, list) or len(action_counts) != len(protocol["actions"]):
        raise ValueError("raw training action counts have the wrong dimension")
    _require_equal(sum(int(value) for value in action_counts), timesteps, "raw action total")
    load_counts = trace.get("load_counts")
    if not isinstance(load_counts, dict):
        raise ValueError("raw training load_counts must be an object")
    _require_equal(sum(int(value) for value in load_counts.values()), timesteps, "raw load total")
    episodes = trace.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != completed_episodes:
        raise ValueError("raw training completed-episode count mismatch")
    for index, episode in enumerate(episodes):
        if not isinstance(episode, dict):
            raise ValueError(f"raw training episode {index} must be an object")
        _require_equal(episode.get("episode_index"), index, f"episode[{index}].episode_index")
        _require_equal(episode.get("length"), episode_steps, f"episode[{index}].length")
        _require_equal(
            episode.get("ending_timestep"),
            (index + 1) * episode_steps,
            f"episode[{index}].ending_timestep",
        )
    summary = aggregate.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("aggregate.summary must be an object")
    _require_equal(summary.get("steps"), timesteps, "aggregate.summary.steps")
    _require_equal(
        summary.get("completed_episodes"),
        completed_episodes,
        "aggregate.summary.completed_episodes",
    )
    return {
        "run_id": model.run_id,
        "variant_id": model.variant_id,
        "training_seed": model.training_seed,
        "training_source_commit": model.git_commit,
        "timesteps": timesteps,
        "completed_episodes": completed_episodes,
        "manifest_sha256": model.manifest_sha256,
        "sha256": dict(sorted(hashes.items())),
        "artifact_paths": expected_paths,
    }


def validate_training_matrix(
    *,
    repo_root: str | Path,
    protocol: Mapping[str, Any],
    protocol_digest: str,
    plan: Mapping[str, Any],
    runs: Sequence[EvaluationRunSpec],
) -> dict[str, Any]:
    """Validate exactly the unique model matrix required by the frozen plan."""
    model_index = discover_training_models(
        repo_root,
        protocol,
        runs,
        training_source_commit=str(plan["training_source_commit"]),
    )
    reports = [
        validate_training_evidence(
            repo_root=repo_root,
            protocol=protocol,
            protocol_digest=protocol_digest,
            training_source_commit=str(plan["training_source_commit"]),
            model=model_index[key],
        )
        for key in sorted(model_index)
    ]
    return {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": str(protocol_digest),
        "plan_id": plan["plan_id"],
        "training_source_commit": plan["training_source_commit"],
        "model_count": len(reports),
        "models": reports,
    }


def _validate_detached_digest(path: Path, digest_path: Path) -> None:
    tokens = digest_path.read_text(encoding="ascii").split()
    if len(tokens) < 2:
        raise ValueError(f"invalid detached training-manifest SHA-256: {digest_path}")
    actual = sha256_file(path)
    if tokens[0].lower() != actual or tokens[1] != path.name:
        raise ValueError(
            "training manifest detached SHA-256 mismatch: "
            f"expected {tokens!r}, observed hash/name {actual!r}/{path.name!r}"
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
