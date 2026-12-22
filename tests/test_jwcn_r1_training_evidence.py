"""Completeness and tamper contracts for table-grade JWCN training evidence."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from dqn_mimo.experiments.jwcn_r1_evaluation import TrainingModelInput
from dqn_mimo.experiments.jwcn_r1_training_evidence import validate_training_evidence
from dqn_mimo.experiments.provenance import (
    build_run_manifest,
    canonical_json_bytes,
    load_frozen_protocol,
    sha256_file,
    write_manifest_exclusive,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_jwcn_r1_training_matrix.py"


def test_training_matrix_verifier_cli_exposes_immutable_report_mode():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--write-report" in result.stdout


def _complete_training_fixture(tmp_path: Path):
    protocol, protocol_digest = load_frozen_protocol(ROOT)
    run_id = "train_v8_seed0_200k_fixture"
    artifact_root = tmp_path / protocol["artifact_root"]
    raw_path = artifact_root / "raw" / f"{run_id}.training.json"
    model_path = artifact_root / "raw" / f"{run_id}.model.zip"
    aggregate_path = artifact_root / "aggregate" / f"{run_id}.json"
    dependencies_path = artifact_root / "manifests" / f"{run_id}.dependencies.txt"
    manifest_path = artifact_root / "manifests" / f"{run_id}.manifest.json"
    for path in (raw_path, model_path, aggregate_path, dependencies_path, manifest_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    timesteps = int(protocol["training"]["timesteps_per_seed"])
    episode_steps = int(protocol["training"]["episode_steps"])
    episodes = timesteps // episode_steps
    config = {
        "variant": {"variant_id": "v8"},
        "training_seed": 0,
        "timesteps": timesteps,
        "episode_steps": episode_steps,
    }
    raw = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_digest,
        "run_id": run_id,
        "run_kind": "dqn_training",
        "smoke": False,
        "config": config,
        "trace": {
            "total_steps": timesteps,
            "total_action_counts": [timesteps, 0, 0, 0, 0],
            "load_counts": {"8": timesteps},
            "episodes": [
                {
                    "episode_index": index,
                    "ending_timestep": (index + 1) * episode_steps,
                    "length": episode_steps,
                }
                for index in range(episodes)
            ],
        },
    }
    aggregate = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_digest,
        "run_id": run_id,
        "run_kind": "dqn_training",
        "smoke": False,
        "config": config,
        "summary": {"steps": timesteps, "completed_episodes": episodes},
    }
    raw_path.write_bytes(canonical_json_bytes(raw))
    aggregate_path.write_bytes(canonical_json_bytes(aggregate))
    model_path.write_bytes(b"fixture model")
    dependencies = b"python==3.11.9\n"
    dependencies_path.write_bytes(dependencies)
    source_commit = "3" * 40
    manifest = build_run_manifest(
        protocol=protocol,
        git_commit=source_commit,
        dirty_worktree=False,
        command=["python", "scripts/run_jwcn_r1_training.py"],
        start_utc="2026-08-25T00:00:00Z",
        end_utc="2026-08-25T01:00:00Z",
        training_seed=0,
        evaluation_seed=None,
        cell=config,
        packet_counts={
            "attempted": timesteps,
            "completed": timesteps,
            "completed_episodes": episodes,
        },
        artifacts={
            "aggregate": aggregate_path,
            "dependencies": dependencies_path,
            "model": model_path,
            "raw": raw_path,
        },
        dependency_snapshot=dependencies,
    )
    manifest.update(
        {
            "run_id": run_id,
            "run_kind": "dqn_training",
            "smoke": False,
            "protocol_sha256": protocol_digest,
            "artifact_paths": {
                "aggregate": aggregate_path.relative_to(tmp_path).as_posix(),
                "dependencies": dependencies_path.relative_to(tmp_path).as_posix(),
                "model": model_path.relative_to(tmp_path).as_posix(),
                "raw": raw_path.relative_to(tmp_path).as_posix(),
            },
        }
    )
    write_manifest_exclusive(manifest_path, manifest)
    model = TrainingModelInput(
        run_id=run_id,
        variant_id="v8",
        training_seed=0,
        smoke=False,
        git_commit=source_commit,
        model_path=model_path,
        manifest_path=manifest_path,
        model_relative_path=model_path.relative_to(tmp_path).as_posix(),
        manifest_relative_path=manifest_path.relative_to(tmp_path).as_posix(),
        model_sha256=sha256_file(model_path),
        manifest_sha256=sha256_file(manifest_path),
    )
    return protocol, protocol_digest, source_commit, model, raw_path


def test_complete_training_evidence_validates_all_files_counts_and_hashes(tmp_path):
    protocol, protocol_digest, source_commit, model, _ = _complete_training_fixture(tmp_path)

    report = validate_training_evidence(
        repo_root=tmp_path,
        protocol=protocol,
        protocol_digest=protocol_digest,
        training_source_commit=source_commit,
        model=model,
    )

    assert report["run_id"] == model.run_id
    assert report["variant_id"] == "v8"
    assert report["training_seed"] == 0
    assert report["timesteps"] == 200_000
    assert report["completed_episodes"] == 2_000
    assert set(report["sha256"]) == {"aggregate", "dependencies", "model", "raw"}


def test_training_evidence_tamper_or_partial_set_is_never_accepted(tmp_path):
    protocol, protocol_digest, source_commit, model, raw_path = _complete_training_fixture(tmp_path)
    raw_path.write_bytes(b"tampered")

    with pytest.raises(ValueError, match="artifact SHA-256 mismatch"):
        validate_training_evidence(
            repo_root=tmp_path,
            protocol=protocol,
            protocol_digest=protocol_digest,
            training_source_commit=source_commit,
            model=model,
        )

    raw_path.unlink()
    with pytest.raises(ValueError, match="partial immutable training evidence"):
        validate_training_evidence(
            repo_root=tmp_path,
            protocol=protocol,
            protocol_digest=protocol_digest,
            training_source_commit=source_commit,
            model=model,
        )
