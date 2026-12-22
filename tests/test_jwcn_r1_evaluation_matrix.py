"""Resume and provenance contracts for the JWCN R1 evaluation matrix."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from dqn_mimo.experiments.jwcn_r1_evaluation import (
    TrainingModelInput,
    build_evaluation_cell,
)
from dqn_mimo.experiments.jwcn_r1_evaluation_matrix import (
    _recorded_absolute_path,
    artifact_completion_state,
    build_evaluation_command,
    build_matrix_binding,
    evaluation_artifact_paths,
    select_required_training_models,
    validate_completed_evaluation,
)
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import (
    EvaluationRunSpec,
    expand_evaluation_plan,
    load_evaluation_plan,
)
from dqn_mimo.experiments.jwcn_r1_training import training_variants
from dqn_mimo.experiments.provenance import (
    build_run_manifest,
    canonical_json_bytes,
    load_frozen_protocol,
    write_manifest_exclusive,
)


ROOT = Path(__file__).resolve().parents[1]


def test_recorded_origin_paths_preserve_foreign_host_syntax(tmp_path):
    assert (
        _recorded_absolute_path(
            "/root/jwcn-r1-evaluation-staging-c3259c7",
            default=tmp_path,
            label="recorded_staging_repo_root",
        )
        == "/root/jwcn-r1-evaluation-staging-c3259c7"
    )
    assert (
        _recorded_absolute_path(
            r"D:\evidence\jwcn-r1",
            default=tmp_path,
            label="recorded_staging_repo_root",
        )
        == r"D:\evidence\jwcn-r1"
    )
    with pytest.raises(ValueError, match="absolute POSIX or Windows path"):
        _recorded_absolute_path(
            "relative/evidence",
            default=tmp_path,
            label="recorded_staging_repo_root",
        )


def _model(variant: str, seed: int, *, commit: str = "b" * 40) -> TrainingModelInput:
    run_id = f"train_{variant}_seed{seed}"
    relative_model = f"results/raw/{run_id}.model.zip"
    relative_manifest = f"results/manifests/{run_id}.manifest.json"
    return TrainingModelInput(
        run_id=run_id,
        variant_id=variant,
        training_seed=seed,
        smoke=False,
        git_commit=commit,
        model_path=ROOT / relative_model,
        manifest_path=ROOT / relative_manifest,
        model_relative_path=relative_model,
        manifest_relative_path=relative_manifest,
        model_sha256="1" * 64,
        manifest_sha256="2" * 64,
    )


def _spec(*, policy_kind: str = "dqn") -> EvaluationRunSpec:
    return EvaluationRunSpec(
        plan_id="jwcn-r1-e1-v1",
        policy_kind=policy_kind,
        variant_id="v8",
        fixed_action=None if policy_kind == "dqn" else 0,
        training_seed=0 if policy_kind == "dqn" else None,
        evaluation_seed=10_001,
        channel_model="rayleigh",
        sigma2_e=0.1,
        snr_db=5.0,
        n_tx=8,
        covariance_mode="diagonal",
        episodes=50,
        packets_per_episode=100,
        requested_by_groups=("core_primary",),
    )


def test_command_generation_is_exact_and_never_uses_smoke_or_free_run_ids(tmp_path):
    learned = _spec()
    model = _model("v8", 0)
    command = build_evaluation_command(
        learned,
        python_executable="/venv/bin/python",
        repo_root=ROOT,
        evidence_repo_root=tmp_path.resolve(),
        model_index={("v8", 0): model},
    )

    assert command[0] == "/venv/bin/python"
    assert command[1] == str((ROOT / "scripts/run_jwcn_r1_evaluation.py").resolve())
    assert command[command.index("--plan-run-id") + 1] == learned.run_id
    assert command[command.index("--model") + 1] == str(model.model_path.resolve())
    assert command[command.index("--training-seed") + 1] == "0"
    assert command[command.index("--evidence-repo-root") + 1] == str(tmp_path.resolve())
    assert "--smoke" not in command
    assert "--run-id" not in command

    fixed = build_evaluation_command(
        _spec(policy_kind="fixed"),
        python_executable="python",
        repo_root=ROOT,
        evidence_repo_root=tmp_path.resolve(),
        model_index={},
    )
    assert fixed[fixed.index("--fixed-action") + 1] == "0"
    assert "--model" not in fixed
    assert "--training-seed" not in fixed


def test_model_selection_requires_one_non_smoke_checkpoint_from_frozen_training_commit():
    runs = (_spec(),)
    selected = select_required_training_models(
        runs,
        [_model("v8", 0)],
        training_source_commit="b" * 40,
    )
    assert selected[("v8", 0)].run_id == "train_v8_seed0"

    with pytest.raises(ValueError, match="missing table-grade training models"):
        select_required_training_models(runs, [], training_source_commit="b" * 40)
    with pytest.raises(ValueError, match="ambiguous table-grade training models"):
        select_required_training_models(
            runs,
            [_model("v8", 0), _model("v8", 0)],
            training_source_commit="b" * 40,
        )
    with pytest.raises(ValueError, match="training source commit"):
        select_required_training_models(
            runs,
            [_model("v8", 0, commit="c" * 40)],
            training_source_commit="b" * 40,
        )


def test_partial_evidence_is_a_hard_failure_and_is_never_treated_as_resumable(tmp_path):
    protocol, _ = load_frozen_protocol(ROOT)
    paths = evaluation_artifact_paths(tmp_path, protocol, _spec().run_id)
    assert artifact_completion_state(paths) == "pending"

    paths.raw.parent.mkdir(parents=True)
    paths.raw.write_bytes(b"partial")
    with pytest.raises(ValueError, match="partial immutable evaluation evidence"):
        artifact_completion_state(paths)


def test_matrix_binding_pins_plan_source_commit_models_and_total_packet_budget():
    protocol, protocol_digest = load_frozen_protocol(ROOT)
    plan, plan_digest = load_evaluation_plan(ROOT)
    runs = (_spec(), _spec(policy_kind="fixed"))
    binding = build_matrix_binding(
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan=plan,
        plan_digest=plan_digest,
        evaluation_source_commit="a" * 40,
        runs=runs,
        model_index={("v8", 0): _model("v8", 0)},
    )

    assert binding["plan_sha256"] == plan_digest
    assert binding["evaluation_source_commit"] == "a" * 40
    assert binding["training_source_commit"] == plan["training_source_commit"]
    assert binding["run_count"] == 2
    assert binding["packet_count"] == 10_000
    assert binding["training_models"][0]["model_sha256"] == "1" * 64


def test_completed_run_is_skipped_only_after_detached_and_artifact_hash_validation(tmp_path):
    protocol, protocol_digest = load_frozen_protocol(ROOT)
    plan, plan_digest = load_evaluation_plan(ROOT)
    runs = expand_evaluation_plan(protocol, plan)
    spec = next(run for run in runs if run.policy_kind == "fixed")
    source_commit = "a" * 40
    origin = tmp_path / "origin"
    paths = evaluation_artifact_paths(origin, protocol, spec.run_id)
    paths.raw.parent.mkdir(parents=True, exist_ok=True)
    paths.aggregate.parent.mkdir(parents=True, exist_ok=True)
    paths.dependencies.parent.mkdir(parents=True, exist_ok=True)
    paths.manifest.parent.mkdir(parents=True, exist_ok=True)

    variant = training_variants(protocol)[spec.variant_id]
    cell = build_evaluation_cell(
        protocol,
        variant,
        channel_model=spec.channel_model,
        sigma2_e=spec.sigma2_e,
        snr_db=spec.snr_db,
        n_tx=spec.n_tx,
        covariance_mode=spec.covariance_mode,
    )
    config = {
        "policy": {
            "fixed_action": spec.fixed_action,
            "kind": "fixed",
            "policy_id": f"fixed_a{spec.fixed_action}_{spec.variant_id}",
            "training_model": None,
            "training_seed": None,
            "variant_id": spec.variant_id,
        },
        "cell": cell.as_dict(),
        "evaluation_seed": spec.evaluation_seed,
        "episodes": spec.episodes,
        "packets_per_episode": spec.packets_per_episode,
        "evaluation_plan": {
            "plan_id": plan["plan_id"],
            "plan_sha256": plan_digest,
            "plan_run_id": spec.run_id,
            "requested_by_groups": list(spec.requested_by_groups),
        },
        "evidence_storage": {
            "source_repo_root": str(ROOT.resolve()),
            "staging_repo_root": str(origin.resolve()),
            "logical_artifact_root": protocol["artifact_root"],
            "external_staging": True,
        },
    }
    raw = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_digest,
        "run_id": spec.run_id,
        "run_kind": "policy_evaluation",
        "smoke": False,
        "config": config,
        "trace": {"episodes": [{} for _ in range(spec.episodes)]},
    }
    aggregate = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_digest,
        "run_id": spec.run_id,
        "run_kind": "policy_evaluation",
        "smoke": False,
        "config": config,
        "summary": {
            "packets": spec.packet_count,
            "completed_episodes": spec.episodes,
        },
    }
    paths.raw.write_bytes(canonical_json_bytes(raw))
    paths.aggregate.write_bytes(canonical_json_bytes(aggregate))
    dependencies = b"python==3.11.0\n"
    paths.dependencies.write_bytes(dependencies)
    manifest = build_run_manifest(
        protocol=protocol,
        git_commit=source_commit,
        dirty_worktree=False,
        command=["python", "scripts/run_jwcn_r1_evaluation.py"],
        start_utc="2026-08-25T00:00:00Z",
        end_utc="2026-08-25T00:01:00Z",
        training_seed=None,
        evaluation_seed=spec.evaluation_seed,
        cell=config,
        packet_counts={
            "attempted": spec.packet_count,
            "completed": spec.packet_count,
            "completed_episodes": spec.episodes,
        },
        artifacts={
            "aggregate": paths.aggregate,
            "dependencies": paths.dependencies,
            "raw": paths.raw,
        },
        dependency_snapshot=dependencies,
    )
    manifest.update(
        {
            "run_id": spec.run_id,
            "run_kind": "policy_evaluation",
            "smoke": False,
            "protocol_sha256": protocol_digest,
            "artifact_paths": {
                "aggregate": paths.aggregate.relative_to(origin).as_posix(),
                "dependencies": paths.dependencies.relative_to(origin).as_posix(),
                "raw": paths.raw.relative_to(origin).as_posix(),
            },
            "input_paths": {},
        }
    )
    write_manifest_exclusive(paths.manifest, manifest)

    validated = validate_completed_evaluation(
        repo_root=ROOT,
        evidence_repo_root=origin,
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan_id=plan["plan_id"],
        plan_digest=plan_digest,
        evaluation_source_commit=source_commit,
        spec=spec,
        model_index={},
    )
    assert validated["run_id"] == spec.run_id

    relocated_source = tmp_path / "relocated-source"
    relocated_source.mkdir()
    relocated = tmp_path / "relocated-evidence"
    shutil.copytree(origin, relocated)
    with pytest.raises(ValueError, match="storage.source_repo_root"):
        validate_completed_evaluation(
            repo_root=relocated_source,
            evidence_repo_root=relocated,
            protocol=protocol,
            protocol_digest=protocol_digest,
            plan_id=plan["plan_id"],
            plan_digest=plan_digest,
            evaluation_source_commit=source_commit,
            spec=spec,
            model_index={},
        )
    relocated_validated = validate_completed_evaluation(
        repo_root=relocated_source,
        evidence_repo_root=relocated,
        recorded_source_repo_root=ROOT,
        recorded_staging_repo_root=origin,
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan_id=plan["plan_id"],
        plan_digest=plan_digest,
        evaluation_source_commit=source_commit,
        spec=spec,
        model_index={},
    )
    assert relocated_validated["run_id"] == spec.run_id

    paths.aggregate.write_text(json.dumps({"tampered": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact SHA-256 mismatch"):
        validate_completed_evaluation(
            repo_root=ROOT,
            evidence_repo_root=origin,
            protocol=protocol,
            protocol_digest=protocol_digest,
            plan_id=plan["plan_id"],
            plan_digest=plan_digest,
            evaluation_source_commit=source_commit,
            spec=spec,
            model_index={},
        )
