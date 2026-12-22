"""Launch-receipt and full-matrix evidence contracts for JWCN R1."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

import dqn_mimo.experiments.jwcn_r1_evaluation_evidence as evidence_module
from dqn_mimo.experiments.jwcn_r1_evaluation import TrainingModelInput
from dqn_mimo.experiments.jwcn_r1_evaluation_evidence import (
    load_evaluation_launch_receipt,
    validate_evaluation_matrix,
)
from dqn_mimo.experiments.jwcn_r1_evaluation_matrix import (
    build_matrix_binding,
    required_training_model_keys,
)
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import (
    expand_evaluation_plan,
    load_evaluation_plan,
)
from dqn_mimo.experiments.provenance import (
    load_frozen_protocol,
    prepare_evidence_tree,
    write_manifest_exclusive,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_jwcn_r1_evaluation_matrix.py"


def _frozen_inputs():
    protocol, protocol_digest = load_frozen_protocol(ROOT)
    plan, plan_digest = load_evaluation_plan(ROOT)
    runs = expand_evaluation_plan(protocol, plan)
    return protocol, protocol_digest, plan, plan_digest, runs


def test_evaluation_matrix_verifier_cli_requires_evidence_root_and_exposes_report_mode():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--evidence-repo-root" in result.stdout
    assert "--write-report" in result.stdout


def test_launch_receipt_binds_execution_source_roots_and_full_budget():
    protocol, protocol_digest, plan, plan_digest, runs = _frozen_inputs()

    receipt, receipt_digest = load_evaluation_launch_receipt(
        ROOT,
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan=plan,
        plan_digest=plan_digest,
        runs=runs,
    )

    assert receipt_digest == "32876e08944990332854577ecdab03d17bba9cce8cd323c861e1006544a0cf53"
    assert receipt["evaluation_source_commit"] == "c3259c75477609601560018b46beb22abbe956c0"
    assert receipt["recorded_paths"]["source_repo_root"] == (
        "/root/dqn-mimo-jwcn-r1-c3259c7"
    )
    assert receipt["recorded_paths"]["staging_repo_root"] == (
        "/root/jwcn-r1-evaluation-staging-c3259c7"
    )
    assert receipt["matrix_launch"]["full_run_count"] == 1_392
    assert receipt["matrix_launch"]["full_packet_count"] == 6_960_000


def test_launch_receipt_rejects_byte_tamper_before_semantic_validation(tmp_path):
    protocol, protocol_digest, plan, plan_digest, runs = _frozen_inputs()
    source = ROOT / protocol["artifact_root"] / "manifests"
    target = tmp_path / protocol["artifact_root"] / "manifests"
    target.mkdir(parents=True)
    receipt_name = f"{plan['plan_id']}.evaluation-launch.json"
    (target / receipt_name).write_bytes((source / receipt_name).read_bytes() + b" ")
    (target / f"{receipt_name}.sha256").write_bytes(
        (source / f"{receipt_name}.sha256").read_bytes()
    )

    with pytest.raises(ValueError, match="detached SHA-256 mismatch"):
        load_evaluation_launch_receipt(
            tmp_path,
            protocol=protocol,
            protocol_digest=protocol_digest,
            plan=plan,
            plan_digest=plan_digest,
            runs=runs,
        )


def test_launch_receipt_rejects_semantic_tamper_even_with_fresh_digest(tmp_path):
    protocol, protocol_digest, plan, plan_digest, runs = _frozen_inputs()
    source = ROOT / protocol["artifact_root"] / "manifests"
    receipt_name = f"{plan['plan_id']}.evaluation-launch.json"
    receipt = json.loads((source / receipt_name).read_bytes())
    receipt["plan_sha256"] = "0" * 64
    target = tmp_path / protocol["artifact_root"] / "manifests" / receipt_name
    write_manifest_exclusive(target, receipt)

    with pytest.raises(ValueError, match="receipt.plan_sha256"):
        load_evaluation_launch_receipt(
            tmp_path,
            protocol=protocol,
            protocol_digest=protocol_digest,
            plan=plan,
            plan_digest=plan_digest,
            runs=runs,
        )


def _fake_model_index(runs, training_source_commit):
    result = {}
    for variant, seed in required_training_model_keys(runs):
        run_id = f"train_{variant}_seed{seed}_fixture"
        result[(variant, seed)] = TrainingModelInput(
            run_id=run_id,
            variant_id=variant,
            training_seed=seed,
            smoke=False,
            git_commit=training_source_commit,
            model_path=ROOT / "unused" / f"{run_id}.model.zip",
            manifest_path=ROOT / "unused" / f"{run_id}.manifest.json",
            model_relative_path=f"unused/{run_id}.model.zip",
            manifest_relative_path=f"unused/{run_id}.manifest.json",
            model_sha256="1" * 64,
            manifest_sha256="2" * 64,
        )
    return result


def test_full_matrix_validation_binds_receipt_matrix_and_every_run(tmp_path, monkeypatch):
    protocol, protocol_digest, plan, plan_digest, runs = _frozen_inputs()
    receipt, _ = load_evaluation_launch_receipt(
        ROOT,
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan=plan,
        plan_digest=plan_digest,
        runs=runs,
    )
    model_index = _fake_model_index(runs, plan["training_source_commit"])
    binding = build_matrix_binding(
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan=plan,
        plan_digest=plan_digest,
        evaluation_source_commit=receipt["evaluation_source_commit"],
        runs=runs,
        model_index=model_index,
    )
    manifest_root = prepare_evidence_tree(tmp_path, protocol)["manifests"]
    write_manifest_exclusive(
        manifest_root / f"{plan['plan_id']}.evaluation-matrix.json",
        binding,
    )

    validated_calls = []

    def validate_run(**kwargs):
        validated_calls.append(kwargs)
        return {
            "run_id": kwargs["spec"].run_id,
            "sha256": {"aggregate": "3" * 64, "dependencies": "4" * 64, "raw": "5" * 64},
        }

    def manifest_digest(_root, _protocol, run_id):
        return hashlib.sha256(run_id.encode("ascii")).hexdigest()

    monkeypatch.setattr(evidence_module, "discover_training_models", lambda *args, **kwargs: model_index)
    monkeypatch.setattr(evidence_module, "validate_completed_evaluation", validate_run)
    monkeypatch.setattr(evidence_module, "_validated_manifest_digest", manifest_digest)

    report = validate_evaluation_matrix(
        repo_root=ROOT,
        evidence_repo_root=tmp_path,
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan=plan,
        plan_digest=plan_digest,
        runs=runs,
    )

    assert report["complete"] is True
    assert report["run_count"] == 1_392
    assert report["packet_count"] == 6_960_000
    assert report["model_count"] == 18
    assert len(report["runs"]) == len(runs)
    assert len(validated_calls) == len(runs)
    assert all(
        call["recorded_source_repo_root"] == "/root/dqn-mimo-jwcn-r1-c3259c7"
        and call["recorded_staging_repo_root"]
        == "/root/jwcn-r1-evaluation-staging-c3259c7"
        for call in validated_calls
    )
    assert len(report["run_manifest_inventory_sha256"]) == 64
