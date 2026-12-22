"""Frozen analysis contract for the JWCN R1 reviewer-facing outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dqn_mimo.experiments.jwcn_r1_analysis import load_analysis_plan
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import (
    expand_evaluation_plan,
    load_evaluation_plan,
)
from dqn_mimo.experiments.provenance import load_frozen_protocol, sha256_bytes


ROOT = Path(__file__).resolve().parents[1]


def _frozen_inputs():
    protocol, protocol_digest = load_frozen_protocol(ROOT)
    evaluation_plan, evaluation_plan_digest = load_evaluation_plan(ROOT)
    runs = expand_evaluation_plan(protocol, evaluation_plan)
    return protocol, protocol_digest, evaluation_plan, evaluation_plan_digest, runs


def test_analysis_plan_is_hash_bound_to_protocol_evaluation_and_all_primary_runs():
    protocol, protocol_digest, evaluation_plan, evaluation_plan_digest, runs = _frozen_inputs()

    analysis, digest = load_analysis_plan(
        ROOT,
        protocol=protocol,
        protocol_digest=protocol_digest,
        evaluation_plan=evaluation_plan,
        evaluation_plan_digest=evaluation_plan_digest,
        runs=runs,
    )

    assert digest == "793d2d61e68010ebe173f7000f31be63a4570b77fbaa99fea41b046af47de77b"
    assert analysis["analysis_id"] == "jwcn-r1-a1-v1"
    assert len(analysis["primary_hypothesis_family"]["cells"]) == 6
    assert analysis["estimation"]["bootstrap_replicates"] == 10_000
    assert analysis["estimation"]["bootstrap_seed"] == 2_082_786_093
    assert analysis["evidence_gate"]["complete_evaluation_matrix_required"] is True
    assert analysis["evidence_gate"]["manual_numeric_transcription_allowed"] is False


def test_analysis_plan_rejects_detached_digest_mismatch(tmp_path):
    protocol, protocol_digest, evaluation_plan, evaluation_plan_digest, runs = _frozen_inputs()
    config_root = tmp_path / "configs" / "jwcn_r1"
    config_root.mkdir(parents=True)
    payload = (ROOT / "configs/jwcn_r1/analysis_plan.json").read_bytes()
    (config_root / "analysis_plan.json").write_bytes(payload + b"\n")
    (config_root / "analysis_plan.sha256").write_text(
        "793d2d61e68010ebe173f7000f31be63a4570b77fbaa99fea41b046af47de77b  analysis_plan.json\n",
        encoding="ascii",
    )

    with pytest.raises(ValueError, match="analysis-plan digest mismatch"):
        load_analysis_plan(
            tmp_path,
            protocol=protocol,
            protocol_digest=protocol_digest,
            evaluation_plan=evaluation_plan,
            evaluation_plan_digest=evaluation_plan_digest,
            runs=runs,
        )


def test_analysis_plan_rejects_semantic_tamper_even_with_rehashed_sidecar(tmp_path):
    protocol, protocol_digest, evaluation_plan, evaluation_plan_digest, runs = _frozen_inputs()
    config_root = tmp_path / "configs" / "jwcn_r1"
    config_root.mkdir(parents=True)
    analysis = json.loads((ROOT / "configs/jwcn_r1/analysis_plan.json").read_bytes())
    analysis["primary_hypothesis_family"]["left_policy"]["variant"] = "unplanned_variant"
    payload = json.dumps(analysis, indent=2).encode("utf-8") + b"\n"
    digest = sha256_bytes(payload)
    (config_root / "analysis_plan.json").write_bytes(payload)
    (config_root / "analysis_plan.sha256").write_text(
        f"{digest}  analysis_plan.json\n",
        encoding="ascii",
    )

    with pytest.raises(ValueError, match="left_policy has no complete frozen run set"):
        load_analysis_plan(
            tmp_path,
            protocol=protocol,
            protocol_digest=protocol_digest,
            evaluation_plan=evaluation_plan,
            evaluation_plan_digest=evaluation_plan_digest,
            runs=runs,
        )


def test_analysis_plan_rejects_unknown_reviewer_group_even_with_valid_digest(tmp_path):
    protocol, protocol_digest, evaluation_plan, evaluation_plan_digest, runs = _frozen_inputs()
    config_root = tmp_path / "configs" / "jwcn_r1"
    config_root.mkdir(parents=True)
    analysis = json.loads((ROOT / "configs/jwcn_r1/analysis_plan.json").read_bytes())
    analysis["reviewer_outputs"][0]["evaluation_groups"] = ["outcome_selected_group"]
    payload = json.dumps(analysis, indent=2).encode("utf-8") + b"\n"
    digest = sha256_bytes(payload)
    (config_root / "analysis_plan.json").write_bytes(payload)
    (config_root / "analysis_plan.sha256").write_text(
        f"{digest}  analysis_plan.json\n",
        encoding="ascii",
    )

    with pytest.raises(ValueError, match="unknown evaluation groups"):
        load_analysis_plan(
            tmp_path,
            protocol=protocol,
            protocol_digest=protocol_digest,
            evaluation_plan=evaluation_plan,
            evaluation_plan_digest=evaluation_plan_digest,
            runs=runs,
        )
