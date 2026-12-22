"""Frozen render contract for JWCN R1 reviewer-facing assets."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dqn_mimo.experiments.jwcn_r1_analysis import load_analysis_plan
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import (
    expand_evaluation_plan,
    load_evaluation_plan,
)
from dqn_mimo.experiments.jwcn_r1_render_plan import load_render_plan
from dqn_mimo.experiments.provenance import load_frozen_protocol, sha256_bytes


ROOT = Path(__file__).resolve().parents[1]


def _frozen_inputs():
    protocol, protocol_digest = load_frozen_protocol(ROOT)
    evaluation_plan, evaluation_plan_digest = load_evaluation_plan(ROOT)
    runs = expand_evaluation_plan(protocol, evaluation_plan)
    analysis, analysis_digest = load_analysis_plan(
        ROOT,
        protocol=protocol,
        protocol_digest=protocol_digest,
        evaluation_plan=evaluation_plan,
        evaluation_plan_digest=evaluation_plan_digest,
        runs=runs,
    )
    return (
        protocol,
        protocol_digest,
        evaluation_plan,
        evaluation_plan_digest,
        analysis,
        analysis_digest,
        runs,
    )


def _load(repo_root: Path):
    (
        protocol,
        protocol_digest,
        evaluation_plan,
        evaluation_plan_digest,
        analysis,
        analysis_digest,
        runs,
    ) = _frozen_inputs()
    return load_render_plan(
        repo_root,
        protocol=protocol,
        protocol_digest=protocol_digest,
        evaluation_plan=evaluation_plan,
        evaluation_plan_digest=evaluation_plan_digest,
        analysis_plan=analysis,
        analysis_plan_digest=analysis_digest,
        runs=runs,
    )


def _write_rehashed_plan(tmp_path: Path, plan: dict) -> None:
    config_root = tmp_path / "configs" / "jwcn_r1"
    config_root.mkdir(parents=True)
    payload = json.dumps(plan, indent=2).encode("utf-8") + b"\n"
    digest = sha256_bytes(payload)
    (config_root / "render_plan.json").write_bytes(payload)
    (config_root / "render_plan.sha256").write_text(
        f"{digest}  render_plan.json\n",
        encoding="ascii",
    )


def test_render_plan_is_hash_bound_and_retains_every_reviewer_output():
    plan, digest = _load(ROOT)

    assert digest == "a54aec3c4b89428c8936a74320d5feaf16f4cee7f32da08d4b90ae1a67880854"
    assert plan["render_id"] == "jwcn-r1-rp1-v1"
    assert (
        {item["output_id"] for item in plan["full_reviewer_exports"]}
        == {item["output_id"] for item in plan["full_reviewer_exports"]}
        == {
            "R1.2_numerical_controls",
            "R1.5_mmse_comparison",
            "R2.1_receiver_covariance_sensitivity",
            "R2.3_dynamic_load",
            "R2.4_crc_overhead",
            "R2.5_measured_work",
        }
    )
    assert plan["formatting"]["outcome_dependent_row_filtering_allowed"] is False
    assert plan["formatting"]["manual_numeric_transcription_allowed"] is False


def test_render_plan_rejects_detached_digest_mismatch(tmp_path):
    config_root = tmp_path / "configs" / "jwcn_r1"
    config_root.mkdir(parents=True)
    payload = (ROOT / "configs/jwcn_r1/render_plan.json").read_bytes()
    (config_root / "render_plan.json").write_bytes(payload + b"\n")
    (config_root / "render_plan.sha256").write_text(
        "a54aec3c4b89428c8936a74320d5feaf16f4cee7f32da08d4b90ae1a67880854  render_plan.json\n",
        encoding="ascii",
    )

    with pytest.raises(ValueError, match="render-plan digest mismatch"):
        _load(tmp_path)


def test_render_plan_rejects_outcome_dependent_selector_even_if_rehashed(tmp_path):
    plan = json.loads((ROOT / "configs/jwcn_r1/render_plan.json").read_bytes())
    plan["main_figures"][0]["row_selector"]["raw_p_value_max"] = 0.05
    _write_rehashed_plan(tmp_path, plan)

    with pytest.raises(ValueError, match="unsupported selector fields"):
        _load(tmp_path)


def test_render_plan_rejects_unplanned_policy_even_if_rehashed(tmp_path):
    plan = json.loads((ROOT / "configs/jwcn_r1/render_plan.json").read_bytes())
    plan["main_tables"][1]["row_selector"]["policy_ids"] = ["dqn_outcome_winner"]
    _write_rehashed_plan(tmp_path, plan)

    with pytest.raises(ValueError, match="no frozen run"):
        _load(tmp_path)


def test_render_plan_rejects_output_root_escape_even_if_rehashed(tmp_path):
    plan = json.loads((ROOT / "configs/jwcn_r1/render_plan.json").read_bytes())
    plan["output_roots"]["manuscript_tables"] = "../selected-results"
    _write_rehashed_plan(tmp_path, plan)

    with pytest.raises(ValueError, match="safe relative path"):
        _load(tmp_path)
