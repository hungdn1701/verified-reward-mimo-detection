"""Command-line guard tests for the JWCN R1 evaluation runner."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_jwcn_r1_evaluation.py"


def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(RUNNER), *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_exposes_policy_model_cell_budget_and_provenance_guards():
    result = _run("--help")

    assert result.returncode == 0
    for option in (
        "--policy-kind",
        "--fixed-action",
        "--model",
        "--training-seed",
        "--evaluation-seed",
        "--channel",
        "--sigma2-e",
        "--snr-db",
        "--n-tx",
        "--covariance-mode",
        "--episodes",
        "--packets-per-episode",
        "--smoke",
        "--allow-dirty",
        "--allow-smoke-model",
        "--evidence-repo-root",
        "--plan-run-id",
    ):
        assert option in result.stdout


def test_cli_rejects_ambiguous_fixed_policy_model_before_writing_artifacts():
    result = _run(
        "--policy-kind",
        "fixed",
        "--variant",
        "v8",
        "--fixed-action",
        "0",
        "--model",
        "invented.model.zip",
        "--smoke",
        "--allow-dirty",
    )

    assert result.returncode != 0
    assert "fixed policy cannot accept --model or --training-seed" in result.stderr


def test_cli_rejects_smoke_model_override_for_table_grade_run():
    result = _run(
        "--policy-kind",
        "dqn",
        "--variant",
        "v8",
        "--training-seed",
        "0",
        "--model",
        "invented.model.zip",
        "--allow-smoke-model",
    )

    assert result.returncode != 0
    assert "--allow-smoke-model is permitted only with --smoke" in result.stderr


def test_cli_requires_plan_run_id_for_every_table_grade_invocation(tmp_path):
    result = _run(
        "--policy-kind",
        "fixed",
        "--variant",
        "v8",
        "--fixed-action",
        "0",
        "--evidence-repo-root",
        str(tmp_path.resolve()),
    )

    assert result.returncode != 0
    assert "--plan-run-id is required for table-grade evaluation" in result.stderr
