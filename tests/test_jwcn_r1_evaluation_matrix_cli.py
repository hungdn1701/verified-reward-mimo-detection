"""CLI contract for the resumable JWCN R1 evaluation-matrix launcher."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import scripts.launch_jwcn_r1_evaluation as launcher


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "launch_jwcn_r1_evaluation.py"


def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_exposes_resume_concurrency_and_frozen_plan_selectors():
    result = _run("--help")

    assert result.returncode == 0, result.stderr
    for option in (
        "--evidence-repo-root",
        "--max-workers",
        "--log-dir",
        "--dry-run",
        "--group",
        "--select-run-id",
    ):
        assert option in result.stdout


def test_dry_run_is_read_only_and_reports_validated_model_inventory(tmp_path):
    staging = (tmp_path / "staging").resolve()
    result = _run(
        "--evidence-repo-root",
        str(staging),
        "--group",
        "crc_overhead",
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["plan_id"] == "jwcn-r1-e1-v1"
    assert report["full_run_count"] == 1392
    assert 0 < report["selected_run_count"] < report["full_run_count"]
    assert report["selected_packet_count"] == report["selected_run_count"] * 5000
    assert report["model_ready"] is True
    assert report["model_error"] is None
    assert report["evidence_error_count"] == 0
    assert report["ready_for_launch"] is report["source_clean"]
    assert report["pending_run_count"] == report["selected_run_count"]
    assert not staging.exists()


def test_missing_model_error_keeps_dry_run_launch_gate_closed(tmp_path, monkeypatch):
    protocol, protocol_digest = launcher.load_frozen_protocol(ROOT)
    plan, plan_digest = launcher.load_evaluation_plan(ROOT)
    all_runs = launcher.expand_evaluation_plan(protocol, plan)
    selected = launcher._select_runs(
        all_runs,
        groups=("crc_overhead",),
        run_ids=(),
    )
    staging = (tmp_path / "staging").resolve()

    def report_missing_models(*args, **kwargs):
        raise ValueError("missing table-grade training models: fixture")

    monkeypatch.setattr(launcher, "discover_training_models", report_missing_models)
    report = launcher._dry_run_report(
        all_runs=all_runs,
        selected=selected,
        evidence_repo_root=staging,
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan=plan,
        plan_digest=plan_digest,
        source_commit="a" * 40,
        dirty=False,
    )

    assert report["model_ready"] is False
    assert "missing table-grade training models" in report["model_error"]
    assert report["ready_for_launch"] is False
    assert report["pending_run_count"] == report["selected_run_count"]
    assert not staging.exists()
