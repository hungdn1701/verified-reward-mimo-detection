#!/usr/bin/env python3
"""Validate and analyze the complete immutable JWCN R1 evaluation matrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dqn_mimo.experiments.jwcn_r1_analysis import load_analysis_plan  # noqa: E402
from dqn_mimo.experiments.jwcn_r1_analysis_pipeline import (  # noqa: E402
    build_analysis_report,
    load_semantic_evaluation_records,
)
from dqn_mimo.experiments.jwcn_r1_evaluation_evidence import (  # noqa: E402
    validate_evaluation_matrix,
)
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import (  # noqa: E402
    expand_evaluation_plan,
    load_evaluation_plan,
)
from dqn_mimo.experiments.provenance import (  # noqa: E402
    canonical_json_bytes,
    git_state,
    load_frozen_protocol,
    sha256_bytes,
    write_manifest_exclusive,
)


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Revalidate all 1,392 JWCN R1 runs, rederive endpoints from packet-level "
            "raw evidence, and build the frozen seed-aware reviewer analysis."
        )
    )
    parser.add_argument(
        "--evidence-repo-root",
        required=True,
        type=Path,
        help="Absolute root containing the protocol-relative evaluation evidence tree.",
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help=(
            "Write the canonical report and detached digest under paper_assets. "
            "Allowed only after evidence is reconciled into this clean repository."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_arguments(argv)
    evidence_root = args.evidence_repo_root
    if not evidence_root.is_absolute():
        raise ValueError("evidence-repo-root must be absolute")
    evidence_root = evidence_root.resolve()
    source_commit, dirty = git_state(REPO_ROOT)
    if dirty:
        raise RuntimeError("analysis requires a clean source repository")

    protocol, protocol_digest = load_frozen_protocol(REPO_ROOT)
    evaluation_plan, evaluation_plan_digest = load_evaluation_plan(REPO_ROOT)
    runs = expand_evaluation_plan(protocol, evaluation_plan)
    analysis_plan, analysis_plan_digest = load_analysis_plan(
        REPO_ROOT,
        protocol=protocol,
        protocol_digest=protocol_digest,
        evaluation_plan=evaluation_plan,
        evaluation_plan_digest=evaluation_plan_digest,
        runs=runs,
    )
    matrix_validation = validate_evaluation_matrix(
        repo_root=REPO_ROOT,
        evidence_repo_root=evidence_root,
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan=evaluation_plan,
        plan_digest=evaluation_plan_digest,
        runs=runs,
    )
    records = load_semantic_evaluation_records(
        evidence_repo_root=evidence_root,
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan_id=str(evaluation_plan["plan_id"]),
        plan_digest=evaluation_plan_digest,
        runs=runs,
        matrix_validation=matrix_validation,
    )
    report = build_analysis_report(
        records,
        analysis_plan=analysis_plan,
        analysis_plan_digest=analysis_plan_digest,
        protocol=protocol,
        protocol_digest=protocol_digest,
        evaluation_plan_id=str(evaluation_plan["plan_id"]),
        evaluation_plan_digest=evaluation_plan_digest,
        matrix_validation=matrix_validation,
        analysis_source_commit=source_commit,
    )
    report_digest = sha256_bytes(canonical_json_bytes(report))
    output_path = None
    digest_path = None
    if args.write_report:
        if evidence_root != REPO_ROOT.resolve():
            raise RuntimeError(
                "--write-report requires evidence reconciled into the source repository"
            )
        output_path = (
            REPO_ROOT
            / str(protocol["artifact_root"])
            / "paper_assets"
            / f"{analysis_plan['analysis_id']}.analysis.json"
        )
        digest_path = write_manifest_exclusive(output_path, report)
        detached = digest_path.read_text(encoding="ascii").split()
        if not detached or detached[0].lower() != report_digest:
            raise RuntimeError("analysis report detached digest mismatch after write")

    print(
        json.dumps(
            {
                "analysis_id": analysis_plan["analysis_id"],
                "analysis_plan_sha256": analysis_plan_digest,
                "analysis_source_commit": source_commit,
                "complete": report["complete"],
                "run_count": report["run_count"],
                "episode_cluster_count": report["episode_cluster_count"],
                "packet_count": report["packet_count"],
                "primary_hypothesis_count": report["primary_hypothesis_family"]["hypothesis_count"],
                "reviewer_output_count": len(report["reviewer_outputs"]),
                "report_sha256": report_digest,
                "report_path": (
                    output_path.relative_to(REPO_ROOT).as_posix()
                    if output_path is not None
                    else None
                ),
                "digest_path": (
                    digest_path.relative_to(REPO_ROOT).as_posix()
                    if digest_path is not None
                    else None
                ),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
