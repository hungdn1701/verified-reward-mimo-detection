#!/usr/bin/env python3
"""Verify the complete immutable JWCN R1 table-grade evaluation matrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dqn_mimo.experiments.jwcn_r1_evaluation_evidence import (  # noqa: E402
    validate_evaluation_matrix,
)
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import (  # noqa: E402
    expand_evaluation_plan,
    load_evaluation_plan,
)
from dqn_mimo.experiments.provenance import (  # noqa: E402
    git_state,
    load_frozen_protocol,
    prepare_evidence_tree,
    write_manifest_exclusive,
)


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the launch receipt, matrix binding, detached hashes, exact "
            "plan coordinates, and all 1,392 JWCN R1 evaluation output sets."
        )
    )
    parser.add_argument(
        "--evidence-repo-root",
        type=Path,
        required=True,
        help="Absolute root containing the protocol-relative evaluation evidence tree.",
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help=(
            "Write an immutable validation report and detached digest after the "
            "evidence has been reconciled into this clean repository."
        ),
    )
    args = parser.parse_args(argv)
    if not args.evidence_repo_root.is_absolute():
        parser.error("--evidence-repo-root must be absolute")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_arguments(argv)
    evidence_root = args.evidence_repo_root.resolve()
    protocol, protocol_digest = load_frozen_protocol(REPO_ROOT)
    plan, plan_digest = load_evaluation_plan(REPO_ROOT)
    runs = expand_evaluation_plan(protocol, plan)
    report = validate_evaluation_matrix(
        repo_root=REPO_ROOT,
        evidence_repo_root=evidence_root,
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan=plan,
        plan_digest=plan_digest,
        runs=runs,
    )
    source_commit, dirty = git_state(REPO_ROOT)
    report.update(
        {
            "validation_source_commit": source_commit,
            "validation_source_clean_before_report": not dirty,
            "validated_evidence_repo_root": str(evidence_root),
        }
    )
    if args.write_report:
        if dirty:
            raise SystemExit("refusing to write a validation report from a dirty worktree")
        if evidence_root != REPO_ROOT.resolve():
            raise SystemExit(
                "refusing final validation report before evidence is reconciled into the repository"
            )
        evidence_paths = prepare_evidence_tree(REPO_ROOT, protocol)
        destination = (
            evidence_paths["manifests"]
            / f"{plan['plan_id']}.evaluation-evidence-validation.json"
        )
        expected_digest = destination.with_suffix(destination.suffix + ".sha256")
        report["report_path"] = destination.relative_to(REPO_ROOT).as_posix()
        report["report_digest_path"] = expected_digest.relative_to(REPO_ROOT).as_posix()
        digest_path = write_manifest_exclusive(destination, report)
        if digest_path != expected_digest:
            raise RuntimeError("unexpected evaluation validation-report digest path")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
