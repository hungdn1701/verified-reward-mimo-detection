#!/usr/bin/env python3
"""Verify the complete immutable JWCN R1 table-grade training matrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dqn_mimo.experiments.jwcn_r1_evaluation_plan import (  # noqa: E402
    expand_evaluation_plan,
    load_evaluation_plan,
)
from dqn_mimo.experiments.jwcn_r1_training_evidence import (  # noqa: E402
    validate_training_matrix,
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
            "Validate all files, detached hashes, trace counts, variants, seeds, "
            "and source commits for the 18-model JWCN R1 training matrix."
        )
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Write an immutable validation report and detached digest after success.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_arguments(argv)
    protocol, protocol_digest = load_frozen_protocol(REPO_ROOT)
    plan, plan_digest = load_evaluation_plan(REPO_ROOT)
    runs = expand_evaluation_plan(protocol, plan)
    report = validate_training_matrix(
        repo_root=REPO_ROOT,
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan=plan,
        runs=runs,
    )
    source_commit, dirty = git_state(REPO_ROOT)
    report.update(
        {
            "plan_sha256": plan_digest,
            "validation_source_commit": source_commit,
            "validation_source_clean_before_report": not dirty,
            "complete": True,
        }
    )
    if args.write_report:
        if dirty:
            raise SystemExit("refusing to write a validation report from a dirty worktree")
        evidence_paths = prepare_evidence_tree(REPO_ROOT, protocol)
        destination = (
            evidence_paths["manifests"] / f"{plan['plan_id']}.training-evidence-validation.json"
        )
        expected_digest = destination.with_suffix(destination.suffix + ".sha256")
        report["report_path"] = destination.relative_to(REPO_ROOT).as_posix()
        report["report_digest_path"] = expected_digest.relative_to(REPO_ROOT).as_posix()
        digest_path = write_manifest_exclusive(destination, report)
        if digest_path != expected_digest:
            raise RuntimeError("unexpected validation-report digest path")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
