#!/usr/bin/env python3
"""Select and optionally write immutable JWCN R1 reviewer paper assets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dqn_mimo.experiments.jwcn_r1_analysis import load_analysis_plan  # noqa: E402
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import (  # noqa: E402
    expand_evaluation_plan,
    load_evaluation_plan,
)
from dqn_mimo.experiments.jwcn_r1_paper_assets import (  # noqa: E402
    build_render_bundle,
    load_bound_analysis_report,
    write_render_bundle,
)
from dqn_mimo.experiments.jwcn_r1_render_plan import load_render_plan  # noqa: E402
from dqn_mimo.experiments.provenance import (  # noqa: E402
    git_state,
    load_frozen_protocol,
)


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the complete hash-bound JWCN analysis report and frozen "
            "outcome-independent selectors. The default is read-only."
        )
    )
    parser.add_argument(
        "--write-assets",
        action="store_true",
        help=(
            "Write the immutable JSON/CSV selection tree and SHA-256 inventory. "
            "Existing destinations are never overwritten."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_arguments(argv)
    source_commit, dirty = git_state(REPO_ROOT)
    if dirty:
        raise RuntimeError("paper-asset rendering requires a clean source repository")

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
    render_plan, render_plan_digest = load_render_plan(
        REPO_ROOT,
        protocol=protocol,
        protocol_digest=protocol_digest,
        evaluation_plan=evaluation_plan,
        evaluation_plan_digest=evaluation_plan_digest,
        analysis_plan=analysis_plan,
        analysis_plan_digest=analysis_plan_digest,
        runs=runs,
    )
    report, report_digest, report_path = load_bound_analysis_report(
        REPO_ROOT,
        protocol=protocol,
        analysis_plan=analysis_plan,
    )
    bundle = build_render_bundle(
        render_plan,
        render_plan_digest=render_plan_digest,
        report=report,
        report_digest=report_digest,
        render_source_commit=source_commit,
    )

    output_root = None
    manifest_path = None
    if args.write_assets:
        output_root, manifest_path = write_render_bundle(
            REPO_ROOT,
            plan=render_plan,
            bundle=bundle,
        )
    summary = {
        "render_id": bundle["render_id"],
        "render_plan_sha256": render_plan_digest,
        "render_source_commit": source_commit,
        "analysis_report_path": report_path.relative_to(REPO_ROOT).as_posix(),
        "analysis_report_sha256": report_digest,
        "full_reviewer_output_count": len(bundle["full_reviewer_exports"]),
        "main_table_selected_counts": {
            asset["asset_id"]: asset["selected_count"] for asset in bundle["main_tables"]
        },
        "main_figure_selected_counts": {
            asset["asset_id"]: asset["selected_count"] for asset in bundle["main_figures"]
        },
        "write_requested": bool(args.write_assets),
        "output_root": (
            output_root.relative_to(REPO_ROOT).as_posix() if output_root is not None else None
        ),
        "manifest_path": (
            manifest_path.relative_to(REPO_ROOT).as_posix() if manifest_path is not None else None
        ),
        "complete": True,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
