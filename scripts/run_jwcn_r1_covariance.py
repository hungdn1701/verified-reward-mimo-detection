#!/usr/bin/env python3
"""Run the frozen JWCN R1 Gaussian/QPSK covariance diagnostic."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dqn_mimo.experiments.covariance_diagnostic import (  # noqa: E402
    aggregate_diagnostic_rows,
    run_covariance_grid,
    validate_covariance_budget,
)
from dqn_mimo.experiments.provenance import (  # noqa: E402
    build_run_manifest,
    canonical_json_bytes,
    current_command,
    dependency_snapshot,
    git_state,
    load_frozen_protocol,
    prepare_evidence_tree,
    utc_now,
    write_bytes_exclusive,
    write_manifest_exclusive,
)


RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _run_id(value: str | None, evaluation_seed: int) -> str:
    if value is None:
        timestamp = utc_now().replace("-", "").replace(":", "")
        value = f"covariance_seed{evaluation_seed}_{timestamp}"
    if not RUN_ID_PATTERN.fullmatch(value):
        raise ValueError("run_id must use 1-128 ASCII letters, digits, '.', '_', or '-'")
    return value


def _channels(value: str, declared: list[str]) -> tuple[str, ...]:
    selected = tuple(item.strip() for item in value.split(",") if item.strip())
    return selected or tuple(declared)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Provenance-complete JWCN R1 covariance diagnostic"
    )
    parser.add_argument("--channels", default="")
    parser.add_argument("--channel-realizations", type=int)
    parser.add_argument("--input-samples", type=int)
    parser.add_argument("--evaluation-seed", type=int, default=10_001)
    parser.add_argument("--snr-db", type=float)
    parser.add_argument("--run-id")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Allow smaller realization/sample budgets while retaining declared cells.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allowed only for smoke runs; table-grade runs require a clean worktree.",
    )
    parser.add_argument(
        "--omit-matrices",
        action="store_true",
        help="Reduce smoke output size; table-grade raw evidence always stores matrices.",
    )
    args = parser.parse_args(argv)

    if args.allow_dirty and not args.smoke:
        parser.error("--allow-dirty is permitted only with --smoke")
    if args.omit_matrices and not args.smoke:
        parser.error("--omit-matrices is permitted only with --smoke")

    protocol, protocol_digest = load_frozen_protocol(REPO_ROOT)
    declared_channels = list(protocol["system"]["channel_models"])
    selected_channels = _channels(args.channels, declared_channels)
    diagnostic = protocol["covariance_diagnostic"]
    channel_realizations = (
        int(args.channel_realizations)
        if args.channel_realizations is not None
        else int(diagnostic["channel_realizations_per_cell"])
    )
    input_samples = (
        int(args.input_samples)
        if args.input_samples is not None
        else int(diagnostic["input_samples_per_channel"])
    )
    snr_db = (
        float(args.snr_db)
        if args.snr_db is not None
        else float(protocol["evaluation"]["primary_snr_db"])
    )
    validate_covariance_budget(
        protocol,
        channels=selected_channels,
        channel_realizations=channel_realizations,
        input_samples=input_samples,
        evaluation_seed=args.evaluation_seed,
        snr_db=snr_db,
        smoke=args.smoke,
    )

    commit, dirty = git_state(REPO_ROOT)
    if dirty and not args.allow_dirty:
        raise SystemExit(
            "Refusing a dirty worktree. Commit source changes first, or use "
            "--smoke --allow-dirty for a non-table-grade check."
        )

    run_id = _run_id(args.run_id, args.evaluation_seed)
    evidence_paths = prepare_evidence_tree(REPO_ROOT, protocol)
    raw_path = evidence_paths["raw"] / f"{run_id}.json"
    aggregate_path = evidence_paths["aggregate"] / f"{run_id}.json"
    dependency_path = evidence_paths["manifests"] / f"{run_id}.dependencies.txt"
    manifest_path = evidence_paths["manifests"] / f"{run_id}.manifest.json"
    expected_outputs = (
        raw_path,
        aggregate_path,
        dependency_path,
        manifest_path,
        manifest_path.with_suffix(".json.sha256"),
    )
    existing = [path for path in expected_outputs if path.exists()]
    if existing:
        raise FileExistsError(f"immutable run outputs already exist: {existing}")

    start_utc = utc_now()
    rows = run_covariance_grid(
        channels=selected_channels,
        n_rx=int(protocol["system"]["n_rx"]),
        n_tx=int(protocol["system"]["primary_n_tx"]),
        snr_db=snr_db,
        channel_realizations=channel_realizations,
        input_samples=input_samples,
        evaluation_seed=args.evaluation_seed,
        include_matrices=not args.omit_matrices,
    )
    aggregate = aggregate_diagnostic_rows(rows)
    end_utc = utc_now()

    config = {
        "channels": list(selected_channels),
        "n_rx": int(protocol["system"]["n_rx"]),
        "n_tx": int(protocol["system"]["primary_n_tx"]),
        "snr_db": snr_db,
        "noise_variance": float(10.0 ** (-snr_db / 10.0)),
        "channel_realizations_per_cell": channel_realizations,
        "input_samples_per_channel": input_samples,
        "evaluation_seed": int(args.evaluation_seed),
        "matched_gaussian_and_qpsk_second_moments": True,
        "matrices_included": not args.omit_matrices,
    }
    raw_payload = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_digest,
        "run_id": run_id,
        "run_kind": "covariance_diagnostic",
        "smoke": bool(args.smoke),
        "config": config,
        "rows": rows,
    }
    aggregate_payload = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_digest,
        "run_id": run_id,
        "run_kind": "covariance_diagnostic",
        "smoke": bool(args.smoke),
        "config": config,
        "summary": aggregate,
    }
    dependencies = dependency_snapshot()
    write_bytes_exclusive(raw_path, canonical_json_bytes(raw_payload))
    write_bytes_exclusive(aggregate_path, canonical_json_bytes(aggregate_payload))
    write_bytes_exclusive(dependency_path, dependencies)

    packet_counts = {
        "channel_realizations": len(rows),
        "input_vectors_per_distribution": len(rows) * input_samples,
        "quantized_vectors_total": 2 * len(rows) * input_samples,
    }
    manifest = build_run_manifest(
        protocol=protocol,
        git_commit=commit,
        dirty_worktree=dirty,
        command=current_command(),
        start_utc=start_utc,
        end_utc=end_utc,
        training_seed=None,
        evaluation_seed=int(args.evaluation_seed),
        cell=config,
        packet_counts=packet_counts,
        artifacts={
            "aggregate": aggregate_path,
            "dependencies": dependency_path,
            "raw": raw_path,
        },
        dependency_snapshot=dependencies,
    )
    manifest.update(
        {
            "run_id": run_id,
            "run_kind": "covariance_diagnostic",
            "smoke": bool(args.smoke),
            "protocol_sha256": protocol_digest,
            "artifact_paths": {
                "aggregate": aggregate_path.relative_to(REPO_ROOT).as_posix(),
                "dependencies": dependency_path.relative_to(REPO_ROOT).as_posix(),
                "raw": raw_path.relative_to(REPO_ROOT).as_posix(),
            },
        }
    )
    digest_path = write_manifest_exclusive(manifest_path, manifest)

    print(f"raw={raw_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"aggregate={aggregate_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"manifest={manifest_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"manifest_sha256={digest_path.read_text(encoding='utf-8').split()[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
