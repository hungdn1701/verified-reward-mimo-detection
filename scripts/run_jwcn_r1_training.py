#!/usr/bin/env python3
"""Train one frozen JWCN R1 DQN family/seed with immutable evidence."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import asdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dqn_mimo.experiments.jwcn_r1_training import (  # noqa: E402
    TrainingTrace,
    TrainingTraceCallback,
    create_protocol_dqn,
    dqn_kwargs,
    make_training_environment,
    set_global_seed,
    training_variants,
    validate_training_request,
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


def _run_id(value: str | None, variant: str, seed: int) -> str:
    if value is None:
        timestamp = utc_now().replace("-", "").replace(":", "")
        value = f"train_{variant}_seed{seed}_{timestamp}"
    if not RUN_ID_PATTERN.fullmatch(value):
        raise ValueError("run_id must use 1-128 ASCII letters, digits, '.', '_', or '-'")
    return value


def main(argv: list[str] | None = None) -> int:
    protocol, protocol_digest = load_frozen_protocol(REPO_ROOT)
    variants = training_variants(protocol)

    parser = argparse.ArgumentParser(description="Provenance-complete JWCN R1 DQN training runner")
    parser.add_argument("--variant", required=True, choices=tuple(variants))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--run-id")
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Allow a reduced timestep budget and mark all outputs non-table-grade.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allowed only for smoke runs; table-grade runs require a clean worktree.",
    )
    args = parser.parse_args(argv)

    if args.allow_dirty and not args.smoke:
        parser.error("--allow-dirty is permitted only with --smoke")
    expected_timesteps = int(protocol["training"]["timesteps_per_seed"])
    timesteps = (
        int(args.timesteps)
        if args.timesteps is not None
        else (64 if args.smoke else expected_timesteps)
    )
    validate_training_request(
        protocol,
        seed=args.seed,
        timesteps=timesteps,
        smoke=args.smoke,
    )

    commit, dirty = git_state(REPO_ROOT)
    if dirty and not args.allow_dirty:
        raise SystemExit(
            "Refusing a dirty worktree. Commit source changes first, or use "
            "--smoke --allow-dirty for a non-table-grade check."
        )

    variant = variants[args.variant]
    run_id = _run_id(args.run_id, variant.variant_id, args.seed)
    evidence_paths = prepare_evidence_tree(REPO_ROOT, protocol)
    model_path = evidence_paths["raw"] / f"{run_id}.model.zip"
    raw_path = evidence_paths["raw"] / f"{run_id}.training.json"
    aggregate_path = evidence_paths["aggregate"] / f"{run_id}.json"
    dependency_path = evidence_paths["manifests"] / f"{run_id}.dependencies.txt"
    manifest_path = evidence_paths["manifests"] / f"{run_id}.manifest.json"
    expected_outputs = (
        model_path,
        raw_path,
        aggregate_path,
        dependency_path,
        manifest_path,
        manifest_path.with_suffix(".json.sha256"),
    )
    existing = [path for path in expected_outputs if path.exists()]
    if existing:
        raise FileExistsError(f"immutable run outputs already exist: {existing}")

    set_global_seed(args.seed)
    environment = make_training_environment(protocol, variant)
    environment.reset(seed=args.seed)
    agent = create_protocol_dqn(
        environment,
        protocol,
        seed=args.seed,
        verbose=args.verbose,
    )
    trace = TrainingTrace(n_actions=int(environment.action_space.n))
    callback = TrainingTraceCallback(trace)
    start_utc = utc_now()
    try:
        agent.learn(
            total_timesteps=timesteps,
            callback=callback,
            progress_bar=False,
        )
        agent.save(model_path)
    finally:
        environment.close()
    end_utc = utc_now()

    variant_payload = asdict(variant)
    config = {
        "variant": variant_payload,
        "training_seed": int(args.seed),
        "timesteps": timesteps,
        "episode_steps": int(protocol["training"]["episode_steps"]),
        "system": {
            "n_rx": int(protocol["system"]["n_rx"]),
            "n_code": int(protocol["training"]["load_training"]["codeword_bits_fixed"]),
            "channel_models": list(protocol["system"]["channel_models"]),
            "sigma2_e_range": [
                float(protocol["system"]["training_sigma2_e"]["low"]),
                float(protocol["system"]["training_sigma2_e"]["high"]),
            ],
            "snr_db_range": [
                float(protocol["system"]["training_snr_db"]["low"]),
                float(protocol["system"]["training_snr_db"]["high"]),
            ],
            "covariance_mode": "diagonal",
        },
        "dqn": dqn_kwargs(protocol),
    }
    raw_payload = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_digest,
        "run_id": run_id,
        "run_kind": "dqn_training",
        "smoke": bool(args.smoke),
        "config": config,
        "trace": trace.as_dict(),
    }
    aggregate_payload = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_digest,
        "run_id": run_id,
        "run_kind": "dqn_training",
        "smoke": bool(args.smoke),
        "config": config,
        "summary": trace.summary(),
    }
    dependencies = dependency_snapshot()
    write_bytes_exclusive(raw_path, canonical_json_bytes(raw_payload))
    write_bytes_exclusive(aggregate_path, canonical_json_bytes(aggregate_payload))
    write_bytes_exclusive(dependency_path, dependencies)

    manifest = build_run_manifest(
        protocol=protocol,
        git_commit=commit,
        dirty_worktree=dirty,
        command=current_command(),
        start_utc=start_utc,
        end_utc=end_utc,
        training_seed=int(args.seed),
        evaluation_seed=None,
        cell=config,
        packet_counts={
            "attempted": timesteps,
            "completed": trace.total_steps,
            "completed_episodes": len(trace.episodes),
        },
        artifacts={
            "aggregate": aggregate_path,
            "dependencies": dependency_path,
            "model": model_path,
            "raw": raw_path,
        },
        dependency_snapshot=dependencies,
    )
    manifest.update(
        {
            "run_id": run_id,
            "run_kind": "dqn_training",
            "smoke": bool(args.smoke),
            "protocol_sha256": protocol_digest,
            "artifact_paths": {
                "aggregate": aggregate_path.relative_to(REPO_ROOT).as_posix(),
                "dependencies": dependency_path.relative_to(REPO_ROOT).as_posix(),
                "model": model_path.relative_to(REPO_ROOT).as_posix(),
                "raw": raw_path.relative_to(REPO_ROOT).as_posix(),
            },
        }
    )
    digest_path = write_manifest_exclusive(manifest_path, manifest)

    print(f"model={model_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"raw={raw_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"aggregate={aggregate_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"manifest={manifest_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"manifest_sha256={digest_path.read_text(encoding='utf-8').split()[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
