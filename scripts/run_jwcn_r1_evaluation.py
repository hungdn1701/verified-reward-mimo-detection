#!/usr/bin/env python3
"""Evaluate one frozen JWCN R1 policy/cell with immutable raw evidence."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from stable_baselines3 import DQN  # noqa: E402

from dqn_mimo.experiments.jwcn_r1_evaluation import (  # noqa: E402
    EvaluationCell,
    EvaluationPolicySpec,
    build_evaluation_cell,
    build_policy_spec,
    controller_inference_work,
    make_evaluation_environment,
    resolve_evidence_repo_root,
    run_policy_evaluation,
    validate_evaluation_request,
    validate_training_model,
)
from dqn_mimo.experiments.jwcn_r1_training import training_variants  # noqa: E402
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import (  # noqa: E402
    expand_evaluation_plan,
    find_plan_run,
    load_evaluation_plan,
    validate_plan_invocation,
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


def _float_slug(value: float) -> str:
    return format(float(value), "g").replace("-", "m").replace(".", "p")


def _run_id(
    value: str | None,
    *,
    policy: EvaluationPolicySpec,
    cell: EvaluationCell,
    evaluation_seed: int,
) -> str:
    if value is None:
        timestamp = utc_now().replace("-", "").replace(":", "")
        value = (
            f"eval_{policy.policy_id}_{cell.channel_model}"
            f"_s{_float_slug(cell.sigma2_e)}_snr{_float_slug(cell.snr_db)}"
            f"_k{cell.n_tx}_{cell.covariance_mode}_eseed{evaluation_seed}_{timestamp}"
        )
    if not RUN_ID_PATTERN.fullmatch(value):
        raise ValueError("run_id must use 1-128 ASCII letters, digits, '.', '_', or '-'")
    return value


def _parse_arguments(
    argv: list[str] | None,
    *,
    variants: tuple[str, ...],
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Provenance-complete matched-stream JWCN R1 policy evaluation"
    )
    parser.add_argument("--policy-kind", required=True, choices=("fixed", "dqn"))
    parser.add_argument("--variant", required=True, choices=variants)
    parser.add_argument("--fixed-action", type=int, choices=range(5))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--training-seed", type=int)
    parser.add_argument("--evaluation-seed", type=int, default=10_001)
    parser.add_argument(
        "--channel",
        choices=("rayleigh", "umi_nlos", "umi_los"),
        default="rayleigh",
    )
    parser.add_argument("--sigma2-e", type=float, default=0.1)
    parser.add_argument("--snr-db", type=float, default=5.0)
    parser.add_argument("--n-tx", type=int, default=8)
    parser.add_argument(
        "--covariance-mode",
        choices=("diagonal", "colored", "scalar"),
        default="diagonal",
    )
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--packets-per-episode", type=int)
    parser.add_argument("--run-id")
    parser.add_argument(
        "--plan-run-id",
        help="Frozen evaluation-plan run ID; required for every table-grade run.",
    )
    parser.add_argument(
        "--evidence-repo-root",
        type=Path,
        help=(
            "Absolute staging root outside the source repository; required for "
            "table-grade runs. The frozen artifact_root is created below it."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Allow reduced evaluation budgets and mark outputs non-table-grade.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allowed only for smoke runs; table-grade runs require a clean worktree.",
    )
    parser.add_argument(
        "--allow-smoke-model",
        action="store_true",
        help="Allow a smoke checkpoint only when the evaluation itself is a smoke run.",
    )
    args = parser.parse_args(argv)

    if args.allow_dirty and not args.smoke:
        parser.error("--allow-dirty is permitted only with --smoke")
    if args.allow_smoke_model and not args.smoke:
        parser.error("--allow-smoke-model is permitted only with --smoke")
    if not args.smoke and args.plan_run_id is None:
        parser.error("--plan-run-id is required for table-grade evaluation")
    if not args.smoke and args.run_id is not None:
        parser.error("--run-id is permitted only with --smoke; table-grade uses --plan-run-id")
    if args.policy_kind == "fixed":
        if args.model is not None or args.training_seed is not None:
            parser.error("fixed policy cannot accept --model or --training-seed")
        if args.fixed_action is None:
            parser.error("fixed policy requires --fixed-action")
    else:
        if args.fixed_action is not None:
            parser.error("DQN policy cannot accept --fixed-action")
        if args.model is None or args.training_seed is None:
            parser.error("DQN policy requires both --model and --training-seed")
    return args


def main(argv: list[str] | None = None) -> int:
    protocol, protocol_digest = load_frozen_protocol(REPO_ROOT)
    variants = training_variants(protocol)
    args = _parse_arguments(argv, variants=tuple(variants))

    evaluation = protocol["evaluation"]
    episodes = (
        int(args.episodes)
        if args.episodes is not None
        else (2 if args.smoke else int(evaluation["episodes_per_seed_cell"]))
    )
    packets_per_episode = (
        int(args.packets_per_episode)
        if args.packets_per_episode is not None
        else (3 if args.smoke else int(evaluation["packets_per_episode"]))
    )
    validate_evaluation_request(
        protocol,
        evaluation_seed=args.evaluation_seed,
        episodes=episodes,
        packets_per_episode=packets_per_episode,
        smoke=args.smoke,
    )
    evidence_repo_root = resolve_evidence_repo_root(
        REPO_ROOT,
        args.evidence_repo_root,
        table_grade=not args.smoke,
    )

    evaluation_plan = None
    evaluation_plan_digest = None
    plan_spec = None
    if not args.smoke:
        evaluation_plan, evaluation_plan_digest = load_evaluation_plan(REPO_ROOT)
        plan_spec = find_plan_run(
            expand_evaluation_plan(protocol, evaluation_plan),
            args.plan_run_id,
        )
        validate_plan_invocation(
            plan_spec,
            policy_kind=args.policy_kind,
            variant_id=args.variant,
            fixed_action=args.fixed_action,
            training_seed=args.training_seed,
            evaluation_seed=args.evaluation_seed,
            channel_model=args.channel,
            sigma2_e=args.sigma2_e,
            snr_db=args.snr_db,
            n_tx=args.n_tx,
            covariance_mode=args.covariance_mode,
            episodes=episodes,
            packets_per_episode=packets_per_episode,
        )

    variant = variants[args.variant]
    cell = build_evaluation_cell(
        protocol,
        variant,
        channel_model=args.channel,
        sigma2_e=args.sigma2_e,
        snr_db=args.snr_db,
        n_tx=args.n_tx,
        covariance_mode=args.covariance_mode,
    )
    training_model = None
    if args.policy_kind == "dqn":
        training_model = validate_training_model(
            REPO_ROOT,
            protocol,
            model_path=args.model,
            variant_id=variant.variant_id,
            training_seed=args.training_seed,
            allow_smoke=args.allow_smoke_model,
        )
    policy = build_policy_spec(
        policy_kind=args.policy_kind,
        variant_id=variant.variant_id,
        fixed_action=args.fixed_action,
        training_model=training_model,
    )
    controller_work = controller_inference_work(protocol, policy_kind=policy.kind)

    commit, dirty = git_state(REPO_ROOT)
    if dirty and not args.allow_dirty:
        raise SystemExit(
            "Refusing a dirty worktree. Commit source and input artifacts first, or use "
            "--smoke --allow-dirty for a non-table-grade check."
        )

    run_id = (
        plan_spec.run_id
        if plan_spec is not None
        else _run_id(
            args.run_id,
            policy=policy,
            cell=cell,
            evaluation_seed=int(args.evaluation_seed),
        )
    )
    evidence_paths = prepare_evidence_tree(evidence_repo_root, protocol)
    raw_path = evidence_paths["raw"] / f"{run_id}.evaluation.json"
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

    environment = make_evaluation_environment(
        protocol,
        cell,
        packets_per_episode=packets_per_episode,
    )
    start_utc = utc_now()
    try:
        if policy.kind == "fixed":
            fixed_action = int(policy.fixed_action)

            def action_selector(_observation):
                return fixed_action

        else:
            assert training_model is not None
            agent = DQN.load(str(training_model.model_path))

            def action_selector(observation):
                action, _ = agent.predict(observation, deterministic=True)
                return action

        trace = run_policy_evaluation(
            environment,
            action_selector=action_selector,
            evaluation_seed=int(args.evaluation_seed),
            episodes=episodes,
            packets_per_episode=packets_per_episode,
            controller_work_per_packet=controller_work,
        )
    finally:
        environment.close()
    end_utc = utc_now()

    config = {
        "policy": policy.as_dict(),
        "cell": cell.as_dict(),
        "evaluation_seed": int(args.evaluation_seed),
        "episodes": episodes,
        "packets_per_episode": packets_per_episode,
        "matched_packets_across_policies": bool(evaluation["matched_packets_across_policies"]),
        "episode_seed_rule": "evaluation_seed*10000 + episode_index",
        "deterministic_policy": True,
        "complexity_accounting": {
            "condition_number_update": "one rectangular SVD per episode reset",
            "pilot_residual_update": "one known-pilot evaluation per episode reset",
            "observation_assembly_update": (
                "once at reset and after each packet; verified history rebuilds once more"
            ),
            "receiver_model_update": "once per executed detector call",
            "dense_linear_solve_orders": {
                "mmse_and_mmse_pic": "2*n_rx",
                "zero_forcing": "2*n_tx",
                "matched_ratio_combining": "none",
            },
            "covariance_eigendecomposition_order": "2*n_rx per receiver-model build",
            "controller_work_per_packet": controller_work,
            "controller_layer_widths": (
                [
                    int(protocol["observation"]["dimension"]),
                    *[int(value) for value in protocol["training"]["dqn"]["hidden_layers"]],
                    len(protocol["actions"]),
                ]
                if policy.kind == "dqn"
                else None
            ),
        },
        "evaluation_plan": (
            {
                "plan_id": str(evaluation_plan["plan_id"]),
                "plan_sha256": str(evaluation_plan_digest),
                "plan_run_id": plan_spec.run_id,
                "requested_by_groups": list(plan_spec.requested_by_groups),
            }
            if plan_spec is not None
            else None
        ),
        "evidence_storage": {
            "source_repo_root": str(REPO_ROOT),
            "staging_repo_root": str(evidence_repo_root),
            "logical_artifact_root": str(protocol["artifact_root"]),
            "external_staging": evidence_repo_root != REPO_ROOT,
        },
        "endpoint_definitions": {
            "tps": "all 48 decoded coded bits equal the transmitted coded block",
            "information_block_success": ("all 24 systematic information-field bits are correct"),
            "data_payload_success": "all user-data bits before the CRC field are correct",
            "false_accept": "verified_pass and not TPS",
            "false_accept_information": ("verified_pass and not information_block_success"),
            "false_accept_data": "verified_pass and not data_payload_success",
        },
    }
    raw_payload = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_digest,
        "run_id": run_id,
        "run_kind": "policy_evaluation",
        "smoke": bool(args.smoke),
        "config": config,
        "trace": trace.as_dict(),
    }
    aggregate_payload = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_digest,
        "run_id": run_id,
        "run_kind": "policy_evaluation",
        "smoke": bool(args.smoke),
        "config": config,
        "summary": trace.summary(),
    }
    dependencies = dependency_snapshot()
    write_bytes_exclusive(raw_path, canonical_json_bytes(raw_payload))
    write_bytes_exclusive(aggregate_path, canonical_json_bytes(aggregate_payload))
    write_bytes_exclusive(dependency_path, dependencies)

    artifacts: dict[str, Path] = {
        "aggregate": aggregate_path,
        "dependencies": dependency_path,
        "raw": raw_path,
    }
    if training_model is not None:
        artifacts["input_model"] = training_model.model_path
        artifacts["input_model_manifest"] = training_model.manifest_path
    summary = trace.summary()
    manifest = build_run_manifest(
        protocol=protocol,
        git_commit=commit,
        dirty_worktree=dirty,
        command=current_command(),
        start_utc=start_utc,
        end_utc=end_utc,
        training_seed=policy.training_seed,
        evaluation_seed=int(args.evaluation_seed),
        cell=config,
        packet_counts={
            "attempted": episodes * packets_per_episode,
            "completed": int(summary["packets"]),
            "completed_episodes": int(summary["completed_episodes"]),
        },
        artifacts=artifacts,
        dependency_snapshot=dependencies,
    )
    manifest.update(
        {
            "run_id": run_id,
            "run_kind": "policy_evaluation",
            "smoke": bool(args.smoke),
            "protocol_sha256": protocol_digest,
            "artifact_paths": {
                "aggregate": aggregate_path.relative_to(evidence_repo_root).as_posix(),
                "dependencies": dependency_path.relative_to(evidence_repo_root).as_posix(),
                "raw": raw_path.relative_to(evidence_repo_root).as_posix(),
            },
            "input_paths": (
                {
                    "model": training_model.model_relative_path,
                    "model_manifest": training_model.manifest_relative_path,
                }
                if training_model is not None
                else {}
            ),
        }
    )
    digest_path = write_manifest_exclusive(manifest_path, manifest)

    print(f"evidence_repo_root={evidence_repo_root}")
    print(f"raw={raw_path.relative_to(evidence_repo_root).as_posix()}")
    print(f"aggregate={aggregate_path.relative_to(evidence_repo_root).as_posix()}")
    print(f"manifest={manifest_path.relative_to(evidence_repo_root).as_posix()}")
    print(f"manifest_sha256={digest_path.read_text(encoding='utf-8').split()[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
