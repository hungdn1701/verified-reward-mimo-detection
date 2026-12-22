"""Immutable JWCN R1 evaluation-plan loading and run-matrix expansion."""

from __future__ import annotations

import itertools
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from dqn_mimo.experiments.jwcn_r1_evaluation import build_evaluation_cell
from dqn_mimo.experiments.jwcn_r1_statistics import validate_statistics_request
from dqn_mimo.experiments.jwcn_r1_training import training_variants
from dqn_mimo.experiments.provenance import sha256_bytes


PLAN_RELATIVE_PATH = Path("configs/jwcn_r1/evaluation_plan.json")
PLAN_DIGEST_RELATIVE_PATH = Path("configs/jwcn_r1/evaluation_plan.sha256")


@dataclass(frozen=True)
class EvaluationRunSpec:
    """One unique table-grade invocation after cross-group deduplication."""

    plan_id: str
    policy_kind: str
    variant_id: str
    fixed_action: int | None
    training_seed: int | None
    evaluation_seed: int
    channel_model: str
    sigma2_e: float
    snr_db: float
    n_tx: int
    covariance_mode: str
    episodes: int
    packets_per_episode: int
    requested_by_groups: tuple[str, ...]

    @property
    def run_key(self) -> tuple[Any, ...]:
        return (
            self.policy_kind,
            self.variant_id,
            self.fixed_action,
            self.training_seed,
            self.evaluation_seed,
            self.channel_model,
            self.sigma2_e,
            self.snr_db,
            self.n_tx,
            self.covariance_mode,
            self.episodes,
            self.packets_per_episode,
        )

    @property
    def packet_count(self) -> int:
        return self.episodes * self.packets_per_episode

    @property
    def run_id(self) -> str:
        policy = (
            f"dqn_{self.variant_id}_t{self.training_seed}"
            if self.policy_kind == "dqn"
            else f"fixed_{self.variant_id}_a{self.fixed_action}"
        )
        return (
            f"e1_{policy}_{self.channel_model}_s{_float_slug(self.sigma2_e)}"
            f"_snr{_float_slug(self.snr_db)}_k{self.n_tx}_{self.covariance_mode}"
            f"_e{self.evaluation_seed}"
        )


@dataclass
class _PendingRun:
    spec: EvaluationRunSpec
    groups: set[str]


def _float_slug(value: float) -> str:
    return format(float(value), "g").replace("-", "m").replace(".", "p")


def load_evaluation_plan(repo_root: str | Path) -> tuple[dict[str, Any], str]:
    """Load the evaluation plan only after verifying its detached SHA-256."""
    root = Path(repo_root).resolve()
    plan_path = root / PLAN_RELATIVE_PATH
    digest_path = root / PLAN_DIGEST_RELATIVE_PATH
    plan_bytes = plan_path.read_bytes()
    tokens = digest_path.read_text(encoding="ascii").split()
    if not tokens:
        raise ValueError(f"empty evaluation-plan digest file: {digest_path}")
    expected = tokens[0].lower()
    actual = sha256_bytes(plan_bytes)
    if actual != expected:
        raise ValueError(f"evaluation-plan digest mismatch: expected {expected}, observed {actual}")
    plan = json.loads(plan_bytes)
    if not isinstance(plan, dict):
        raise ValueError("evaluation plan must be a JSON object")
    return plan, actual


def _validate_plan(protocol: Mapping[str, Any], plan: Mapping[str, Any]) -> None:
    if plan.get("protocol_id") != protocol.get("protocol_id"):
        raise ValueError("evaluation plan protocol_id mismatch")
    if not re.fullmatch(r"[0-9a-f]{64}", str(plan.get("protocol_sha256", ""))):
        raise ValueError("evaluation plan protocol_sha256 is invalid")
    if not re.fullmatch(r"[0-9a-f]{40}", str(plan.get("source_commit", ""))):
        raise ValueError("evaluation plan source_commit is invalid")

    execution = plan["execution"]
    training_seeds = tuple(int(seed) for seed in execution["training_seeds"])
    evaluation_seeds = tuple(int(seed) for seed in execution["evaluation_seeds"])
    if training_seeds != tuple(int(seed) for seed in protocol["training"]["seeds"]):
        raise ValueError("evaluation-plan training seeds do not match the protocol")
    if evaluation_seeds != tuple(int(seed) for seed in protocol["evaluation"]["stream_seeds"]):
        raise ValueError("evaluation-plan evaluation seeds do not match the protocol")
    if int(execution["episodes_per_run"]) != int(protocol["evaluation"]["episodes_per_seed_cell"]):
        raise ValueError("evaluation-plan episode budget does not match the protocol")
    if int(execution["packets_per_episode"]) != int(protocol["evaluation"]["packets_per_episode"]):
        raise ValueError("evaluation-plan packet budget does not match the protocol")
    if execution.get("deduplicate_exact_run_specs_across_groups") is not True:
        raise ValueError("evaluation plan must deduplicate exact run specs")

    statistics = plan["statistics"]
    validate_statistics_request(
        protocol,
        bootstrap_replicates=int(statistics["bootstrap_replicates"]),
        bootstrap_seed=int(statistics["bootstrap_seed"]),
        smoke=False,
    )
    if float(statistics["confidence"]) != 0.95:
        raise ValueError("evaluation-plan confidence must be 0.95")


def expand_evaluation_plan(
    protocol: Mapping[str, Any],
    plan: Mapping[str, Any],
) -> tuple[EvaluationRunSpec, ...]:
    """Expand every group, validate cells, and deduplicate exact invocations."""
    _validate_plan(protocol, plan)
    variants = training_variants(protocol)
    execution = plan["execution"]
    training_seeds = tuple(int(seed) for seed in execution["training_seeds"])
    evaluation_seeds = tuple(int(seed) for seed in execution["evaluation_seeds"])
    episodes = int(execution["episodes_per_run"])
    packets_per_episode = int(execution["packets_per_episode"])
    action_ids = {int(action["id"]) for action in protocol["actions"]}
    pending: dict[tuple[Any, ...], _PendingRun] = {}
    observed_group_ids: set[str] = set()

    for group in plan["groups"]:
        group_id = str(group["group_id"])
        if group_id in observed_group_ids:
            raise ValueError(f"duplicate evaluation group_id: {group_id}")
        observed_group_ids.add(group_id)
        grid = group["cell_grid"]
        cells = itertools.product(
            grid["channel_models"],
            grid["sigma2_e"],
            grid["snr_db"],
            grid["n_tx"],
            grid["covariance_modes"],
        )
        materialized_cells = tuple(cells)

        for variant_id in group["learned_variants"]:
            variant_id = str(variant_id)
            if variant_id not in variants:
                raise ValueError(f"unknown learned variant {variant_id!r}")
            variant = variants[variant_id]
            for channel, sigma2_e, snr_db, n_tx, covariance_mode in materialized_cells:
                cell = build_evaluation_cell(
                    protocol,
                    variant,
                    channel_model=str(channel),
                    sigma2_e=float(sigma2_e),
                    snr_db=float(snr_db),
                    n_tx=int(n_tx),
                    covariance_mode=str(covariance_mode),
                )
                for training_seed, evaluation_seed in itertools.product(
                    training_seeds, evaluation_seeds
                ):
                    spec = EvaluationRunSpec(
                        plan_id=str(plan["plan_id"]),
                        policy_kind="dqn",
                        variant_id=variant_id,
                        fixed_action=None,
                        training_seed=training_seed,
                        evaluation_seed=evaluation_seed,
                        channel_model=cell.channel_model,
                        sigma2_e=cell.sigma2_e,
                        snr_db=cell.snr_db,
                        n_tx=cell.n_tx,
                        covariance_mode=cell.covariance_mode,
                        episodes=episodes,
                        packets_per_episode=packets_per_episode,
                        requested_by_groups=(),
                    )
                    _merge_pending(pending, spec, group_id)

        for fixed in group["fixed_policies"]:
            variant_id = str(fixed["variant"])
            if variant_id not in variants:
                raise ValueError(f"unknown fixed-policy variant {variant_id!r}")
            variant = variants[variant_id]
            actions = tuple(int(action) for action in fixed["actions"])
            if not actions or any(action not in action_ids for action in actions):
                raise ValueError(f"invalid fixed actions for {variant_id}: {actions}")
            for channel, sigma2_e, snr_db, n_tx, covariance_mode in materialized_cells:
                cell = build_evaluation_cell(
                    protocol,
                    variant,
                    channel_model=str(channel),
                    sigma2_e=float(sigma2_e),
                    snr_db=float(snr_db),
                    n_tx=int(n_tx),
                    covariance_mode=str(covariance_mode),
                )
                for action, evaluation_seed in itertools.product(actions, evaluation_seeds):
                    spec = EvaluationRunSpec(
                        plan_id=str(plan["plan_id"]),
                        policy_kind="fixed",
                        variant_id=variant_id,
                        fixed_action=action,
                        training_seed=None,
                        evaluation_seed=evaluation_seed,
                        channel_model=cell.channel_model,
                        sigma2_e=cell.sigma2_e,
                        snr_db=cell.snr_db,
                        n_tx=cell.n_tx,
                        covariance_mode=cell.covariance_mode,
                        episodes=episodes,
                        packets_per_episode=packets_per_episode,
                        requested_by_groups=(),
                    )
                    _merge_pending(pending, spec, group_id)

    expanded = tuple(
        EvaluationRunSpec(
            **{
                **entry.spec.__dict__,
                "requested_by_groups": tuple(sorted(entry.groups)),
            }
        )
        for entry in pending.values()
    )
    run_ids = [run.run_id for run in expanded]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("evaluation plan produced colliding run IDs")
    return tuple(sorted(expanded, key=lambda run: run.run_id))


def _merge_pending(
    pending: dict[tuple[Any, ...], _PendingRun],
    spec: EvaluationRunSpec,
    group_id: str,
) -> None:
    key = spec.run_key
    if key not in pending:
        pending[key] = _PendingRun(spec=spec, groups={group_id})
    else:
        pending[key].groups.add(group_id)


def find_plan_run(
    runs: tuple[EvaluationRunSpec, ...],
    run_id: str,
) -> EvaluationRunSpec:
    """Return one exact plan run and reject unknown or colliding identifiers."""
    matches = [run for run in runs if run.run_id == str(run_id)]
    if not matches:
        raise ValueError(f"plan_run_id {run_id!r} is not present in the frozen evaluation plan")
    if len(matches) != 1:
        raise ValueError(f"plan_run_id {run_id!r} is not unique")
    return matches[0]


def validate_plan_invocation(
    spec: EvaluationRunSpec,
    *,
    policy_kind: str,
    variant_id: str,
    fixed_action: int | None,
    training_seed: int | None,
    evaluation_seed: int,
    channel_model: str,
    sigma2_e: float,
    snr_db: float,
    n_tx: int,
    covariance_mode: str,
    episodes: int,
    packets_per_episode: int,
) -> None:
    """Require every CLI scientific coordinate to equal its frozen run spec."""
    observed = {
        "policy_kind": str(policy_kind),
        "variant_id": str(variant_id),
        "fixed_action": None if fixed_action is None else int(fixed_action),
        "training_seed": None if training_seed is None else int(training_seed),
        "evaluation_seed": int(evaluation_seed),
        "channel_model": str(channel_model),
        "sigma2_e": float(sigma2_e),
        "snr_db": float(snr_db),
        "n_tx": int(n_tx),
        "covariance_mode": str(covariance_mode),
        "episodes": int(episodes),
        "packets_per_episode": int(packets_per_episode),
    }
    mismatches: list[str] = []
    for field, value in observed.items():
        expected = getattr(spec, field)
        if field in {"sigma2_e", "snr_db"}:
            matches = math.isclose(float(value), float(expected), rel_tol=0.0, abs_tol=1e-12)
        else:
            matches = value == expected
        if not matches:
            mismatches.append(f"{field}: expected {expected!r}, observed {value!r}")
    if mismatches:
        raise ValueError("plan invocation mismatch: " + "; ".join(mismatches))
