"""Immutable plan loading and exact JWCN R1 run-matrix expansion."""

from __future__ import annotations

from pathlib import Path

import pytest

from dqn_mimo.experiments.jwcn_r1_evaluation_plan import (
    expand_evaluation_plan,
    find_plan_run,
    load_evaluation_plan,
    validate_plan_invocation,
)
from dqn_mimo.experiments.provenance import load_frozen_protocol


ROOT = Path(__file__).resolve().parents[1]


def test_plan_bytes_are_bound_to_detached_digest():
    plan, digest = load_evaluation_plan(ROOT)

    assert plan["plan_id"] == "jwcn-r1-e1-v1"
    assert digest == "e96a747de455b5ec9f5ecd58962622824ad7fda78a6f41269cfab46b7953f769"


def test_plan_loader_rejects_mutated_bytes(tmp_path):
    config = tmp_path / "configs" / "jwcn_r1"
    config.mkdir(parents=True)
    (config / "evaluation_plan.json").write_text('{"plan_id":"mutated"}', encoding="utf-8")
    (config / "evaluation_plan.sha256").write_text(
        "0" * 64 + "  evaluation_plan.json\n",
        encoding="ascii",
    )

    with pytest.raises(ValueError, match="digest mismatch"):
        load_evaluation_plan(tmp_path)


def test_expanded_matrix_is_unique_complete_and_has_expected_packet_budget():
    protocol, _ = load_frozen_protocol(ROOT)
    plan, _ = load_evaluation_plan(ROOT)
    runs = expand_evaluation_plan(protocol, plan)

    assert len(runs) == 1_392
    assert len({run.run_key for run in runs}) == len(runs)
    assert len({run.run_id for run in runs}) == len(runs)
    assert sum(run.packet_count for run in runs) == 6_960_000
    assert all(run.episodes == 50 for run in runs)
    assert all(run.packets_per_episode == 100 for run in runs)


def test_exact_specs_are_reused_across_groups_instead_of_rerun():
    protocol, _ = load_frozen_protocol(ROOT)
    plan, _ = load_evaluation_plan(ROOT)
    runs = expand_evaluation_plan(protocol, plan)

    reused = next(
        run
        for run in runs
        if run.policy_kind == "dqn"
        and run.variant_id == "v8"
        and run.training_seed == 0
        and run.evaluation_seed == 10_001
        and run.channel_model == "rayleigh"
        and run.sigma2_e == 0.1
        and run.snr_db == 5.0
        and run.n_tx == 8
        and run.covariance_mode == "diagonal"
    )
    assert reused.requested_by_groups == ("core_primary", "crc_overhead", "dynamic_load")

    sigma_ber = next(
        run
        for run in runs
        if run.policy_kind == "dqn"
        and run.variant_id == "v8"
        and run.training_seed == 0
        and run.evaluation_seed == 10_001
        and run.channel_model == "rayleigh"
        and run.sigma2_e == 0.0
        and run.snr_db == 5.0
        and run.n_tx == 8
        and run.covariance_mode == "diagonal"
    )
    assert sigma_ber.requested_by_groups == ("ber_snr", "sigma_sensitivity_increment")


def test_held_out_load_and_crc_variants_remain_distinguishable():
    protocol, _ = load_frozen_protocol(ROOT)
    plan, _ = load_evaluation_plan(ROOT)
    runs = expand_evaluation_plan(protocol, plan)

    held_out = [
        run
        for run in runs
        if run.variant_id == "load_mixed" and run.n_tx == 6 and run.policy_kind == "dqn"
    ]
    assert len(held_out) == 3 * 3 * 3 * 2
    assert {run.channel_model for run in held_out} == {"rayleigh", "umi_nlos", "umi_los"}
    assert {run.sigma2_e for run in held_out} == {0.1, 1.0}

    crc_runs = [run for run in runs if "crc_overhead" in run.requested_by_groups]
    assert {run.variant_id for run in crc_runs} == {"crc6", "crc8", "v8"}


def test_plan_invocation_must_match_every_scientific_coordinate():
    protocol, _ = load_frozen_protocol(ROOT)
    plan, _ = load_evaluation_plan(ROOT)
    runs = expand_evaluation_plan(protocol, plan)
    target = next(
        run
        for run in runs
        if run.policy_kind == "fixed"
        and run.variant_id == "v8"
        and run.fixed_action == 0
        and run.evaluation_seed == 10_001
        and run.channel_model == "rayleigh"
        and run.sigma2_e == 0.1
        and run.snr_db == 5.0
        and run.n_tx == 8
        and run.covariance_mode == "diagonal"
    )
    assert find_plan_run(runs, target.run_id) == target

    invocation = {
        "policy_kind": "fixed",
        "variant_id": "v8",
        "fixed_action": 0,
        "training_seed": None,
        "evaluation_seed": 10_001,
        "channel_model": "rayleigh",
        "sigma2_e": 0.1,
        "snr_db": 5.0,
        "n_tx": 8,
        "covariance_mode": "diagonal",
        "episodes": 50,
        "packets_per_episode": 100,
    }
    validate_plan_invocation(target, **invocation)
    with pytest.raises(ValueError, match="sigma2_e"):
        validate_plan_invocation(target, **(invocation | {"sigma2_e": 1.0}))


def test_unknown_plan_run_id_is_rejected():
    protocol, _ = load_frozen_protocol(ROOT)
    plan, _ = load_evaluation_plan(ROOT)
    runs = expand_evaluation_plan(protocol, plan)

    with pytest.raises(ValueError, match="not present"):
        find_plan_run(runs, "invented_run")
