"""Contracts for evidence-bound JWCN R1 manuscript tables and figures."""

from __future__ import annotations

from pathlib import Path

from dqn_mimo.experiments.jwcn_r1_manuscript_assets import (
    build_crc_comparison_rows,
    build_primary_comparison_rows,
    format_crc_table_rows,
    format_primary_reliability_rows,
    format_primary_work_rows,
    load_rendered_manuscript_assets,
)


ROOT = Path(__file__).resolve().parents[1]


def test_rendered_manuscript_assets_verify_inventory_and_frozen_counts() -> None:
    assets = load_rendered_manuscript_assets(ROOT)

    assert assets.analysis_report_sha256 == (
        "7bc0c278a2a27e41ebe9a67b271877643a61e9554b399100de8c5ad6264b20a8"
    )
    assert assets.selected_counts == {
        "ber_snr": 33,
        "core_mmse_comparison": 18,
        "crc_overhead_figure": 36,
        "crc_overhead_table": 36,
        "dynamic_load": 96,
        "executed_work_by_load": 72,
        "primary_v8_minus_mmse_tps": 6,
        "receiver_covariance_sensitivity": 36,
    }


def test_primary_table_keeps_every_declared_hypothesis_and_adverse_result() -> None:
    rows = build_primary_comparison_rows(load_rendered_manuscript_assets(ROOT))

    assert len(rows) == 6
    assert [row["hypothesis_id"] for row in rows] == [
        "rayleigh_s0p1",
        "rayleigh_s1",
        "umi_nlos_s0p1",
        "umi_nlos_s1",
        "umi_los_s0p1",
        "umi_los_s1",
    ]
    rejected = [row for row in rows if row["holm_reject"]]
    assert len(rejected) == 1
    assert rejected[0]["hypothesis_id"] == "umi_los_s0p1"
    assert rejected[0]["dqn_minus_mmse_tps"] < 0.0
    assert all("fixed_turbo3_tps" in row for row in rows)
    assert all("dqn_bp_iterations" in row for row in rows)


def test_crc_table_pairs_each_learned_width_with_its_fixed_mmse_control() -> None:
    rows = build_crc_comparison_rows(load_rendered_manuscript_assets(ROOT))

    assert len(rows) == 18
    assert {row["crc_bits"] for row in rows} == {6, 8, 16}
    assert {row["data_bits"] for row in rows} == {8, 16, 18}
    assert all(row["dqn_policy_id"].startswith("dqn_") for row in rows)
    assert all(row["fixed_policy_id"].startswith("fixed_") for row in rows)
    assert all(row["dqn_false_accept_upper_95"] >= row["dqn_false_accept_rate"] for row in rows)
    assert all(row["fixed_false_accept_upper_95"] >= row["fixed_false_accept_rate"] for row in rows)


def test_latex_rows_are_generated_from_complete_fact_views() -> None:
    assets = load_rendered_manuscript_assets(ROOT)
    primary = build_primary_comparison_rows(assets)
    crc = build_crc_comparison_rows(assets)

    reliability = format_primary_reliability_rows(primary)
    work = format_primary_work_rows(primary)
    crc_table = format_crc_table_rows(crc)

    assert len(reliability.splitlines()) == 6
    assert len(work.splitlines()) == 6
    assert len(crc_table.splitlines()) == 18
    assert "UMi LOS" in reliability
    assert "$-0.111$" in reliability
    assert "Rayleigh" in crc_table
    assert all(token not in (reliability + work + crc_table).lower() for token in ("nan", "inf"))
