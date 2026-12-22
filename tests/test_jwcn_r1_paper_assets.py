"""Outcome-independent selection of JWCN R1 paper-asset data."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from dqn_mimo.experiments.jwcn_r1_analysis import load_analysis_plan
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import (
    expand_evaluation_plan,
    load_evaluation_plan,
)
from dqn_mimo.experiments.jwcn_r1_paper_assets import (
    build_render_bundle,
    write_render_bundle,
)
from dqn_mimo.experiments.jwcn_r1_render_plan import load_render_plan
from dqn_mimo.experiments.provenance import load_frozen_protocol


ROOT = Path(__file__).resolve().parents[1]


def _frozen_plan():
    protocol, protocol_digest = load_frozen_protocol(ROOT)
    evaluation_plan, evaluation_plan_digest = load_evaluation_plan(ROOT)
    runs = expand_evaluation_plan(protocol, evaluation_plan)
    analysis, analysis_digest = load_analysis_plan(
        ROOT,
        protocol=protocol,
        protocol_digest=protocol_digest,
        evaluation_plan=evaluation_plan,
        evaluation_plan_digest=evaluation_plan_digest,
        runs=runs,
    )
    plan, plan_digest = load_render_plan(
        ROOT,
        protocol=protocol,
        protocol_digest=protocol_digest,
        evaluation_plan=evaluation_plan,
        evaluation_plan_digest=evaluation_plan_digest,
        analysis_plan=analysis,
        analysis_plan_digest=analysis_digest,
        runs=runs,
    )
    return plan, plan_digest


def _endpoint(value: float = 0.5) -> dict:
    return {
        "point_estimate": value,
        "interval": {
            "confidence": 0.95,
            "mean": value,
            "lower": value - 0.05,
            "upper": value + 0.05,
        },
    }


def _row_signatures(selector: dict):
    yield from itertools.product(
        selector["policy_ids"],
        selector["channel_models"],
        selector["sigma2_e"],
        selector["snr_db"],
        selector["n_tx"],
        selector["covariance_modes"],
    )


def _paired_signatures(selector: dict):
    yield from itertools.product(
        selector["descriptors"],
        selector["policy_ids"],
        selector["channel_models"],
        selector["sigma2_e"],
        selector["snr_db"],
        selector["n_tx"],
    )


def _synthetic_report(plan: dict) -> dict:
    outputs = {
        item["output_id"]: {
            "output_id": item["output_id"],
            "evaluation_groups": ["synthetic"],
            "rows": {},
            "paired_contrasts": {},
            "retain_all_declared_rows": True,
            "complete": True,
        }
        for item in plan["full_reviewer_exports"]
    }
    for asset in [*plan["main_tables"], *plan["main_figures"]]:
        output_id = asset.get("source_output_id")
        if output_id is None:
            continue
        output = outputs[output_id]
        for signature in _row_signatures(asset["row_selector"]) if "row_selector" in asset else ():
            policy_id, channel, sigma2_e, snr_db, n_tx, covariance_mode = signature
            key = tuple(signature)
            row = output["rows"].setdefault(
                key,
                {
                    "policy_id": policy_id,
                    "cell": {
                        "channel_model": channel,
                        "sigma2_e": float(sigma2_e),
                        "snr_db": float(snr_db),
                        "n_tx": int(n_tx),
                        "covariance_mode": covariance_mode,
                    },
                    "endpoints": {},
                    "exact_false_accept_bounds": {
                        "false_accept_data_rate": {"reported_upper_bound": 0.01}
                    },
                    "block_layout": {
                        "coded_bits": 48,
                        "information_bits": 24,
                        "data_bits": 8,
                        "crc_bits": 16,
                    },
                    "reset_work": {
                        "fields": {
                            "condition_number_svd_calls": _endpoint(1.0),
                            "pilot_residual_evaluations": _endpoint(1.0),
                            "pilot_receiver_model_builds": _endpoint(1.0),
                        },
                    },
                },
            )
            for endpoint in asset["endpoints"]:
                row["endpoints"][endpoint] = _endpoint()
        for signature in (
            _paired_signatures(asset["paired_contrast_selector"])
            if "paired_contrast_selector" in asset
            else ()
        ):
            descriptor, policy_id, channel, sigma2_e, snr_db, n_tx = signature
            left_mode, right_mode = descriptor.split("_minus_")
            key = tuple(signature)
            contrast = output["paired_contrasts"].setdefault(
                key,
                {
                    "contrast_id": "_".join(str(value) for value in signature),
                    "policy_id": policy_id,
                    "descriptor": descriptor,
                    "left_cell": {
                        "channel_model": channel,
                        "sigma2_e": float(sigma2_e),
                        "snr_db": float(snr_db),
                        "n_tx": int(n_tx),
                        "covariance_mode": left_mode,
                    },
                    "right_cell": {
                        "channel_model": channel,
                        "sigma2_e": float(sigma2_e),
                        "snr_db": float(snr_db),
                        "n_tx": int(n_tx),
                        "covariance_mode": right_mode,
                    },
                    "endpoints": {},
                    "descriptive_only": True,
                    "multiplicity_adjusted": False,
                },
            )
            for endpoint in asset["endpoints"]:
                contrast["endpoints"][endpoint] = {
                    "paired_interval": {
                        "observed_difference": 0.0,
                        "confidence": 0.95,
                        "lower": -0.05,
                        "upper": 0.05,
                    }
                }
    reviewer_outputs = []
    for output in outputs.values():
        rows = list(output["rows"].values())
        contrasts = list(output["paired_contrasts"].values())
        reviewer_outputs.append(
            {
                **output,
                "rows": rows,
                "row_count": len(rows),
                "paired_contrasts": contrasts,
                "paired_contrast_count": len(contrasts),
            }
        )
    hypotheses = []
    for index in range(6):
        hypotheses.append(
            {
                "hypothesis_id": f"h{index}",
                "cell": {"index": index},
                "left": _endpoint(),
                "right": _endpoint(),
                "contrast": {
                    "paired_interval": {
                        "observed_difference": 0.0,
                        "lower": -0.05,
                        "upper": 0.05,
                    },
                    "primary_test": {"p_value": 1.0},
                },
                "multiplicity": {"adjusted_p_value": 1.0, "reject": False},
            }
        )
    return {
        "schema_version": 1,
        "run_kind": "jwcn_r1_reviewer_analysis",
        "analysis_id": plan["analysis_id"],
        "analysis_plan_sha256": plan["analysis_plan_sha256"],
        "protocol_id": plan["protocol_id"],
        "protocol_sha256": plan["protocol_sha256"],
        "evaluation_plan_id": plan["evaluation_plan_id"],
        "evaluation_plan_sha256": plan["evaluation_plan_sha256"],
        "semantic_validation_complete": True,
        "primary_hypothesis_family": {
            "hypothesis_count": len(hypotheses),
            "hypotheses": hypotheses,
            "complete": True,
        },
        "reviewer_outputs": reviewer_outputs,
        "manual_numeric_transcription_used": False,
        "complete": True,
    }


def test_render_bundle_selects_every_frozen_asset_without_outcome_filtering():
    plan, plan_digest = _frozen_plan()
    report = _synthetic_report(plan)

    bundle = build_render_bundle(
        plan,
        render_plan_digest=plan_digest,
        report=report,
        report_digest="a" * 64,
        render_source_commit="b" * 40,
    )

    assert bundle["render_id"] == "jwcn-r1-rp1-v1"
    assert bundle["analysis_report_sha256"] == "a" * 64
    assert bundle["manual_numeric_transcription_used"] is False
    assert [asset["selected_count"] for asset in bundle["main_tables"]] == [6, 18, 36]
    assert [asset["selected_count"] for asset in bundle["main_figures"]] == [
        33,
        36,
        96,
        36,
        72,
    ]
    assert len(bundle["full_reviewer_exports"]) == 6


def test_render_bundle_rejects_incomplete_analysis():
    plan, plan_digest = _frozen_plan()
    report = _synthetic_report(plan)
    report["complete"] = False

    with pytest.raises(ValueError, match="complete analysis report"):
        build_render_bundle(
            plan,
            render_plan_digest=plan_digest,
            report=report,
            report_digest="a" * 64,
            render_source_commit="b" * 40,
        )


def test_render_bundle_rejects_manual_numeric_transcription():
    plan, plan_digest = _frozen_plan()
    report = _synthetic_report(plan)
    report["manual_numeric_transcription_used"] = True

    with pytest.raises(ValueError, match="manual numeric transcription"):
        build_render_bundle(
            plan,
            render_plan_digest=plan_digest,
            report=report,
            report_digest="a" * 64,
            render_source_commit="b" * 40,
        )


def test_render_bundle_rejects_missing_predeclared_row():
    plan, plan_digest = _frozen_plan()
    report = _synthetic_report(plan)
    output = next(
        item
        for item in report["reviewer_outputs"]
        if item["output_id"] == "R1.2_numerical_controls"
    )
    output["rows"].pop()
    output["row_count"] = len(output["rows"])

    with pytest.raises(ValueError, match="selected row count mismatch"):
        build_render_bundle(
            plan,
            render_plan_digest=plan_digest,
            report=report,
            report_digest="a" * 64,
            render_source_commit="b" * 40,
        )


def test_render_bundle_writer_is_immutable_and_hash_inventoried(tmp_path):
    plan, plan_digest = _frozen_plan()
    report = _synthetic_report(plan)
    bundle = build_render_bundle(
        plan,
        render_plan_digest=plan_digest,
        report=report,
        report_digest="a" * 64,
        render_source_commit="b" * 40,
    )

    output_root, manifest_path = write_render_bundle(
        tmp_path,
        plan=plan,
        bundle=bundle,
    )

    assert output_root == (tmp_path / plan["output_roots"]["immutable_paper_assets"]).resolve()
    assert (output_root / "selection.bundle.json").is_file()
    assert (output_root / "full/R1.2_numerical_controls.json").is_file()
    assert (output_root / "full/R1.2_numerical_controls.csv").is_file()
    assert (output_root / "selected/tables/core_mmse_comparison.json").is_file()
    assert (output_root / "selected/figures/ber_snr.json").is_file()
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["complete"] is True
    assert manifest["render_id"] == plan["render_id"]
    assert manifest["file_count"] == len(manifest["files"])
    assert all(len(item["sha256"]) == 64 for item in manifest["files"])

    with pytest.raises(FileExistsError):
        write_render_bundle(tmp_path, plan=plan, bundle=bundle)
