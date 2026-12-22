"""Full-matrix gate between immutable JWCN evidence and statistical analysis."""

from __future__ import annotations

from pathlib import Path

import pytest

from dqn_mimo.experiments.jwcn_r1_analysis_pipeline import (
    load_semantic_evaluation_records,
)
from dqn_mimo.experiments.jwcn_r1_evaluation import EvaluationTrace, episode_stream_seed
from dqn_mimo.experiments.jwcn_r1_evaluation_matrix import evaluation_artifact_paths
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import EvaluationRunSpec
from dqn_mimo.experiments.provenance import (
    canonical_json_bytes,
    load_frozen_protocol,
    sha256_bytes,
)


ROOT = Path(__file__).resolve().parents[1]


def _spec() -> EvaluationRunSpec:
    return EvaluationRunSpec(
        plan_id="jwcn-r1-e1-v1",
        policy_kind="fixed",
        variant_id="v8",
        fixed_action=0,
        training_seed=None,
        evaluation_seed=10_001,
        channel_model="rayleigh",
        sigma2_e=0.1,
        snr_db=5.0,
        n_tx=8,
        covariance_mode="diagonal",
        episodes=1,
        packets_per_episode=1,
        requested_by_groups=("core_primary",),
    )


def _write_evidence(tmp_path: Path, protocol: dict) -> tuple[dict, dict]:
    spec = _spec()
    trace = EvaluationTrace(
        n_actions=5,
        n_code=48,
        n_information=24,
        n_data=8,
        packets_per_episode=1,
    )
    trace.start_episode(
        episode_index=0,
        stream_seed=episode_stream_seed(spec.evaluation_seed, 0),
        reset_work={},
    )
    trace.record_packet(
        action=0,
        reward=0.95,
        info={
            "ber": 0.0,
            "coded_bit_errors": 0,
            "information_bit_errors": 0,
            "data_bit_errors": 0,
            "crc_pass": True,
            "verified_pass": True,
            "cost": 1,
            "executed_work": {
                "detector_calls": 1,
                "bp_passes": 1,
                "bp_inner_iterations_total": 2,
            },
        },
    )
    trace.finish_episode()
    raw = {"run_id": spec.run_id, "trace": trace.as_dict()}
    aggregate = {"run_id": spec.run_id, "summary": trace.summary()}
    paths = evaluation_artifact_paths(tmp_path, protocol, spec.run_id)
    paths.raw.parent.mkdir(parents=True)
    paths.aggregate.parent.mkdir(parents=True)
    raw_bytes = canonical_json_bytes(raw)
    aggregate_bytes = canonical_json_bytes(aggregate)
    paths.raw.write_bytes(raw_bytes)
    paths.aggregate.write_bytes(aggregate_bytes)
    hashes = {
        "raw": sha256_bytes(raw_bytes),
        "aggregate": sha256_bytes(aggregate_bytes),
    }
    return hashes, {"raw": raw, "aggregate": aggregate}


def _validation(protocol: dict, protocol_digest: str, hashes: dict) -> dict:
    spec = _spec()
    return {
        "complete": True,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_digest,
        "plan_id": spec.plan_id,
        "plan_sha256": "e" * 64,
        "run_count": 1,
        "packet_count": 1,
        "runs": [
            {
                "run_id": spec.run_id,
                "artifact_sha256": hashes,
            }
        ],
    }


def test_loader_requires_hash_inventory_then_rederives_semantic_record(tmp_path):
    protocol, protocol_digest = load_frozen_protocol(ROOT)
    hashes, _ = _write_evidence(tmp_path, protocol)

    records = load_semantic_evaluation_records(
        evidence_repo_root=tmp_path,
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan_id=_spec().plan_id,
        plan_digest="e" * 64,
        runs=(_spec(),),
        matrix_validation=_validation(protocol, protocol_digest, hashes),
    )

    assert len(records) == 1
    assert records[0].run_id == _spec().run_id
    assert records[0].aggregate_summary["tps"] == 1.0


def test_loader_rejects_post_validation_artifact_tamper(tmp_path):
    protocol, protocol_digest = load_frozen_protocol(ROOT)
    hashes, _ = _write_evidence(tmp_path, protocol)
    paths = evaluation_artifact_paths(tmp_path, protocol, _spec().run_id)
    paths.raw.write_bytes(paths.raw.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="raw SHA-256 mismatch"):
        load_semantic_evaluation_records(
            evidence_repo_root=tmp_path,
            protocol=protocol,
            protocol_digest=protocol_digest,
            plan_id=_spec().plan_id,
            plan_digest="e" * 64,
            runs=(_spec(),),
            matrix_validation=_validation(protocol, protocol_digest, hashes),
        )


def test_loader_rejects_incomplete_or_nonexact_matrix_inventory(tmp_path):
    protocol, protocol_digest = load_frozen_protocol(ROOT)
    hashes, _ = _write_evidence(tmp_path, protocol)
    validation = _validation(protocol, protocol_digest, hashes)
    validation["complete"] = False
    with pytest.raises(ValueError, match="not complete"):
        load_semantic_evaluation_records(
            evidence_repo_root=tmp_path,
            protocol=protocol,
            protocol_digest=protocol_digest,
            plan_id=_spec().plan_id,
            plan_digest="e" * 64,
            runs=(_spec(),),
            matrix_validation=validation,
        )

    validation = _validation(protocol, protocol_digest, hashes)
    validation["runs"][0]["run_id"] = "outcome_selected_run"
    with pytest.raises(ValueError, match="run inventory mismatch"):
        load_semantic_evaluation_records(
            evidence_repo_root=tmp_path,
            protocol=protocol,
            protocol_digest=protocol_digest,
            plan_id=_spec().plan_id,
            plan_digest="e" * 64,
            runs=(_spec(),),
            matrix_validation=validation,
        )
