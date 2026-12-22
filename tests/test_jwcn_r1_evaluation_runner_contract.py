"""Policy-input and model-provenance contracts for JWCN R1 evaluation."""

from __future__ import annotations

from pathlib import Path

import pytest

from dqn_mimo.experiments.jwcn_r1_evaluation import (
    build_policy_spec,
    resolve_evidence_repo_root,
    validate_training_model,
)
from dqn_mimo.experiments.provenance import load_frozen_protocol


ROOT = Path(__file__).resolve().parents[1]
SMOKE_RUN_ID = "smoke_train_v8_seed0_20260825"
SMOKE_MODEL = ROOT / "results" / "jwcn_r1" / "jwcn-r1-p0-v1" / "raw" / f"{SMOKE_RUN_ID}.model.zip"


def test_training_model_input_is_bound_to_manifest_hash_variant_and_seed():
    protocol, _ = load_frozen_protocol(ROOT)
    model = validate_training_model(
        ROOT,
        protocol,
        model_path=SMOKE_MODEL,
        variant_id="v8",
        training_seed=0,
        allow_smoke=True,
    )

    assert model.run_id == SMOKE_RUN_ID
    assert model.variant_id == "v8"
    assert model.training_seed == 0
    assert model.smoke is True
    assert model.model_sha256 == "af0b7553781222d341d238631748cbc86359f8fad6045a6df17e02694882afd5"
    assert model.manifest_path.name == f"{SMOKE_RUN_ID}.manifest.json"

    with pytest.raises(ValueError, match="smoke training model"):
        validate_training_model(
            ROOT,
            protocol,
            model_path=SMOKE_MODEL,
            variant_id="v8",
            training_seed=0,
            allow_smoke=False,
        )
    with pytest.raises(ValueError, match="variant"):
        validate_training_model(
            ROOT,
            protocol,
            model_path=SMOKE_MODEL,
            variant_id="crc8",
            training_seed=0,
            allow_smoke=True,
        )
    with pytest.raises(ValueError, match="training_seed"):
        validate_training_model(
            ROOT,
            protocol,
            model_path=SMOKE_MODEL,
            variant_id="v8",
            training_seed=1,
            allow_smoke=True,
        )


def test_model_input_cannot_escape_frozen_raw_evidence_root(tmp_path):
    protocol, _ = load_frozen_protocol(ROOT)
    outside = tmp_path / "invented.model.zip"
    outside.write_bytes(b"not a model")

    with pytest.raises(ValueError, match="raw evidence root"):
        validate_training_model(
            ROOT,
            protocol,
            model_path=outside,
            variant_id="v8",
            training_seed=0,
            allow_smoke=True,
        )


def test_policy_spec_rejects_ambiguous_fixed_and_learned_inputs():
    fixed = build_policy_spec(
        policy_kind="fixed",
        variant_id="v8",
        fixed_action=4,
        training_model=None,
    )
    assert fixed.as_dict() == {
        "fixed_action": 4,
        "kind": "fixed",
        "policy_id": "fixed_a4_v8",
        "training_model": None,
        "training_seed": None,
        "variant_id": "v8",
    }

    with pytest.raises(ValueError, match="fixed_action"):
        build_policy_spec(
            policy_kind="fixed",
            variant_id="v8",
            fixed_action=None,
            training_model=None,
        )
    with pytest.raises(ValueError, match="training model"):
        build_policy_spec(
            policy_kind="dqn",
            variant_id="v8",
            fixed_action=None,
            training_model=None,
        )


def test_learned_policy_spec_carries_exact_model_provenance():
    protocol, _ = load_frozen_protocol(ROOT)
    model = validate_training_model(
        ROOT,
        protocol,
        model_path=SMOKE_MODEL,
        variant_id="v8",
        training_seed=0,
        allow_smoke=True,
    )
    learned = build_policy_spec(
        policy_kind="dqn",
        variant_id="v8",
        fixed_action=None,
        training_model=model,
    )

    assert learned.policy_id == "dqn_v8_seed0"
    assert learned.training_seed == 0
    assert learned.as_dict()["training_model"]["model_sha256"] == model.model_sha256


def test_evidence_staging_root_is_explicit_absolute_and_not_source_root(tmp_path):
    staging = tmp_path / "staging"
    resolved = resolve_evidence_repo_root(
        ROOT,
        staging,
        table_grade=True,
    )
    assert resolved == staging.resolve()

    with pytest.raises(ValueError, match="absolute"):
        resolve_evidence_repo_root(ROOT, Path("relative/staging"), table_grade=True)
    with pytest.raises(ValueError, match="outside the source repository"):
        resolve_evidence_repo_root(ROOT, ROOT, table_grade=True)


def test_smoke_defaults_to_source_repo_but_table_grade_requires_external_staging():
    assert resolve_evidence_repo_root(ROOT, None, table_grade=False) == ROOT.resolve()
    with pytest.raises(ValueError, match="required for table-grade"):
        resolve_evidence_repo_root(ROOT, None, table_grade=True)
