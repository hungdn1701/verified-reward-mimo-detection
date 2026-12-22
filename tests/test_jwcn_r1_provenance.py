"""Contract tests for provenance-complete JWCN R1 experiment artifacts."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _provenance():
    return importlib.import_module("dqn_mimo.experiments.provenance")


def test_load_protocol_verifies_detached_digest():
    provenance = _provenance()
    protocol, digest = provenance.load_frozen_protocol(ROOT)

    assert protocol["protocol_id"] == "jwcn-r1-p0-v1"
    assert digest == "cd30c2931bdc8d250215285b1e4097a9a519dffbf56efada29b04fb7213da8c8"


def test_load_protocol_rejects_bytes_that_do_not_match_detached_digest(tmp_path):
    provenance = _provenance()
    cfg = tmp_path / "configs" / "jwcn_r1"
    cfg.mkdir(parents=True)
    (cfg / "protocol.json").write_text('{"protocol_id":"mutated"}', encoding="utf-8")
    (cfg / "protocol.sha256").write_text("0" * 64 + "  protocol.json\n", encoding="utf-8")

    with pytest.raises(ValueError, match="digest mismatch"):
        provenance.load_frozen_protocol(tmp_path)


def test_prepare_evidence_tree_uses_only_frozen_protocol_path(tmp_path):
    provenance = _provenance()
    protocol = {
        "artifact_root": "results/jwcn_r1/jwcn-r1-p0-v1",
        "evidence": {
            "required_subdirectories": [
                "raw",
                "aggregate",
                "paper_assets",
                "manifests",
            ]
        },
    }
    paths = provenance.prepare_evidence_tree(tmp_path, protocol)

    expected_root = tmp_path / "results" / "jwcn_r1" / "jwcn-r1-p0-v1"
    assert paths["root"] == expected_root
    assert set(paths) == {"root", "raw", "aggregate", "paper_assets", "manifests"}
    assert all(path.is_dir() for path in paths.values())


def test_manifest_has_every_required_field_and_hashes_real_artifact(tmp_path):
    provenance = _provenance()
    protocol, _ = provenance.load_frozen_protocol(ROOT)
    artifact = tmp_path / "raw.json"
    artifact.write_bytes(b'{"packets": 2}\n')
    dependency_snapshot = b"numpy==test\nscipy==test\n"

    manifest = provenance.build_run_manifest(
        protocol=protocol,
        git_commit="a" * 40,
        dirty_worktree=False,
        command=["python", "scripts/run_jwcn_r1.py", "smoke"],
        start_utc="2026-08-25T01:00:00Z",
        end_utc="2026-08-25T01:01:00Z",
        training_seed=0,
        evaluation_seed=10001,
        cell={"channel": "rayleigh", "sigma2_e": 0.1},
        packet_counts={"attempted": 2, "completed": 2},
        artifacts={"raw": artifact},
        dependency_snapshot=dependency_snapshot,
        hostname="MDD",
        python_version="3.10.5",
    )

    required = set(protocol["evidence"]["required_run_fields"])
    assert required <= set(manifest)
    assert manifest["protocol_id"] == protocol["protocol_id"]
    assert manifest["dependency_lock_hash"] == hashlib.sha256(dependency_snapshot).hexdigest()
    assert manifest["sha256"] == {"raw": hashlib.sha256(artifact.read_bytes()).hexdigest()}
    json.dumps(manifest, allow_nan=False)


def test_manifest_writer_is_exclusive_and_has_detached_hash(tmp_path):
    provenance = _provenance()
    manifest = {"protocol_id": "jwcn-r1-p0-v1", "packet_counts": {"completed": 1}}
    destination = tmp_path / "run.json"

    digest_path = provenance.write_manifest_exclusive(destination, manifest)
    serialized = destination.read_bytes()

    assert digest_path == destination.with_suffix(".json.sha256")
    assert (
        digest_path.read_text(encoding="utf-8").split()[0] == hashlib.sha256(serialized).hexdigest()
    )
    with pytest.raises(FileExistsError):
        provenance.write_manifest_exclusive(destination, manifest)
