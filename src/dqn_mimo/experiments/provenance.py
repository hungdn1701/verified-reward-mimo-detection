"""Provenance primitives for immutable JWCN R1 experiment artifacts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


PROTOCOL_RELATIVE_PATH = Path("configs/jwcn_r1/protocol.json")
PROTOCOL_DIGEST_RELATIVE_PATH = Path("configs/jwcn_r1/protocol.sha256")


def sha256_bytes(payload: bytes) -> str:
    """Return a lowercase SHA-256 digest for exact bytes."""
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Return a lowercase SHA-256 digest for a file without text conversion."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize strict, stable JSON with a terminal newline."""
    text = json.dumps(
        payload,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )
    return (text + "\n").encode("utf-8")


def load_frozen_protocol(repo_root: str | Path) -> tuple[dict[str, Any], str]:
    """Load the protocol only after its detached digest has been verified."""
    root = Path(repo_root).resolve()
    protocol_path = root / PROTOCOL_RELATIVE_PATH
    digest_path = root / PROTOCOL_DIGEST_RELATIVE_PATH
    protocol_bytes = protocol_path.read_bytes()
    tokens = digest_path.read_text(encoding="utf-8").split()
    if not tokens:
        raise ValueError(f"empty protocol digest file: {digest_path}")
    expected = tokens[0].lower()
    actual = sha256_bytes(protocol_bytes)
    if actual != expected:
        raise ValueError(f"protocol digest mismatch: expected {expected}, observed {actual}")
    protocol = json.loads(protocol_bytes)
    if not isinstance(protocol, dict):
        raise ValueError("frozen protocol must be a JSON object")
    return protocol, actual


def _within_root(root: Path, candidate: Path) -> Path:
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError(f"evidence path escapes repository root: {candidate}") from error
    return resolved


def prepare_evidence_tree(
    repo_root: str | Path,
    protocol: Mapping[str, Any],
) -> dict[str, Path]:
    """Create only the evidence directories declared by the frozen protocol."""
    root = Path(repo_root).resolve()
    artifact_root_value = protocol.get("artifact_root")
    if not isinstance(artifact_root_value, str) or not artifact_root_value:
        raise ValueError("protocol artifact_root must be a non-empty relative path")
    artifact_root_path = Path(artifact_root_value)
    if artifact_root_path.is_absolute():
        raise ValueError("protocol artifact_root must be relative")
    artifact_root = _within_root(root, root / artifact_root_path)

    evidence = protocol.get("evidence")
    if not isinstance(evidence, Mapping):
        raise ValueError("protocol evidence section is missing")
    required = evidence.get("required_subdirectories")
    if not isinstance(required, list) or not required:
        raise ValueError("protocol required_subdirectories must be a non-empty list")

    paths = {"root": artifact_root}
    for name in required:
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ValueError(f"invalid evidence subdirectory name: {name!r}")
        paths[name] = _within_root(root, artifact_root / name)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def dependency_snapshot() -> bytes:
    """Return a deterministic installed-distribution snapshot for each run."""
    entries: set[str] = set()
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if name:
            normalized = name.strip().lower().replace("_", "-")
            entries.add(f"{normalized}=={distribution.version}")
    header = [
        f"python=={platform.python_version()}",
        f"implementation=={platform.python_implementation().lower()}",
    ]
    return ("\n".join(header + sorted(entries)) + "\n").encode("utf-8")


def utc_now() -> str:
    """Return a second-resolution RFC 3339 UTC timestamp."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def git_state(repo_root: str | Path) -> tuple[str, bool]:
    """Return HEAD and whether tracked/untracked source files are dirty."""
    root = Path(repo_root).resolve()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return commit, bool(status.strip())


def build_run_manifest(
    *,
    protocol: Mapping[str, Any],
    git_commit: str,
    dirty_worktree: bool,
    command: Sequence[str],
    start_utc: str,
    end_utc: str,
    training_seed: int | None,
    evaluation_seed: int | None,
    cell: Mapping[str, Any],
    packet_counts: Mapping[str, int],
    artifacts: Mapping[str, str | Path],
    dependency_snapshot: bytes,
    hostname: str | None = None,
    python_version: str | None = None,
) -> dict[str, Any]:
    """Build and validate the protocol-required run manifest."""
    protocol_id = protocol.get("protocol_id")
    if not isinstance(protocol_id, str) or not protocol_id:
        raise ValueError("protocol_id is missing")
    hashes = {
        str(role): sha256_file(path)
        for role, path in sorted(artifacts.items(), key=lambda item: str(item[0]))
    }
    manifest: dict[str, Any] = {
        "protocol_id": protocol_id,
        "git_commit": str(git_commit),
        "dirty_worktree": bool(dirty_worktree),
        "command": [str(part) for part in command],
        "hostname": hostname or socket.gethostname(),
        "python_version": python_version or platform.python_version(),
        "dependency_lock_hash": sha256_bytes(dependency_snapshot),
        "start_utc": str(start_utc),
        "end_utc": str(end_utc),
        "training_seed": training_seed,
        "evaluation_seed": evaluation_seed,
        "cell": dict(cell),
        "packet_counts": {str(key): int(value) for key, value in packet_counts.items()},
        "sha256": hashes,
    }

    evidence = protocol.get("evidence")
    required = evidence.get("required_run_fields") if isinstance(evidence, Mapping) else None
    if not isinstance(required, list):
        raise ValueError("protocol required_run_fields is missing")
    missing = [field for field in required if field not in manifest]
    if missing:
        raise ValueError(f"run manifest is missing required fields: {missing}")
    canonical_json_bytes(manifest)
    return manifest


def write_bytes_exclusive(destination: str | Path, payload: bytes) -> Path:
    """Write a new immutable artifact and refuse an existing destination."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
    return path


def write_manifest_exclusive(
    destination: str | Path,
    manifest: Mapping[str, Any],
) -> Path:
    """Write a canonical manifest and a detached SHA-256 sidecar exclusively."""
    path = Path(destination)
    digest_path = path.with_suffix(path.suffix + ".sha256")
    if path.exists():
        raise FileExistsError(path)
    if digest_path.exists():
        raise FileExistsError(digest_path)

    payload = canonical_json_bytes(manifest)
    write_bytes_exclusive(path, payload)
    digest_payload = f"{sha256_bytes(payload)}  {path.name}\n".encode("ascii")
    write_bytes_exclusive(digest_path, digest_payload)
    return digest_path


def current_command() -> list[str]:
    """Return the exact Python invocation visible to the running process."""
    return [sys.executable, *sys.argv]
