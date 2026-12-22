#!/usr/bin/env python3
"""Launch or resume the frozen JWCN R1 evaluation matrix without overwrites."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence, TextIO


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dqn_mimo.experiments.jwcn_r1_evaluation import (  # noqa: E402
    resolve_evidence_repo_root,
)
from dqn_mimo.experiments.jwcn_r1_evaluation_matrix import (  # noqa: E402
    THREAD_ENVIRONMENT,
    artifact_completion_state,
    build_evaluation_command,
    build_matrix_binding,
    discover_training_models,
    ensure_matrix_binding,
    evaluation_artifact_paths,
    validate_completed_evaluation,
)
from dqn_mimo.experiments.jwcn_r1_evaluation_plan import (  # noqa: E402
    EvaluationRunSpec,
    expand_evaluation_plan,
    load_evaluation_plan,
)
from dqn_mimo.experiments.provenance import (  # noqa: E402
    git_state,
    load_frozen_protocol,
)


@dataclass(frozen=True)
class ExecutionResult:
    """One child-process outcome and its append-free attempt log."""

    spec: EvaluationRunSpec
    returncode: int
    log_path: Path


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Execute the immutable JWCN R1 evaluation plan with bounded concurrency, "
            "strict model provenance, and validated resume semantics."
        )
    )
    parser.add_argument(
        "--evidence-repo-root",
        type=Path,
        required=True,
        help="Absolute staging root outside the clean source repository.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=10,
        help="Maximum concurrent evaluation processes (default: 10).",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        help="Absolute external log directory; defaults below the staging root.",
    )
    parser.add_argument(
        "--group",
        action="append",
        default=[],
        help="Run only plan entries requested by this frozen group; repeatable.",
    )
    parser.add_argument(
        "--select-run-id",
        action="append",
        default=[],
        help="Run only this exact frozen plan run ID; repeatable.",
    )
    parser.add_argument(
        "--python-executable",
        default=sys.executable,
        help="Python interpreter used for child evaluations (default: current interpreter).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report readiness and resume state without creating files or processes.",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.max_workers <= 64:
        parser.error("--max-workers must be between 1 and 64")
    return args


def _select_runs(
    runs: Sequence[EvaluationRunSpec],
    *,
    groups: Sequence[str],
    run_ids: Sequence[str],
) -> tuple[EvaluationRunSpec, ...]:
    known_groups = {group for run in runs for group in run.requested_by_groups}
    requested_groups = set(groups)
    unknown_groups = sorted(requested_groups - known_groups)
    if unknown_groups:
        raise ValueError(f"unknown frozen evaluation groups: {unknown_groups}")
    by_id = {run.run_id: run for run in runs}
    requested_ids = set(run_ids)
    unknown_ids = sorted(requested_ids - set(by_id))
    if unknown_ids:
        raise ValueError(f"unknown frozen plan run IDs: {unknown_ids}")

    selected = tuple(
        run
        for run in runs
        if (not requested_groups or requested_groups.intersection(run.requested_by_groups))
        and (not requested_ids or run.run_id in requested_ids)
    )
    if not selected:
        raise ValueError("run selectors produced an empty evaluation set")
    return selected


def _external_log_dir(
    requested: Path | None,
    *,
    evidence_repo_root: Path,
    plan_id: str,
    source_commit: str,
) -> Path:
    if requested is None:
        candidate = evidence_repo_root / ".jwcn_r1_execution" / f"{plan_id}_{source_commit[:12]}"
    else:
        if not requested.is_absolute():
            raise ValueError("--log-dir must be an absolute path")
        candidate = requested
    resolved = candidate.resolve()
    try:
        resolved.relative_to(REPO_ROOT.resolve())
    except ValueError:
        return resolved
    raise ValueError("launcher logs must remain outside the source repository")


def _scan_selected_runs(
    selected: Sequence[EvaluationRunSpec],
    *,
    evidence_repo_root: Path,
    protocol,
    protocol_digest: str,
    plan_id: str,
    plan_digest: str,
    source_commit: str,
    model_index,
    validate_complete: bool,
) -> tuple[list[EvaluationRunSpec], list[EvaluationRunSpec], list[dict[str, str]]]:
    pending: list[EvaluationRunSpec] = []
    complete: list[EvaluationRunSpec] = []
    errors: list[dict[str, str]] = []
    for spec in selected:
        paths = evaluation_artifact_paths(evidence_repo_root, protocol, spec.run_id)
        try:
            state = artifact_completion_state(paths)
            if state == "pending":
                pending.append(spec)
                continue
            if not validate_complete:
                errors.append(
                    {
                        "run_id": spec.run_id,
                        "error": "complete evidence cannot be validated until model inventory is ready",
                    }
                )
                continue
            validate_completed_evaluation(
                repo_root=REPO_ROOT,
                evidence_repo_root=evidence_repo_root,
                protocol=protocol,
                protocol_digest=protocol_digest,
                plan_id=plan_id,
                plan_digest=plan_digest,
                evaluation_source_commit=source_commit,
                spec=spec,
                model_index=model_index,
            )
            complete.append(spec)
        except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
            errors.append({"run_id": spec.run_id, "error": str(error)})
    return pending, complete, errors


def _dry_run_report(
    *,
    all_runs: Sequence[EvaluationRunSpec],
    selected: Sequence[EvaluationRunSpec],
    evidence_repo_root: Path,
    protocol,
    protocol_digest: str,
    plan,
    plan_digest: str,
    source_commit: str,
    dirty: bool,
) -> dict:
    model_index = None
    model_error = None
    try:
        model_index = discover_training_models(
            REPO_ROOT,
            protocol,
            all_runs,
            training_source_commit=str(plan["training_source_commit"]),
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        model_error = str(error)
    pending, complete, evidence_errors = _scan_selected_runs(
        selected,
        evidence_repo_root=evidence_repo_root,
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan_id=str(plan["plan_id"]),
        plan_digest=plan_digest,
        source_commit=source_commit,
        model_index=model_index or {},
        validate_complete=model_index is not None,
    )
    return {
        "schema_version": 1,
        "plan_id": plan["plan_id"],
        "plan_sha256": plan_digest,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_digest,
        "evaluation_source_commit": source_commit,
        "source_clean": not dirty,
        "evidence_repo_root": str(evidence_repo_root),
        "full_run_count": len(all_runs),
        "selected_run_count": len(selected),
        "selected_packet_count": sum(run.packet_count for run in selected),
        "pending_run_count": len(pending),
        "validated_complete_run_count": len(complete),
        "evidence_error_count": len(evidence_errors),
        "evidence_errors": evidence_errors,
        "model_ready": model_index is not None,
        "model_error": model_error,
        "ready_for_launch": not dirty and model_index is not None and not evidence_errors,
        "dry_run": True,
    }


def _reserve_attempt_log(log_dir: Path, run_id: str) -> tuple[Path, TextIO]:
    for attempt in range(1, 10_000):
        path = log_dir / f"{run_id}.attempt{attempt:03d}.log"
        try:
            return path, path.open("x", encoding="utf-8", newline="\n")
        except FileExistsError:
            continue
    raise RuntimeError(f"too many existing attempt logs for {run_id}")


def _execute_one(
    spec: EvaluationRunSpec,
    *,
    command: Sequence[str],
    log_dir: Path,
) -> ExecutionResult:
    log_path, log = _reserve_attempt_log(log_dir, spec.run_id)
    environment = os.environ.copy()
    environment.update(THREAD_ENVIRONMENT)
    with log:
        log.write(json.dumps({"command": list(command)}, sort_keys=True) + "\n")
        log.flush()
        result = subprocess.run(
            list(command),
            cwd=REPO_ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
        log.write(json.dumps({"returncode": result.returncode}, sort_keys=True) + "\n")
    return ExecutionResult(spec=spec, returncode=result.returncode, log_path=log_path)


def _run_pending(
    pending: Sequence[EvaluationRunSpec],
    *,
    max_workers: int,
    python_executable: str,
    evidence_repo_root: Path,
    log_dir: Path,
    protocol,
    protocol_digest: str,
    plan,
    plan_digest: str,
    source_commit: str,
    model_index,
) -> tuple[list[str], list[dict[str, str]]]:
    iterator: Iterator[EvaluationRunSpec] = iter(pending)
    completed: list[str] = []
    failures: list[dict[str, str]] = []
    active: dict[Future[ExecutionResult], EvaluationRunSpec] = {}

    def submit(executor: ThreadPoolExecutor, spec: EvaluationRunSpec) -> None:
        command = build_evaluation_command(
            spec,
            python_executable=python_executable,
            repo_root=REPO_ROOT,
            evidence_repo_root=evidence_repo_root,
            model_index=model_index,
        )
        future = executor.submit(_execute_one, spec, command=command, log_dir=log_dir)
        active[future] = spec

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for _ in range(min(max_workers, len(pending))):
            submit(executor, next(iterator))
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                spec = active.pop(future)
                try:
                    result = future.result()
                    if result.returncode != 0:
                        raise RuntimeError(
                            f"child exited {result.returncode}; log={result.log_path}"
                        )
                    validate_completed_evaluation(
                        repo_root=REPO_ROOT,
                        evidence_repo_root=evidence_repo_root,
                        protocol=protocol,
                        protocol_digest=protocol_digest,
                        plan_id=str(plan["plan_id"]),
                        plan_digest=plan_digest,
                        evaluation_source_commit=source_commit,
                        spec=spec,
                        model_index=model_index,
                    )
                    completed.append(spec.run_id)
                    print(
                        json.dumps(
                            {
                                "status": "validated_complete",
                                "run_id": spec.run_id,
                                "completed_this_invocation": len(completed),
                            },
                            sort_keys=True,
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
                except Exception as error:  # child/runtime failures must stop new submissions
                    failures.append({"run_id": spec.run_id, "error": str(error)})
                    print(
                        json.dumps(
                            {"status": "failed", "run_id": spec.run_id, "error": str(error)},
                            sort_keys=True,
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
            while not failures and len(active) < max_workers:
                try:
                    submit(executor, next(iterator))
                except StopIteration:
                    break
    return completed, failures


@contextmanager
def _exclusive_launcher_lock(path: Path, payload: dict) -> Iterator[None]:
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        descriptor = os.open(path, flags)
    except FileExistsError as error:
        raise RuntimeError(
            f"launcher lock already exists; inspect the active/stale supervisor before retrying: {path}"
        ) from error
    created = True
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.write("\n")
        yield
    finally:
        if created:
            path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    args = _parse_arguments(argv)
    protocol, protocol_digest = load_frozen_protocol(REPO_ROOT)
    plan, plan_digest = load_evaluation_plan(REPO_ROOT)
    all_runs = expand_evaluation_plan(protocol, plan)
    selected = _select_runs(all_runs, groups=args.group, run_ids=args.select_run_id)
    evidence_repo_root = resolve_evidence_repo_root(
        REPO_ROOT,
        args.evidence_repo_root,
        table_grade=True,
    )
    source_commit, dirty = git_state(REPO_ROOT)

    if args.dry_run:
        report = _dry_run_report(
            all_runs=all_runs,
            selected=selected,
            evidence_repo_root=evidence_repo_root,
            protocol=protocol,
            protocol_digest=protocol_digest,
            plan=plan,
            plan_digest=plan_digest,
            source_commit=source_commit,
            dirty=dirty,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if dirty:
        raise SystemExit("refusing table-grade matrix launch from a dirty source worktree")
    model_index = discover_training_models(
        REPO_ROOT,
        protocol,
        all_runs,
        training_source_commit=str(plan["training_source_commit"]),
    )
    binding = build_matrix_binding(
        protocol=protocol,
        protocol_digest=protocol_digest,
        plan=plan,
        plan_digest=plan_digest,
        evaluation_source_commit=source_commit,
        runs=all_runs,
        model_index=model_index,
    )
    log_dir = _external_log_dir(
        args.log_dir,
        evidence_repo_root=evidence_repo_root,
        plan_id=str(plan["plan_id"]),
        source_commit=source_commit,
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    lock_path = log_dir / ".launcher.lock"
    lock_payload = {
        "pid": os.getpid(),
        "plan_id": plan["plan_id"],
        "source_commit": source_commit,
        "selected_run_count": len(selected),
    }
    with _exclusive_launcher_lock(lock_path, lock_payload):
        binding_path, binding_digest_path, binding_created = ensure_matrix_binding(
            evidence_repo_root,
            protocol,
            binding,
        )
        pending, already_complete, evidence_errors = _scan_selected_runs(
            selected,
            evidence_repo_root=evidence_repo_root,
            protocol=protocol,
            protocol_digest=protocol_digest,
            plan_id=str(plan["plan_id"]),
            plan_digest=plan_digest,
            source_commit=source_commit,
            model_index=model_index,
            validate_complete=True,
        )
        if evidence_errors:
            raise SystemExit(
                "invalid or partial immutable evidence blocks resume: "
                + json.dumps(evidence_errors, sort_keys=True)
            )
        completed_now, failures = _run_pending(
            pending,
            max_workers=args.max_workers,
            python_executable=str(args.python_executable),
            evidence_repo_root=evidence_repo_root,
            log_dir=log_dir,
            protocol=protocol,
            protocol_digest=protocol_digest,
            plan=plan,
            plan_digest=plan_digest,
            source_commit=source_commit,
            model_index=model_index,
        )

    report = {
        "schema_version": 1,
        "plan_id": plan["plan_id"],
        "plan_sha256": plan_digest,
        "evaluation_source_commit": source_commit,
        "matrix_binding": str(binding_path),
        "matrix_binding_sha256": str(binding_digest_path),
        "matrix_binding_created": binding_created,
        "selected_run_count": len(selected),
        "already_validated_complete": len(already_complete),
        "validated_complete_this_invocation": len(completed_now),
        "failed_count": len(failures),
        "failures": failures,
        "not_started_after_failure": len(selected)
        - len(already_complete)
        - len(completed_now)
        - len(failures),
        "log_dir": str(log_dir),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
