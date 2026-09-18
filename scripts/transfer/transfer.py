#!/usr/bin/env python3
"""Unified entry point for EvolveMem transfer experiments.

This module is intentionally a small dispatcher rather than a second copy of
the benchmark harness.  The two existing MemBench runners are kept as the
single implementation of their respective protocols and are invoked here in
a subprocess:

``replay``
    Strict answer-only replay.  The source run's final answer messages and
    retrieved context are replayed byte-for-byte; only the answer model is
    changed.

``frozen``
    Frozen-harness evaluation.  The source retrieval configuration, memory,
    embedding index, and QA order are frozen while the target answer model is
    evaluated.  This includes the target harness's intent planner, so it is
    not equivalent to strict answer-only replay.

``plan``
    Provider-free cross-dataset protocol manifest.  It records the source
    evolution dataset and target evaluation dataset and hashes any supplied
    source artifacts.  It deliberately does *not* run an evaluator: the
    source and target datasets use different isolation and prompt contracts,
    so a MemBench-only frozen runner must not be silently reused for Table 6.

``validate``
    Provider-free integrity checks for a transfer plan or completed runner
    manifest.  It is intended as a gate before a result is copied into a
    paper table.

The old ``scripts/run_cross_backbone_*.py`` paths remain valid.  Keeping the
dispatcher thin makes old checkpoints reproducible while giving new runs one
stable location and a clear protocol name.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"

_LEGACY_RUNNERS = {
    "replay": SCRIPTS / "run_cross_backbone_answer_replay.py",
    "frozen": SCRIPTS / "run_cross_backbone_frozen.py",
}

_DATASET_RUNNER = SCRIPTS / "transfer" / "run_cross_dataset.py"

_ALIASES = {
    "answer-replay": "replay",
    "cross-backbone-replay": "replay",
    "cross-backbone-frozen": "frozen",
    "harness": "frozen",
    # These aliases are intentionally plan-only.  They make the distinction
    # visible in shell history instead of inviting a dataset-mismatched run.
    "cross-dataset": "plan",
    "dataset": "plan",
    "dataset-plan": "plan",
    "cross-dataset-run": "dataset-run",
    "dataset-transfer": "dataset-run",
    "manifest": "validate",
}


def _sha256(path: Path) -> str | None:
    """Return a deterministic SHA-256 for a file or directory.

    Directory hashes include relative names and file bytes in lexical order;
    absolute paths and symlinks are excluded so the value is portable between
    checkouts.
    """

    if not path.exists():
        return None
    digest = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    for child in sorted(path.rglob("*")):
        if not child.is_file() or child.is_symlink():
            continue
        digest.update(str(child.relative_to(path)).encode("utf-8"))
        digest.update(b"\0")
        with child.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def _print_help() -> None:
    print(
        """Usage: python3 scripts/transfer/transfer.py <command> [options]

Commands:
  replay       Strict answer-only cross-backbone replay (MemBench)
  frozen       Frozen-harness cross-backbone evaluation (MemBench)
  plan         Provider-free cross-dataset transfer manifest (Table 6)
  dataset-run  Run cross-dataset transfer with target-native SG memory
  validate     Provider-free manifest/hash validation
  info         Print the supported protocols and their freeze boundaries

Aliases:
  answer-replay, cross-backbone-replay, cross-backbone-frozen, harness,
  cross-dataset, dataset, dataset-plan, manifest

Use '<command> --help' for the underlying runner's complete options.

Examples:
  python3 scripts/transfer/transfer.py replay --help
  python3 scripts/transfer/transfer.py frozen --help
  python3 scripts/transfer/transfer.py plan --help
  python3 scripts/transfer/transfer.py dataset-run --help
  python3 scripts/transfer/transfer.py validate --help
"""
    )


def _print_info() -> None:
    payload = {
        "root": str(ROOT),
        "protocols": {
            "replay": {
                "dataset": "membench-lowlevel504",
                "changes": ["answer_model"],
                "frozen": [
                    "source answer prompts",
                    "retrieved context",
                    "intent plan",
                    "memory",
                    "QA order",
                ],
                "provider_calls": "answer generation only",
            },
            "frozen": {
                "dataset": "membench-lowlevel504",
                "changes": ["answer_model", "planner_model (same target LLM)"],
                "frozen": [
                    "retrieval config",
                    "memory",
                    "embedding model",
                    "QA order",
                ],
                "provider_calls": "target harness answer/planner only",
            },
            "plan": {
                "dataset": "source dataset -> evaluation dataset",
                "changes": ["evaluation dataset"],
                "frozen": [
                    "source evolution artifacts",
                    "source model and seed",
                    "target adapter and scoring contract",
                ],
                "provider_calls": 0,
                "status": "manifest only; no evaluator is invoked",
            },
            "validate": {
                "provider_calls": 0,
                "checks": [
                    "required protocol fields",
                    "source artifact existence",
                    "source artifact SHA-256",
                    "zero-memory-mutation marker",
                ],
            },
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _plan_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scripts/transfer/transfer.py plan",
        description=(
            "Create a provider-free cross-dataset transfer manifest.  This "
            "does not evaluate QA or make API calls."
        ),
    )
    parser.add_argument(
        "--source-dataset", required=True, choices=("locomo", "membench"),
        help="dataset on which the frozen state was evolved",
    )
    parser.add_argument(
        "--eval-dataset", "--target-dataset", dest="eval_dataset",
        required=True, choices=("locomo", "membench"),
        help="dataset used for the transfer evaluation",
    )
    parser.add_argument(
        "--evolve-model", default="qwen3.6-flash",
        help="model that produced the source state",
    )
    parser.add_argument(
        "--answer-model", default=None,
        help="answer model used by the eventual target evaluator",
    )
    parser.add_argument(
        "--source-run", type=Path, default=None,
        help="optional source run directory for provenance",
    )
    parser.add_argument(
        "--source-config", "--config-source", dest="source_config",
        type=Path, required=True,
        help="source retrieval/evolution config (hash recorded, not rewritten)",
    )
    parser.add_argument("--source-memory", type=Path, default=None)
    parser.add_argument(
        "--target-data", type=Path, required=True,
        help="target dataset tree/file (hash recorded)",
    )
    parser.add_argument(
        "--target-memory", type=Path, required=True,
        help="target-native frozen memory (hash recorded)",
    )
    parser.add_argument(
        "--target-memory-provenance",
        choices=("unsupervised_base", "target_adapted_with_gold"),
        default="unsupervised_base",
        help=(
            "whether target memory came only from raw conversations or was "
            "adapted with target QA/gold; the latter is not zero-shot"
        ),
    )
    parser.add_argument(
        "--memory-policy",
        choices=("target-native", "source-global-stress", "source-stress"),
        default="target-native",
        help=(
            "cross-dataset memory policy; target-native is the Table-6-safe "
            "default, source-global-stress must be explicitly labeled"
        ),
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def _resolve_optional(path: Path | None) -> Path | None:
    return path.expanduser().resolve() if path is not None else None


def _write_dataset_plan(argv: Sequence[str]) -> int:
    args = _plan_parser().parse_args(list(argv))
    if args.source_dataset == args.eval_dataset:
        raise SystemExit("--source-dataset and --eval-dataset must differ for a transfer plan")
    memory_policy = (
        "source-global-stress"
        if args.memory_policy == "source-stress"
        else args.memory_policy
    )
    if args.source_memory is not None and memory_policy != "source-global-stress":
        raise SystemExit(
            "--source-memory is disabled for the Table-6 target-native protocol; "
            "use --memory-policy source-global-stress to opt into a separately labelled stress test"
        )
    if memory_policy == "source-global-stress" and args.source_memory is None:
        raise SystemExit(
            "--memory-policy source-global-stress requires --source-memory"
        )

    source_run = _resolve_optional(args.source_run)
    source_config = _resolve_optional(args.source_config)
    source_memory = _resolve_optional(args.source_memory)
    target_data = _resolve_optional(args.target_data)
    target_memory = _resolve_optional(args.target_memory)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    artifacts: dict[str, dict[str, Any]] = {}
    for label, path in (
        ("source_run", source_run),
        ("source_config", source_config),
        ("source_memory", source_memory),
        ("target_data", target_data),
        ("target_memory", target_memory),
    ):
        if path is None:
            continue
        artifacts[label] = {
            "path": _display_path(path),
            "exists": path.exists(),
            "sha256": _sha256(path),
        }

    plan = {
        "protocol": "cross_dataset_config_only_v1",
        "status": (
            "STRESS_PLAN_NOT_FOR_TABLE6"
            if memory_policy == "source-global-stress"
            else "PLANNED_NOT_RUN"
        ),
        "provider_calls": 0,
        "source_dataset": args.source_dataset,
        "evaluation_dataset": args.eval_dataset,
        "evolve_model": args.evolve_model,
        "answer_model": args.answer_model or args.evolve_model,
        "seed": args.seed,
        "memory_policy": memory_policy,
        "memory_provenance": (
            "source-memory-stress"
            if memory_policy == "source-global-stress"
            else "target-native"
        ),
        "target_memory_provenance": args.target_memory_provenance,
        "target_gold_used": args.target_memory_provenance == "target_adapted_with_gold",
        "target_memory_pipeline": {
            "stage": (
                "target_adapted_evolution"
                if args.target_memory_provenance == "target_adapted_with_gold"
                else "raw_session_extraction"
            ),
            "gold_used": args.target_memory_provenance == "target_adapted_with_gold",
            "extractor_code_sha256": None,
            "model": None,
            "seed": None,
        },
        "source_memory_used": memory_policy == "source-global-stress",
        "source_config_sha256": artifacts.get("source_config", {}).get("sha256"),
        "target_data_sha256": artifacts.get("target_data", {}).get("sha256"),
        "target_memory_sha256": artifacts.get("target_memory", {}).get("sha256"),
        "planner_model": None,
        "qid_order_hash": None,
        "n": None,
        "artifacts": artifacts,
        "freeze_boundary": {
            "source_evolution_state": True,
            "source_retrieval_config": True,
            "source_memory": memory_policy == "source-global-stress",
            "target_native_memory": memory_policy == "target-native",
            "source_model": True,
            "target_dataset_adapter": "must be selected explicitly",
            "target_answer_and_scoring": "must be evaluated with target adapter",
            "target_feedback_enters_source_state": False,
            "source_memory_allowed": memory_policy == "source-global-stress",
        },
        "config_projection": {
            "status": "pending_target_adapter",
            "kept": [],
            "dropped": [],
            "defaulted": [],
            "note": "The target evaluator must fill this before reporting a Table-6 cell.",
        },
        "target_evaluation": {
            "data_sha256": artifacts.get("target_data", {}).get("sha256"),
            "memory_sha256": artifacts.get("target_memory", {}).get("sha256"),
            "memory_provenance": args.target_memory_provenance,
            "qid_order_hash": None,
            "n": None,
            "planner_model": None,
            "answer_model": args.answer_model or args.evolve_model,
        },
        "required_runner_contract": {
            "same_qa_order_as_target_manifest": True,
            "record_source_and_target_hashes": True,
            "do_not_use_target_gold_for_retrieval_or_evolution": True,
            "do_not_assume_membench_sample_isolation_for_locomo_memory": True,
        },
        "created_at_unix": time.time(),
    }
    plan_path = output_dir / "transfer_plan.json"
    plan_path.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": plan["status"], "plan": str(plan_path)}, ensure_ascii=False, indent=2))
    return 0


def _validate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scripts/transfer/transfer.py validate",
        description="Validate a transfer plan or completed transfer manifest without provider calls.",
    )
    parser.add_argument(
        "manifest", type=Path,
        help="path to transfer_plan.json, manifest.json, or its containing directory",
    )
    return parser


def _manifest_path(value: Path) -> Path:
    path = value.expanduser().resolve()
    if path.is_dir():
        for name in ("manifest.json", "transfer_plan.json"):
            candidate = path / name
            if candidate.exists():
                return candidate
        raise SystemExit(f"no manifest.json or transfer_plan.json found in {path}")
    if not path.exists():
        raise SystemExit(f"manifest does not exist: {path}")
    return path


def _resolve_recorded_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _validate_manifest(argv: Sequence[str]) -> int:
    args = _validate_parser().parse_args(list(argv))
    path = _manifest_path(args.manifest)
    manifest_file = path
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read JSON manifest {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit("manifest root must be a JSON object")

    errors: list[str] = []
    protocol = str(payload.get("protocol") or payload.get("experiment") or "")
    is_completed_cross_dataset = protocol == "cross_dataset_source_harness_target_sg_memory"
    is_cross_dataset = (
        "cross-dataset-transfer" in protocol
        or "cross_dataset_config_only" in protocol
        or ("source_dataset" in payload and "evaluation_dataset" in payload)
    )
    if is_completed_cross_dataset:
        required = (
            "source_dataset", "evaluation_dataset", "source_config_sha256",
            "target_data_sha256", "target_memory_sha256", "target_qa_order_hash",
            "target_memory_provenance", "memory_mutations", "result_count",
        )
        errors.extend(f"missing field: {key}" for key in required if key not in payload)
        if payload.get("source_dataset") == payload.get("evaluation_dataset"):
            errors.append("source and evaluation datasets are identical")
        provenance = payload.get("target_memory_provenance")
        if provenance not in {"unsupervised_base", "target_adapted_with_gold"}:
            errors.append("completed transfer has unknown target memory provenance")
        expected_gold = provenance == "target_adapted_with_gold"
        if payload.get("target_gold_used") is not expected_gold:
            errors.append("target_gold_used disagrees with target_memory_provenance")
        if payload.get("memory_mutations") not in (0, None):
            errors.append("memory_mutations is non-zero")
        if payload.get("status") not in {"COMPLETE", "COMPLETE_WITH_API_FAILURES"}:
            errors.append(f"run status is not complete: {payload.get('status')}")
        if payload.get("api_audit_passed") is not True:
            errors.append("API audit did not pass")

        # Verify the immutable source/target artifacts and the completed
        # result hash.  Source-run directory hashes are intentionally not
        # recomputed here because they can be multi-gigabyte; the source
        # config/data/memory hashes are the cell identity.
        path_fields = (
            ("source_config", "source_config_sha256"),
            ("target_data", "target_data_sha256"),
            ("target_memory", "target_memory_sha256"),
        )
        for path_key, hash_key in path_fields:
            recorded_path = payload.get(path_key)
            expected = payload.get(hash_key)
            if not recorded_path or not expected:
                continue
            artifact_path = _resolve_recorded_path(str(recorded_path))
            if not artifact_path.exists():
                errors.append(f"missing artifact: {path_key}={artifact_path}")
            elif _sha256(artifact_path) != expected:
                errors.append(f"SHA-256 mismatch: {path_key}={artifact_path}")
        target_memory_path = payload.get("target_memory")
        if target_memory_path and payload.get("memory_hash_after"):
            path = _resolve_recorded_path(str(target_memory_path))
            if path.exists() and _sha256(path) != payload.get("memory_hash_after"):
                errors.append(f"memory_hash_after mismatch: {path}")
        result_path = payload.get("result_path")
        if result_path:
            path = _resolve_recorded_path(str(result_path))
            if not path.exists():
                errors.append(f"missing result file: {path}")
            elif payload.get("result_sha256") and _sha256(path) != payload.get("result_sha256"):
                errors.append(f"result SHA-256 mismatch: {path}")
            elif path.exists():
                try:
                    n_rows = sum(1 for line in path.open(encoding="utf-8") if line.strip())
                    if int(payload.get("result_count") or 0) != n_rows:
                        errors.append(
                            f"result_count mismatch: manifest={payload.get('result_count')} file={n_rows}"
                        )
                except OSError as exc:
                    errors.append(f"cannot inspect result file {path}: {exc}")
        summary_path = payload.get("summary_path")
        if summary_path and payload.get("result_summary_sha256"):
            path = _resolve_recorded_path(str(summary_path))
            if not path.exists() or _sha256(path) != payload.get("result_summary_sha256"):
                errors.append(f"summary SHA-256 mismatch: {path}")
    elif is_cross_dataset:
        required = (
            "source_dataset", "evaluation_dataset", "memory_policy", "artifacts",
            "target_memory_provenance",
        )
        errors.extend(f"missing field: {key}" for key in required if key not in payload)
        if payload.get("source_dataset") == payload.get("evaluation_dataset"):
            errors.append("source and evaluation datasets are identical")
        if payload.get("memory_policy") == "target-native" and payload.get("memory_provenance") != "target-native":
            errors.append("target-native plan has non-target-native memory provenance")
        if payload.get("memory_policy") == "target-native":
            target = payload.get("target_evaluation") or {}
            if not target.get("data_sha256") or not target.get("memory_sha256"):
                errors.append("target-native plan is missing target data/memory hashes")
            if payload.get("target_memory_provenance") not in {
                "unsupervised_base", "target_adapted_with_gold"
            }:
                errors.append("target-native plan has unknown target memory provenance")
            expected_gold = payload.get("target_memory_provenance") == "target_adapted_with_gold"
            if payload.get("target_gold_used") is not expected_gold:
                errors.append("target_gold_used disagrees with target_memory_provenance")
        artifacts = payload.get("artifacts") or {}
        if isinstance(artifacts, dict):
            for label, record in artifacts.items():
                if not isinstance(record, dict) or not record.get("path"):
                    continue
                artifact_path = _resolve_recorded_path(str(record["path"]))
                if not artifact_path.exists():
                    errors.append(f"missing artifact: {label}={artifact_path}")
                    continue
                expected = record.get("sha256")
                if expected and _sha256(artifact_path) != expected:
                    errors.append(f"SHA-256 mismatch: {label}={artifact_path}")
    else:
        # Both legacy transfer runners write memory_mutations=0.  Check this
        # invariant and the hashes they expose, without assuming one exact
        # manifest schema for old checkpoints.
        if not any(
            payload.get(key)
            for key in ("completed_at_unix", "result_sha256", "result_summary_sha256")
        ):
            errors.append("manifest has no completion marker; run is incomplete")
        if payload.get("memory_mutations", 0) not in (0, None):
            errors.append("memory_mutations is non-zero")
        source_hashes = payload.get("source_hashes")
        if isinstance(source_hashes, dict):
            for key, expected in source_hashes.items():
                if not expected:
                    continue
                # Source paths are named separately in the frozen runner.
                field = {
                    "config_summary_sha256": "config_summary",
                    "memory_snapshot_sha256": "memory_snapshot",
                }.get(key)
                if field and payload.get(field):
                    source_path = Path(str(payload[field])).expanduser()
                    if not source_path.is_absolute():
                        source_path = ROOT / source_path
                    if not source_path.exists() or _sha256(source_path) != expected:
                        errors.append(f"SHA-256 mismatch: {field}={source_path}")
        if payload.get("source_results") and payload.get("source_results_sha256"):
            source_path = Path(str(payload["source_results"])).expanduser()
            if not source_path.is_absolute():
                source_path = ROOT / source_path
            if not source_path.exists() or _sha256(source_path) != payload["source_results_sha256"]:
                errors.append(f"SHA-256 mismatch: source_results={source_path}")

    is_plan_only = str(payload.get("status") or "").startswith(("PLANNED", "STRESS_PLAN"))
    completed_result = bool(not is_plan_only and not errors)
    smoke_result = bool(payload.get("smoke"))
    result = {
        "manifest": str(manifest_file),
        "protocol": protocol,
        "status": "PASS" if not errors else "FAIL",
        "provider_calls": 0,
        "errors": errors,
        "result_ready": completed_result,
        "table_ready": bool(completed_result and not smoke_result),
        "smoke": smoke_result,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


def _run_legacy(command: str, argv: Sequence[str]) -> int:
    script = _LEGACY_RUNNERS[command]
    if not script.exists():
        raise FileNotFoundError(f"legacy transfer runner is missing: {script}")
    # Use a subprocess so the historical parser, signal handling, and module
    # globals remain exactly as they were for old commands.
    try:
        completed = subprocess.run(
            [sys.executable, str(script), *argv],
            cwd=str(ROOT),
            check=False,
        )
    except KeyboardInterrupt:
        # Keep an interrupted provider run resumable and avoid printing a
        # second traceback from the dispatcher itself.
        return 130
    return int(completed.returncode)


def _run_dataset(argv: Sequence[str]) -> int:
    if not _DATASET_RUNNER.exists():
        raise FileNotFoundError(f"cross-dataset runner is missing: {_DATASET_RUNNER}")
    try:
        completed = subprocess.run(
            [sys.executable, str(_DATASET_RUNNER), *argv],
            cwd=str(ROOT),
            check=False,
        )
    except KeyboardInterrupt:
        return 130
    return int(completed.returncode)


def main(argv: Sequence[str] | None = None) -> int:
    tokens = list(sys.argv[1:] if argv is None else argv)
    if not tokens or tokens[0] in {"-h", "--help"}:
        _print_help()
        return 0
    if tokens[0] in {"--version", "-V"}:
        print("transfer-cli 1.0")
        return 0

    raw_command = tokens.pop(0)
    command = _ALIASES.get(raw_command, raw_command)
    if command == "info":
        if tokens and tokens != ["--help"]:
            raise SystemExit("info does not accept positional options")
        _print_info()
        return 0
    if command == "plan":
        return _write_dataset_plan(tokens)
    if command == "validate":
        return _validate_manifest(tokens)
    if command == "dataset-run":
        return _run_dataset(tokens)
    if command in _LEGACY_RUNNERS:
        return _run_legacy(command, tokens)

    _print_help()
    print(f"\nerror: unknown command {raw_command!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
