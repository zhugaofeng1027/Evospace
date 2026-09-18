"""Durable, round-scoped provenance for memory evolution experiments.

The ledger is deliberately independent from any concrete evolution policy.  It
assigns experiment-local stable IDs, persists a complete snapshot after every
transition, validates event coverage, and writes resumable engine checkpoints.
Policy code can therefore add SPLIT/MERGE/etc. later without changing the
storage contract introduced by Stage 0.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
MEMORY_OPERATIONS = frozenset({
    "ADD",
    "UPDATE",
    "SPLIT",
    "MERGE",
    "QUARANTINE",
    "SUPERSEDE",
    "RESTORE",
    "NOOP",
})
_STABLE_ID_RE = re.compile(r"^M\d{6,}$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _json_safe(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _memory_sort_key(memory: dict) -> tuple[int, str]:
    memory_id = str(memory.get("memory_id") or "")
    if _STABLE_ID_RE.fullmatch(memory_id):
        return int(memory_id[1:]), memory_id
    return 10**18, memory_id


@dataclass(frozen=True)
class ResumeCheckpoint:
    """Last fully validated state from which an experiment may continue."""

    round_id: int
    memories: list[dict]
    engine_state: dict


@dataclass(frozen=True)
class RoundWriteResult:
    """Outcome of one round persistence attempt."""

    round_id: int
    complete: bool
    errors: tuple[str, ...]
    fallback_event_count: int = 0


class MemoryLedger:
    """Persist and validate complete per-round memory evolution state.

    ``max_retries`` means retries *after* the initial write attempt.  The
    default therefore performs up to four attempts, matching the Stage 0
    requirement to retry three times before warning and continuing.
    """

    def __init__(
        self,
        run_dir: str | os.PathLike[str],
        *,
        run_id: str | None = None,
        resume: bool = False,
        max_retries: int = 3,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id or self.run_dir.name
        self.max_retries = max(0, int(max_retries))
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.run_dir / "run_manifest.json"

        self.registry: dict = self._empty_registry()
        self._last_snapshot: dict[str, dict] = {}
        self._last_round = -1
        self._next_event_sequence = 1
        self._round_records: list[dict] = []
        self.failures: list[dict] = []
        self.incomplete = False
        self.checkpoint: ResumeCheckpoint | None = None

        if resume:
            self._load_for_resume()
        else:
            if self.manifest_path.exists():
                raise FileExistsError(
                    f"Stage 0 run already exists at {self.run_dir}; "
                    "use explicit resume mode instead of overwriting it"
                )
            self._persist_run_manifest(status="RUNNING")

    def _empty_registry(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "next_sequence": 1,
            "memories": {},
        }

    # ------------------------------------------------------------------
    # Stable IDs and event construction
    # ------------------------------------------------------------------

    def _new_memory_id(self) -> str:
        sequence = int(self.registry.get("next_sequence", 1))
        memory_id = f"M{sequence:06d}"
        self.registry["next_sequence"] = sequence + 1
        return memory_id

    def ensure_memory_ids(self, memories: Iterable[dict], round_id: int) -> list[dict]:
        """Assign stable, never-reused experiment IDs in place."""
        normalized = list(memories)
        source_to_stable = {
            str(record.get("source_memory_id")): memory_id
            for memory_id, record in self.registry["memories"].items()
            if record.get("source_memory_id") not in (None, "")
        }
        seen: set[str] = set()

        for memory in normalized:
            if not isinstance(memory, dict):
                raise TypeError("Every memory must be a JSON object")

            current_id = str(memory.get("memory_id") or "")
            if current_id in self.registry["memories"] and current_id not in seen:
                stable_id = current_id
            else:
                source_id = memory.get("source_memory_id")
                if source_id in (None, ""):
                    source_id = memory.get("memory_id") or memory.get("id")
                source_key = str(source_id) if source_id not in (None, "") else ""
                stable_id = source_to_stable.get(source_key, "") if source_key else ""
                if not stable_id or stable_id in seen:
                    stable_id = self._new_memory_id()
                if source_key and source_key != stable_id:
                    memory["source_memory_id"] = source_key

            memory["memory_id"] = stable_id
            memory.setdefault("status", "active")
            memory["status"] = str(memory.get("status") or "active").lower()
            seen.add(stable_id)

            record = self.registry["memories"].setdefault(stable_id, {
                "memory_id": stable_id,
                "source_memory_id": memory.get("source_memory_id"),
                "created_round": int(round_id),
            })
            record["last_seen_round"] = int(round_id)
            record["status"] = memory["status"]
            record["content_sha256"] = _sha256_bytes(
                str(memory.get("content") or "").encode("utf-8")
            )

        return normalized

    def build_event(
        self,
        *,
        round_id: int,
        operation: str,
        memory_id: str | None = None,
        before: Any = None,
        after: Any = None,
        source_evidence: Any = None,
        trigger_question_id: str | None = None,
        reason: str | None = None,
        confidence: float | None = None,
        parent_memory_ids: Iterable[str] | None = None,
        result_memory_ids: Iterable[str] | None = None,
        related_memory_ids: Iterable[str] | None = None,
        metadata: dict | None = None,
    ) -> dict:
        """Build one schema-complete event for current or future policies."""
        event = {
            "schema_version": SCHEMA_VERSION,
            "event_id": f"E{self._next_event_sequence:09d}",
            "timestamp": _utc_now(),
            "round": int(round_id),
            "memory_id": memory_id,
            "operation": str(operation).upper(),
            "before": _json_safe(before),
            "after": _json_safe(after),
            "source_evidence": _json_safe(source_evidence),
            "trigger_question_id": trigger_question_id,
            "reason": reason,
            "confidence": confidence,
            "parent_memory_ids": list(parent_memory_ids or []),
            "result_memory_ids": list(result_memory_ids or []),
            "related_memory_ids": list(related_memory_ids or []),
            "metadata": _json_safe(metadata or {}),
        }
        self._next_event_sequence += 1
        errors = self._validate_event(event, expected_round=round_id)
        if errors:
            raise ValueError("Invalid memory event: " + "; ".join(errors))
        return event

    # ------------------------------------------------------------------
    # Round persistence
    # ------------------------------------------------------------------

    def initialize(self, memories: list[dict], engine_state: dict) -> RoundWriteResult:
        """Persist immutable Round 0 baseline before any evolution operation."""
        if self._last_round >= 0:
            raise RuntimeError("Memory ledger baseline has already been initialized")
        return self.persist_round(
            0,
            memories,
            [],
            engine_state,
            baseline=True,
        )

    def persist_round(
        self,
        round_id: int,
        memories: list[dict],
        events: Iterable[dict],
        engine_state: dict,
        *,
        baseline: bool = False,
    ) -> RoundWriteResult:
        """Atomically persist one complete transition and its checkpoint."""
        round_id = int(round_id)
        errors: list[str] = []
        if round_id != self._last_round + 1:
            errors.append(
                f"non-contiguous round: expected {self._last_round + 1}, got {round_id}"
            )

        current_memories = self.ensure_memory_ids(memories, round_id)
        normalized_events = [self._normalize_event(e, round_id) for e in events]
        snapshot = self._build_full_snapshot(
            current_memories,
            normalized_events,
            round_id,
        )

        fallback_events: list[dict] = []
        if not baseline:
            fallback_events = self._fallback_events_for_uncovered_changes(
                snapshot,
                normalized_events,
                round_id,
            )
            if fallback_events:
                normalized_events.extend(fallback_events)
                errors.append(
                    f"{len(fallback_events)} state change(s) lacked explicit events; "
                    "fallback events were generated"
                )

        errors.extend(self._validate_snapshot(snapshot))
        for event in normalized_events:
            errors.extend(self._validate_event(event, expected_round=round_id))

        round_dir = self.run_dir / f"round_{round_id}"
        round_dir.mkdir(parents=True, exist_ok=True)
        artifacts = {
            "memory_snapshot.jsonl": self._jsonl(snapshot),
            "memory_events.jsonl": self._jsonl(normalized_events),
            "stable_memory_ids.json": json.dumps(
                self.registry, ensure_ascii=False, indent=2, sort_keys=True
            ) + "\n",
            "evolution_state.json": json.dumps(
                _json_safe(engine_state), ensure_ascii=False, indent=2, sort_keys=True
            ) + "\n",
        }

        write_failures: list[str] = []
        for filename, payload in artifacts.items():
            ok, message = self._write_with_retry(round_dir / filename, payload)
            if not ok:
                write_failures.append(f"{filename}: {message}")
        errors.extend(write_failures)

        artifact_meta: dict[str, dict] = {}
        for filename in artifacts:
            path = round_dir / filename
            if path.exists():
                artifact_meta[filename] = {
                    "sha256": _sha256_file(path),
                    "bytes": path.stat().st_size,
                    "records": self._record_count(path),
                }

        complete = not errors and len(artifact_meta) == len(artifacts)
        round_manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "round": round_id,
            "status": "COMPLETE" if complete else "INCOMPLETE",
            "baseline": bool(baseline),
            "created_at": _utc_now(),
            "memory_count": len(snapshot),
            "event_count": len(normalized_events),
            "fallback_event_count": len(fallback_events),
            "write_retries": self.max_retries,
            "artifacts": artifact_meta,
            "errors": list(errors),
        }
        manifest_ok, manifest_error = self._write_with_retry(
            round_dir / "round_manifest.json",
            json.dumps(round_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )
        if not manifest_ok:
            errors.append(f"round_manifest.json: {manifest_error}")
            complete = False

        if errors:
            self._mark_incomplete(round_id, errors)

        self._last_snapshot = {
            str(memory["memory_id"]): copy.deepcopy(memory) for memory in snapshot
        }
        self._last_round = round_id
        self._round_records.append({
            "round": round_id,
            "status": "COMPLETE" if complete else "INCOMPLETE",
            "path": f"round_{round_id}",
            "memory_count": len(snapshot),
            "event_count": len(normalized_events),
            "fallback_event_count": len(fallback_events),
        })
        self._persist_run_manifest(status="INCOMPLETE" if self.incomplete else "RUNNING")
        return RoundWriteResult(
            round_id=round_id,
            complete=complete,
            errors=tuple(errors),
            fallback_event_count=len(fallback_events),
        )

    def _build_full_snapshot(
        self,
        memories: list[dict],
        events: list[dict],
        round_id: int,
    ) -> list[dict]:
        current = {
            str(memory["memory_id"]): copy.deepcopy(memory) for memory in memories
        }
        operation_by_id: dict[str, str] = {}
        for event in events:
            ids = [event.get("memory_id")]
            ids.extend(event.get("parent_memory_ids") or [])
            for memory_id in ids:
                if memory_id:
                    operation_by_id[str(memory_id)] = str(event.get("operation") or "")

        # Snapshots contain the complete registry, including inactive memories.
        for memory_id, previous in self._last_snapshot.items():
            if memory_id in current:
                continue
            retained = copy.deepcopy(previous)
            operation = operation_by_id.get(memory_id, "SUPERSEDE")
            if operation == "QUARANTINE":
                retained["status"] = "quarantined"
            elif operation == "RESTORE":
                retained["status"] = "active"
            else:
                retained["status"] = "superseded"
            current[memory_id] = retained

        snapshot = sorted(current.values(), key=_memory_sort_key)
        for memory in snapshot:
            memory_id = str(memory["memory_id"])
            record = self.registry["memories"].setdefault(memory_id, {
                "memory_id": memory_id,
                "source_memory_id": memory.get("source_memory_id"),
                "created_round": round_id,
            })
            record["last_seen_round"] = round_id
            record["status"] = str(memory.get("status") or "active").lower()
            record["content_sha256"] = _sha256_bytes(
                str(memory.get("content") or "").encode("utf-8")
            )
        return snapshot

    def _fallback_events_for_uncovered_changes(
        self,
        snapshot: list[dict],
        events: list[dict],
        round_id: int,
    ) -> list[dict]:
        current = {str(memory["memory_id"]): memory for memory in snapshot}
        changed: dict[str, tuple[str, dict | None, dict | None]] = {}
        for memory_id, after in current.items():
            before = self._last_snapshot.get(memory_id)
            if before is None:
                changed[memory_id] = ("ADD", None, after)
            elif _canonical_json(before) != _canonical_json(after):
                operation = "UPDATE"
                before_status = str(before.get("status") or "active").lower()
                after_status = str(after.get("status") or "active").lower()
                if before_status != after_status:
                    if after_status == "quarantined":
                        operation = "QUARANTINE"
                    elif after_status == "superseded":
                        operation = "SUPERSEDE"
                    elif after_status == "active" and before_status != "active":
                        operation = "RESTORE"
                changed[memory_id] = (operation, before, after)

        allowed_cover_operations = {
            "ADD": {"ADD", "SPLIT", "MERGE", "RESTORE"},
            "UPDATE": {"UPDATE"},
            "QUARANTINE": {"QUARANTINE", "UPDATE"},
            "SUPERSEDE": {"SUPERSEDE", "SPLIT", "MERGE", "UPDATE"},
            "RESTORE": {"RESTORE", "UPDATE"},
        }
        covered: set[str] = set()
        for memory_id, (expected_operation, _, _) in changed.items():
            allowed = allowed_cover_operations[expected_operation]
            for event in events:
                event_ids = [event.get("memory_id")]
                event_ids.extend(event.get("parent_memory_ids") or [])
                event_ids.extend(event.get("result_memory_ids") or [])
                if (
                    memory_id in {str(item) for item in event_ids if item}
                    and event.get("operation") in allowed
                ):
                    covered.add(memory_id)
                    break

        fallbacks = []
        for memory_id in sorted(set(changed) - covered):
            operation, previous_value, current_value = changed[memory_id]
            fallbacks.append(self.build_event(
                round_id=round_id,
                operation=operation,
                memory_id=memory_id,
                before=previous_value,
                after=current_value,
                reason="implicit_state_diff",
                metadata={"fallback": True},
            ))
        return fallbacks

    # ------------------------------------------------------------------
    # Validation and resume
    # ------------------------------------------------------------------

    def _normalize_event(self, event: dict, round_id: int) -> dict:
        if not isinstance(event, dict):
            raise TypeError("Memory events must be JSON objects")
        normalized = {
            "schema_version": event.get("schema_version", SCHEMA_VERSION),
            "event_id": event.get("event_id"),
            "timestamp": event.get("timestamp") or _utc_now(),
            "round": int(event.get("round", round_id)),
            "memory_id": event.get("memory_id"),
            "operation": str(event.get("operation") or "").upper(),
            "before": _json_safe(event.get("before")),
            "after": _json_safe(event.get("after")),
            "source_evidence": _json_safe(event.get("source_evidence")),
            "trigger_question_id": event.get("trigger_question_id"),
            "reason": event.get("reason"),
            "confidence": event.get("confidence"),
            "parent_memory_ids": list(event.get("parent_memory_ids") or []),
            "result_memory_ids": list(event.get("result_memory_ids") or []),
            "related_memory_ids": list(event.get("related_memory_ids") or []),
            "metadata": _json_safe(event.get("metadata") or {}),
        }
        if not normalized["event_id"]:
            normalized["event_id"] = f"E{self._next_event_sequence:09d}"
            self._next_event_sequence += 1
        return normalized

    @staticmethod
    def _validate_event(event: dict, expected_round: int | None = None) -> list[str]:
        errors = []
        required = {
            "schema_version", "event_id", "timestamp", "round", "memory_id",
            "operation", "before", "after", "source_evidence",
            "trigger_question_id", "reason", "confidence",
            "parent_memory_ids", "result_memory_ids", "related_memory_ids",
            "metadata",
        }
        missing = sorted(required - set(event))
        if missing:
            errors.append(f"event missing fields: {', '.join(missing)}")
        if event.get("schema_version") != SCHEMA_VERSION:
            errors.append(
                f"unsupported event schema_version {event.get('schema_version')!r}"
            )
        if not re.fullmatch(r"E\d{9,}", str(event.get("event_id") or "")):
            errors.append(f"invalid event_id {event.get('event_id')!r}")
        operation = str(event.get("operation") or "").upper()
        if operation not in MEMORY_OPERATIONS:
            errors.append(f"unsupported memory operation: {operation!r}")
        if expected_round is not None and event.get("round") != expected_round:
            errors.append(
                f"event {event.get('event_id')} belongs to round "
                f"{event.get('round')}, expected {expected_round}"
            )
        confidence = event.get("confidence")
        if confidence is not None:
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                errors.append("event confidence must be null or numeric")
            elif not 0.0 <= float(confidence) <= 1.0:
                errors.append("event confidence must be between 0 and 1")
        for field in ("parent_memory_ids", "result_memory_ids", "related_memory_ids"):
            if not isinstance(event.get(field), list):
                errors.append(f"event {field} must be a list")
        event_memory_ids = [event.get("memory_id")]
        for field in ("parent_memory_ids", "result_memory_ids", "related_memory_ids"):
            values = event.get(field)
            if isinstance(values, list):
                event_memory_ids.extend(values)
        for memory_id in event_memory_ids:
            if memory_id is not None and not _STABLE_ID_RE.fullmatch(str(memory_id)):
                errors.append(f"event contains invalid stable memory_id {memory_id!r}")
        if operation != "NOOP" and not any([
            event.get("memory_id"),
            event.get("parent_memory_ids"),
            event.get("result_memory_ids"),
        ]):
            errors.append(f"{operation} event must identify at least one memory")
        return errors

    @staticmethod
    def _validate_snapshot(snapshot: list[dict]) -> list[str]:
        errors = []
        seen = set()
        for index, memory in enumerate(snapshot):
            memory_id = memory.get("memory_id") if isinstance(memory, dict) else None
            if not memory_id or not _STABLE_ID_RE.fullmatch(str(memory_id)):
                errors.append(f"snapshot row {index} has invalid stable memory_id")
            elif memory_id in seen:
                errors.append(f"snapshot contains duplicate memory_id {memory_id}")
            else:
                seen.add(memory_id)
            if isinstance(memory, dict) and not memory.get("status"):
                errors.append(f"snapshot memory {memory_id} has no status")
        return errors

    def _load_for_resume(self) -> None:
        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"Cannot resume: {self.manifest_path} does not exist"
            )
        with self.manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        if str(manifest.get("run_id")) != str(self.run_id):
            raise ValueError(
                f"Run id mismatch: manifest={manifest.get('run_id')!r}, "
                f"requested={self.run_id!r}"
            )
        self.incomplete = manifest.get("status") == "INCOMPLETE"
        self.failures = list(manifest.get("failures") or [])
        self._round_records = list(manifest.get("rounds") or [])
        self._next_event_sequence = int(manifest.get("next_event_sequence", 1))

        valid_rounds: list[int] = []
        discovered_rounds: dict[int, tuple[Path, dict]] = {}
        for path in self.run_dir.glob("round_*"):
            try:
                round_id = int(path.name.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            report = self.validate_round(path)
            discovered_rounds[round_id] = (path, report)
            if report["valid"]:
                valid_rounds.append(round_id)
        if not valid_rounds:
            raise RuntimeError("Cannot resume: no fully validated Stage 0 round exists")

        round_id = max(valid_rounds)
        # Preserve failed trailing writes for forensic inspection.  A resumed
        # run may re-create the numeric round, but never silently overwrites
        # the incomplete directory left by the previous process.
        recovery_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        for failed_round, (failed_path, report) in discovered_rounds.items():
            if failed_round <= round_id or report["valid"]:
                continue
            preserved = failed_path.with_name(
                f"{failed_path.name}.incomplete_{recovery_stamp}"
            )
            failed_path.rename(preserved)
            self.failures.append({
                "round": failed_round,
                "timestamp": _utc_now(),
                "error": f"preserved incomplete artifacts at {preserved.name}",
            })
            self.incomplete = True

        round_dir = self.run_dir / f"round_{round_id}"
        snapshot = self._read_jsonl(round_dir / "memory_snapshot.jsonl")
        with (round_dir / "stable_memory_ids.json").open(encoding="utf-8") as handle:
            self.registry = json.load(handle)
        with (round_dir / "evolution_state.json").open(encoding="utf-8") as handle:
            engine_state = json.load(handle)
        self._last_snapshot = {
            str(memory["memory_id"]): copy.deepcopy(memory) for memory in snapshot
        }
        self._last_round = round_id
        max_event_sequence = 0
        for valid_round in sorted(value for value in valid_rounds if value <= round_id):
            event_path = self.run_dir / f"round_{valid_round}" / "memory_events.jsonl"
            for event in self._read_jsonl(event_path):
                event_id = str(event.get("event_id") or "")
                if re.fullmatch(r"E\d+", event_id):
                    max_event_sequence = max(max_event_sequence, int(event_id[1:]))
        self._next_event_sequence = max(
            self._next_event_sequence,
            max_event_sequence + 1,
        )
        self.checkpoint = ResumeCheckpoint(round_id, snapshot, engine_state)
        # Historical failures remain in the manifest for audit, but a new
        # resume attempt starts from a fully validated checkpoint. Only a
        # failure in this attempt should keep the final run status incomplete.
        self.incomplete = False
        self._persist_run_manifest(status="RUNNING")

    @classmethod
    def validate_round(cls, round_dir: str | os.PathLike[str]) -> dict:
        path = Path(round_dir)
        manifest_path = path / "round_manifest.json"
        errors: list[str] = []
        if not manifest_path.exists():
            return {"valid": False, "round": None, "errors": ["missing round_manifest.json"]}
        try:
            with manifest_path.open(encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            return {"valid": False, "round": None, "errors": [str(exc)]}

        if manifest.get("status") != "COMPLETE":
            errors.append(f"round status is {manifest.get('status')!r}")
        artifacts = manifest.get("artifacts") or {}
        required = {
            "memory_snapshot.jsonl",
            "memory_events.jsonl",
            "stable_memory_ids.json",
            "evolution_state.json",
        }
        for filename in sorted(required):
            artifact = artifacts.get(filename)
            file_path = path / filename
            if not artifact:
                errors.append(f"manifest missing artifact {filename}")
                continue
            if not file_path.exists():
                errors.append(f"missing artifact {filename}")
                continue
            if _sha256_file(file_path) != artifact.get("sha256"):
                errors.append(f"checksum mismatch for {filename}")
        try:
            snapshot = cls._read_jsonl(path / "memory_snapshot.jsonl")
            errors.extend(cls._validate_snapshot(snapshot))
            events = cls._read_jsonl(path / "memory_events.jsonl")
            for event in events:
                errors.extend(cls._validate_event(event, manifest.get("round")))
            with (path / "stable_memory_ids.json").open(encoding="utf-8") as handle:
                registry = json.load(handle)
            with (path / "evolution_state.json").open(encoding="utf-8") as handle:
                engine_state = json.load(handle)
            if registry.get("schema_version") != SCHEMA_VERSION:
                errors.append("stable ID registry has unsupported schema_version")
            if not isinstance(registry.get("next_sequence"), int):
                errors.append("stable ID registry next_sequence must be an integer")
            if not isinstance(registry.get("memories"), dict):
                errors.append("stable ID registry memories must be an object")
            snapshot_ids = {memory["memory_id"] for memory in snapshot}
            registry_ids = set((registry.get("memories") or {}).keys())
            if snapshot_ids != registry_ids:
                errors.append("snapshot IDs do not match stable ID registry")
            required_state = {
                "schema_version",
                "next_round",
                "evolution_control",
                "current_retrieval_config",
                "best_f1",
                "best_round",
                "best_config",
                "attempt_history",
                "pending_diff",
                "consec_noaccept",
                "result_rounds",
            }
            missing_state = sorted(required_state - set(engine_state))
            if missing_state:
                errors.append(
                    "evolution_state missing fields: " + ", ".join(missing_state)
                )
            if engine_state.get("schema_version") != SCHEMA_VERSION:
                errors.append("evolution_state has unsupported schema_version")
            if engine_state.get("next_round") != manifest.get("round"):
                errors.append("evolution_state next_round does not match round")
            if manifest.get("memory_count") != len(snapshot):
                errors.append("round manifest memory_count mismatch")
            if manifest.get("event_count") != len(events):
                errors.append("round manifest event_count mismatch")
            for filename, actual_count in (
                ("memory_snapshot.jsonl", len(snapshot)),
                ("memory_events.jsonl", len(events)),
            ):
                declared_count = (artifacts.get(filename) or {}).get("records")
                if declared_count != actual_count:
                    errors.append(f"record count mismatch for {filename}")
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            errors.append(str(exc))
        return {
            "valid": not errors,
            "round": manifest.get("round"),
            "errors": errors,
        }

    @classmethod
    def validate_run(cls, run_dir: str | os.PathLike[str]) -> dict:
        path = Path(run_dir)
        round_paths = sorted(
            (
                item for item in path.glob("round_*")
                if item.is_dir() and item.name.split("_", 1)[1].isdigit()
            ),
            key=lambda item: int(item.name.split("_", 1)[1]),
        )
        reports = [cls.validate_round(round_path) for round_path in round_paths]
        errors = []
        round_ids = [int(round_path.name.split("_", 1)[1]) for round_path in round_paths]
        if round_ids:
            expected = list(range(max(round_ids) + 1))
            if round_ids != expected:
                errors.append(
                    f"non-contiguous rounds: found {round_ids}, expected {expected}"
                )
        else:
            errors.append("no Stage 0 rounds found")
        seen_event_ids: set[str] = set()
        for round_path in round_paths:
            try:
                events = cls._read_jsonl(round_path / "memory_events.jsonl")
            except (OSError, ValueError, TypeError):
                continue
            for event in events:
                event_id = str(event.get("event_id") or "")
                if event_id in seen_event_ids:
                    errors.append(f"duplicate event_id across rounds: {event_id}")
                seen_event_ids.add(event_id)
        manifest_path = path / "run_manifest.json"
        if not manifest_path.exists():
            errors.append("missing run_manifest.json")
        else:
            try:
                with manifest_path.open(encoding="utf-8") as handle:
                    run_manifest = json.load(handle)
                if run_manifest.get("schema_version") != SCHEMA_VERSION:
                    errors.append("run manifest has unsupported schema_version")
                if run_manifest.get("status") != "COMPLETE":
                    errors.append(
                        f"run status is {run_manifest.get('status')!r}, not 'COMPLETE'"
                    )
                expected_last = max(round_ids) if round_ids else -1
                if run_manifest.get("last_round") != expected_last:
                    errors.append("run manifest last_round mismatch")
            except (OSError, json.JSONDecodeError, TypeError) as exc:
                errors.append(str(exc))
        valid = not errors and all(report["valid"] for report in reports)
        return {"valid": valid, "rounds": reports, "errors": errors}

    # ------------------------------------------------------------------
    # Run status and durable writes
    # ------------------------------------------------------------------

    def finalize(self, *, success: bool, error: str | None = None) -> None:
        if error:
            self._mark_incomplete(self._last_round, [error])
        status = "COMPLETE" if success and not self.incomplete else "INCOMPLETE"
        self._persist_run_manifest(status=status, finished=True)

    def _mark_incomplete(self, round_id: int, errors: Iterable[str]) -> None:
        self.incomplete = True
        for error in errors:
            message = str(error)
            self.failures.append({
                "round": round_id,
                "timestamp": _utc_now(),
                "error": message,
            })
            logger.warning("Stage 0 persistence issue in round %s: %s", round_id, message)

    def _persist_run_manifest(self, *, status: str, finished: bool = False) -> None:
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "status": status,
            "updated_at": _utc_now(),
            "finished_at": _utc_now() if finished else None,
            "last_round": self._last_round,
            "next_event_sequence": self._next_event_sequence,
            "write_retries": self.max_retries,
            "rounds": self._round_records,
            "failures": self.failures,
        }
        ok, message = self._write_with_retry(
            self.manifest_path,
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )
        if not ok:
            # There is nowhere safer to persist this final failure.  Keep it in
            # memory and emit a prominent warning without recursively retrying
            # the manifest from _mark_incomplete.
            self.incomplete = True
            logger.warning("Unable to persist run_manifest.json: %s", message)

    def _write_with_retry(self, path: Path, payload: str) -> tuple[bool, str]:
        last_error = ""
        for attempt in range(self.max_retries + 1):
            try:
                self._atomic_write_once(path, payload)
                return True, ""
            except OSError as exc:
                last_error = str(exc)
                if attempt < self.max_retries:
                    time.sleep(0.05 * (attempt + 1))
        return False, last_error or "unknown write failure"

    @staticmethod
    def _atomic_write_once(path: Path, payload: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, tmp_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
            try:
                dir_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                # Directory fsync is unavailable on some filesystems.  The
                # atomic same-directory replace still prevents torn files.
                pass
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    @staticmethod
    def _jsonl(records: Iterable[dict]) -> str:
        return "".join(
            json.dumps(_json_safe(record), ensure_ascii=False, sort_keys=True) + "\n"
            for record in records
        )

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict]:
        records = []
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise TypeError(f"{path}:{line_number} is not a JSON object")
                records.append(value)
        return records

    @staticmethod
    def _record_count(path: Path) -> int | None:
        if path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as handle:
                return sum(1 for line in handle if line.strip())
        return None


__all__ = [
    "MEMORY_OPERATIONS",
    "MemoryLedger",
    "ResumeCheckpoint",
    "RoundWriteResult",
    "SCHEMA_VERSION",
]
