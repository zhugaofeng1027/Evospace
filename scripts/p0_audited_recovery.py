"""Allowlisted recovery for provider calls interrupted between start/finish.

The original provider ledger is immutable.  A reviewed orphan is charged as
an attempt, and any retry is written to a sibling ``audited_recovery`` ledger.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def _events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class RecoveryPolicy:
    def __init__(self, root: Path, manifest: dict):
        self.root = Path(root).resolve()
        self.approved = dict(manifest.get("approved_recovery_phases") or {})

    def api(self, context, original_api, directory, cap: int, temperature: float = 0.0):
        phase = Path(directory).resolve()
        log = phase / "provider_attempts.jsonl"
        events = _events(log)
        starts = {event["id"]: event for event in events if event.get("event") == "start"}
        finishes = {event["id"]: event for event in events if event.get("event") == "finish"}
        pending = sorted(set(starts) - set(finishes))
        if not pending:
            return original_api(context, phase, cap, temperature)

        relative = str(phase.relative_to(self.root))
        approval = self.approved.get(relative)
        if approval is None:
            raise RuntimeError(f"unreviewed unresolved provider phase: {relative}")
        actual_hash = hashlib.sha256(log.read_bytes()).hexdigest()
        if actual_hash != approval.get("provider_log_sha256"):
            raise RuntimeError(f"recovery ledger hash mismatch: {relative}")
        if pending != list(approval.get("pending_ids") or []):
            raise RuntimeError(f"recovery pending-id mismatch: {relative}")
        request_hashes = [starts[attempt_id].get("request_hash") for attempt_id in pending]
        if request_hashes != list(approval.get("request_hashes") or []):
            raise RuntimeError(f"recovery request-hash mismatch: {relative}")

        recovery_dir = phase / "audited_recovery"
        recovery_events = _events(recovery_dir / "provider_attempts.jsonl")
        recovery_starts = {event["id"] for event in recovery_events if event.get("event") == "start"}
        recovery_finishes = {event["id"] for event in recovery_events if event.get("event") == "finish"}
        if recovery_starts - recovery_finishes:
            raise RuntimeError(f"unresolved audited recovery attempt: {relative}")
        used = len(starts) + len(recovery_starts)
        remaining = min(int(cap), max(0, 3 - used))
        if remaining <= 0:
            raise RuntimeError(f"recovery attempt budget exhausted: {relative}")

        note = {
            "status": "prior attempt outcome unknown; charged and preserved",
            "prior_ids": pending,
            "request_hashes": request_hashes,
            "new_attempt_limit": remaining,
            "recovery_ledger": str((recovery_dir / "provider_attempts.jsonl").relative_to(self.root)),
        }
        note_path = phase / "recovery_note.json"
        temp_path = note_path.with_name(f"{note_path.name}.tmp.{os.getpid()}")
        temp_path.write_text(json.dumps(note, ensure_ascii=False, indent=2) + "\n")
        os.replace(temp_path, note_path)
        return original_api(context, recovery_dir, remaining, temperature)


def install_context_recovery(context_module, root: Path, manifest: dict):
    """Replace a module's Context class with the allowlisted recovery wrapper."""
    base_context = context_module.Context
    original_api = base_context.api
    policy = RecoveryPolicy(root, manifest)

    class AuditedRecoveryContext(base_context):
        def api(self, directory, cap, temperature=0.0):
            return policy.api(self, original_api, directory, cap, temperature)

    context_module.Context = AuditedRecoveryContext
    return AuditedRecoveryContext
