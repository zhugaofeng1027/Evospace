from __future__ import annotations

import json

from evolvemem.api_cache import APICacheTracker


def test_tracker_writes_live_ledger_and_summary(tmp_path) -> None:
    tracker = APICacheTracker(
        ledger_path=tmp_path / "api_calls.jsonl",
        summary_path=tmp_path / "api_cache_summary.json",
        summary_interval=2,
    )
    tracker.record({
        "success": True,
        "attempts": 1,
        "cache_control_applied": True,
        "cached_tokens": 0,
        "prompt_tokens": 100,
    })
    tracker.record({
        "success": True,
        "attempts": 1,
        "cache_control_applied": True,
        "cached_tokens": 80,
        "prompt_tokens": 100,
    })

    summary = json.loads((tmp_path / "api_cache_summary.json").read_text())
    rows = (tmp_path / "api_calls.jsonl").read_text().splitlines()
    assert len(rows) == 2
    assert summary["logical_calls"] == 2
    assert summary["provider_cache_hits"] == 1
    assert summary["provider_cache_hit_rate"] == 0.5
    assert summary["cached_token_rate"] == 0.4


def test_tracker_counts_failed_calls_without_marking_them_eligible() -> None:
    tracker = APICacheTracker()
    tracker.record({
        "success": False,
        "attempts": 3,
        "cache_control_applied": True,
        "cached_tokens": 0,
    })
    snapshot = tracker.snapshot()

    assert snapshot["failed_calls"] == 1
    assert snapshot["provider_attempts"] == 3
    assert snapshot["cache_control_applied_successes"] == 0

