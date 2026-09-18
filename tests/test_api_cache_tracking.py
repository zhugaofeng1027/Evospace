from __future__ import annotations

import json
from types import SimpleNamespace

from evolvemem.api_cache import APICacheTracker, make_tracked_llm_call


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


def test_tracker_resume_loads_existing_ledger_before_writing_summary(tmp_path) -> None:
    ledger = tmp_path / "api_calls.jsonl"
    summary = tmp_path / "api_cache_summary.json"
    ledger.write_text(json.dumps({
        "success": True,
        "attempts": 1,
        "cache_control_applied": True,
        "cached_tokens": 50,
        "prompt_tokens": 100,
    }) + "\n")
    tracker = APICacheTracker(ledger_path=ledger, summary_path=summary)

    tracker.load_existing_ledger()
    tracker.write_summary()

    restored = json.loads(summary.read_text())
    assert restored["logical_calls"] == 1
    assert restored["provider_cache_hit_rate"] == 1.0
    assert restored["cached_token_rate"] == 0.5


def test_gpt_reasoning_effort_is_forwarded_and_audited(monkeypatch, tmp_path) -> None:
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))],
                usage=SimpleNamespace(
                    prompt_tokens=10,
                    completion_tokens=1,
                    total_tokens=11,
                    prompt_tokens_details=None,
                ),
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)
    tracker = APICacheTracker(
        ledger_path=tmp_path / "api_calls.jsonl",
        summary_path=tmp_path / "api_cache_summary.json",
    )
    call = make_tracked_llm_call({
        "api_key": "test",
        "base_url": "https://example.test/v1",
        "model": "gpt-5.6-luna",
        "reasoning_effort": "none",
    }, tracker=tracker)

    assert call([{"role": "user", "content": "test"}], max_tokens=16) == "OK"
    assert captured["reasoning_effort"] == "none"
    row = json.loads((tmp_path / "api_calls.jsonl").read_text())
    assert row["reasoning_effort"] == "none"
