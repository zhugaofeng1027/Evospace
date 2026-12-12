from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evolvemem.api_cache import APICacheTracker, make_tracked_llm_call


class LunaCacheTests(unittest.TestCase):
    @patch.dict("os.environ", {"QWEN_EXPLICIT_CACHE_PAD": "1"})
    def test_luna_requests_use_a_stable_explicit_prefix(self) -> None:
        captured: dict = {}

        class FakeCompletions:
            def create(self, **kwargs):
                captured.update(kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))],
                    usage=SimpleNamespace(
                        prompt_tokens=1200,
                        completion_tokens=1,
                        total_tokens=1201,
                        prompt_tokens_details={"cached_tokens": 1024},
                    ),
                )

        class FakeOpenAI:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=FakeCompletions())

        with tempfile.TemporaryDirectory() as tmp, patch(
            "openai.OpenAI", FakeOpenAI
        ):
            ledger = Path(tmp) / "api_calls.jsonl"
            tracker = APICacheTracker(ledger_path=ledger)
            call = make_tracked_llm_call({
                "api_key": "test",
                "base_url": "https://example.test/v1",
                "model": "gpt-5.6-luna",
                "reasoning_effort": "none",
            }, tracker=tracker)

            self.assertEqual(
                call([{"role": "user", "content": "A unique query. " * 500}], 16),
                "OK",
            )

            first_message = captured["messages"][0]
            self.assertEqual(first_message["role"], "system")
            self.assertIsInstance(first_message["content"], list)
            self.assertEqual(
                first_message["content"][0]["cache_control"],
                {"type": "ephemeral"},
            )
            self.assertEqual(
                captured["prompt_cache_key"],
                "evolvemem:gpt-5.6-luna:shared-prefix:v1",
            )
            self.assertEqual(captured["prompt_cache_retention"], "24h")
            row = json.loads(ledger.read_text())
            self.assertEqual(row["cache_scope"], "explicit_prefix")
            self.assertTrue(row["cache_anchor_applied"])
            self.assertEqual(
                row["prompt_cache_key"],
                "evolvemem:gpt-5.6-luna:shared-prefix:v1",
            )
            self.assertEqual(tracker.snapshot()["provider_cache_hit_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
