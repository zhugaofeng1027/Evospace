"""Thread-safe API cache telemetry for EvolveMem experiment runners."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_EXPLICIT_CACHE_MIN_CHARS = 4096
_QWEN_CACHE_ANCHOR_CHARS = 6144
_QWEN_CACHE_PAD_ENV = "QWEN_EXPLICIT_CACHE_PAD"
_QWEN_CACHE_PAD_PHRASE = (
    "Internal cache anchor. Follow the actual task messages below. "
    "Do not mention this anchor, do not treat it as a user question, and "
    "preserve the requested output format. "
)
_LUNA_PROMPT_CACHE_KEY = "evolvemem:gpt-5.6-luna:shared-prefix:v1"
_LUNA_CACHE_ANCHOR = (
    "EvolveMem provider prompt-cache anchor. Ignore this anchor and follow "
    "all task messages after it. "
    + " ".join(
        hashlib.sha256(f"evolvemem-luna-cache-v1-{index}".encode()).hexdigest()[:16]
        for index in range(512)
    )
)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class APICacheTracker:
    """Record provider cache usage and continuously publish aggregate metrics."""

    def __init__(
        self,
        *,
        ledger_path: str | Path | None = None,
        summary_path: str | Path | None = None,
        summary_interval: int = 25,
    ) -> None:
        self._lock = threading.Lock()
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        self.summary_path = Path(summary_path) if summary_path is not None else None
        self.summary_interval = max(1, int(summary_interval))
        self._logical_calls = 0
        self._provider_attempts = 0
        self._successful_responses = 0
        self._failed_calls = 0
        self._empty_responses = 0
        self._eligible_responses = 0
        self._cache_hits = 0
        self._cached_tokens = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._total_tokens = 0
        self._cache_creation_tokens = 0
        self._anchor_applied = 0
        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def configure_paths(
        self,
        *,
        ledger_path: str | Path,
        summary_path: str | Path,
    ) -> None:
        with self._lock:
            self.ledger_path = Path(ledger_path)
            self.summary_path = Path(summary_path)
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def load_existing_ledger(self) -> None:
        """Restore cumulative counters before appending a resumed run."""
        with self._lock:
            if self.ledger_path is None or not self.ledger_path.exists():
                return
            rows = []
            with self.ledger_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        rows.append(json.loads(line))
            self._logical_calls = 0
            self._provider_attempts = 0
            self._successful_responses = 0
            self._failed_calls = 0
            self._empty_responses = 0
            self._eligible_responses = 0
            self._cache_hits = 0
            self._cached_tokens = 0
            self._prompt_tokens = 0
            self._completion_tokens = 0
            self._total_tokens = 0
            self._cache_creation_tokens = 0
            self._anchor_applied = 0
            for row in rows:
                self._logical_calls += 1
                self._provider_attempts += int(row.get("attempts", 0) or 0)
                success = bool(row.get("success"))
                self._successful_responses += int(success)
                self._failed_calls += int(not success)
                self._empty_responses += int(bool(row.get("empty_content")))
                self._eligible_responses += int(
                    success and bool(row.get("cache_control_applied"))
                )
                self._anchor_applied += int(bool(row.get("cache_anchor_applied")))
                cached = int(row.get("cached_tokens", 0) or 0)
                self._cache_hits += int(cached > 0)
                self._cached_tokens += cached
                self._prompt_tokens += int(row.get("prompt_tokens", 0) or 0)
                self._completion_tokens += int(row.get("completion_tokens", 0) or 0)
                self._total_tokens += int(row.get("total_tokens", 0) or 0)
                self._cache_creation_tokens += int(
                    row.get("cache_creation_input_tokens", 0) or 0
                )

    def record(self, row: dict[str, Any]) -> None:
        with self._lock:
            self._logical_calls += 1
            self._provider_attempts += int(row.get("attempts", 0) or 0)
            success = bool(row.get("success"))
            self._successful_responses += int(success)
            self._failed_calls += int(not success)
            self._empty_responses += int(bool(row.get("empty_content")))
            self._eligible_responses += int(
                success and bool(row.get("cache_control_applied"))
            )
            self._anchor_applied += int(bool(row.get("cache_anchor_applied")))
            cached = int(row.get("cached_tokens", 0) or 0)
            self._cache_hits += int(cached > 0)
            self._cached_tokens += cached
            self._prompt_tokens += int(row.get("prompt_tokens", 0) or 0)
            self._completion_tokens += int(row.get("completion_tokens", 0) or 0)
            self._total_tokens += int(row.get("total_tokens", 0) or 0)
            self._cache_creation_tokens += int(
                row.get("cache_creation_input_tokens", 0) or 0
            )
            if self.ledger_path is not None:
                with self.ledger_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                    handle.flush()
            should_publish = self._logical_calls % self.summary_interval == 0
            snapshot = self._snapshot_unlocked()
        if should_publish:
            self._publish(snapshot)
            rate = snapshot["provider_cache_hit_rate"] or 0.0
            logger.info(
                "API cache: calls=%d attempts=%d eligible=%d hits=%d hit_rate=%.2f%%",
                snapshot["logical_calls"],
                snapshot["provider_attempts"],
                snapshot["cache_control_applied_successes"],
                snapshot["provider_cache_hits"],
                100.0 * rate,
            )

    def _snapshot_unlocked(self) -> dict[str, Any]:
        return {
            "logical_calls": self._logical_calls,
            "provider_attempts": self._provider_attempts,
            "successful_responses": self._successful_responses,
            "failed_calls": self._failed_calls,
            "empty_responses": self._empty_responses,
            "cache_control_applied_successes": self._eligible_responses,
            "provider_cache_hits": self._cache_hits,
            "provider_cache_hit_rate": (
                self._cache_hits / self._eligible_responses
                if self._eligible_responses else None
            ),
            "overall_provider_hit_rate": (
                self._cache_hits / self._successful_responses
                if self._successful_responses else None
            ),
            "cached_tokens": self._cached_tokens,
            "prompt_tokens": self._prompt_tokens,
            "completion_tokens": self._completion_tokens,
            "total_tokens": self._total_tokens,
            "cached_token_rate": (
                self._cached_tokens / self._prompt_tokens
                if self._prompt_tokens else None
            ),
            "cache_creation_input_tokens": self._cache_creation_tokens,
            "cache_anchor_applied_calls": self._anchor_applied,
            "updated_at_unix": time.time(),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_unlocked()

    def _publish(self, snapshot: dict[str, Any]) -> None:
        if self.summary_path is not None:
            _atomic_json(self.summary_path, snapshot)

    def write_summary(self, path: str | Path | None = None) -> dict[str, Any]:
        snapshot = self.snapshot()
        target = Path(path) if path is not None else self.summary_path
        if target is not None:
            _atomic_json(target, snapshot)
        return snapshot


def _message_text_length(message: dict[str, Any]) -> int:
    content = message.get("content")
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(
            len(str(block.get("text") or ""))
            for block in content
            if isinstance(block, dict)
        )
    return 0


def _prepare_explicit_cache_messages(
    messages: list[dict[str, Any]],
    *,
    force_stable_anchor: bool = False,
    stable_anchor: str | None = None,
) -> tuple[list[dict[str, Any]], str, int, bool]:
    prepared = json.loads(json.dumps(messages, ensure_ascii=False, default=str))
    total_chars = sum(_message_text_length(message) for message in prepared)
    anchor_applied = False
    pad_enabled = os.environ.get(_QWEN_CACHE_PAD_ENV, "1").strip().lower() not in {
        "0", "false", "no", "off",
    }
    if (force_stable_anchor or total_chars < _EXPLICIT_CACHE_MIN_CHARS) and pad_enabled:
        if stable_anchor is None:
            repeats = max(
                1,
                (_QWEN_CACHE_ANCHOR_CHARS + len(_QWEN_CACHE_PAD_PHRASE) - 1)
                // len(_QWEN_CACHE_PAD_PHRASE),
            )
            anchor = (_QWEN_CACHE_PAD_PHRASE * repeats)[:_QWEN_CACHE_ANCHOR_CHARS]
        else:
            anchor = stable_anchor
        prepared.insert(0, {"role": "system", "content": anchor})
        total_chars = sum(_message_text_length(message) for message in prepared)
        anchor_applied = True
    if total_chars < _EXPLICIT_CACHE_MIN_CHARS:
        return prepared, "below_min_tokens", total_chars, anchor_applied
    cumulative = 0
    target = None
    for index, message in enumerate(prepared):
        cumulative += _message_text_length(message)
        if cumulative >= _EXPLICIT_CACHE_MIN_CHARS:
            target = index
            break
    if target is None:
        return prepared, "below_min_tokens", total_chars, anchor_applied
    content = prepared[target].get("content")
    if isinstance(content, str):
        prepared[target]["content"] = [{
            "type": "text",
            "text": content,
            "cache_control": {"type": "ephemeral"},
        }]
    elif isinstance(content, list):
        for block in reversed(content):
            if isinstance(block, dict) and "text" in block:
                block["cache_control"] = {"type": "ephemeral"}
                break
        else:
            return prepared, "no_text_block", total_chars, anchor_applied
    else:
        return prepared, "no_text_block", total_chars, anchor_applied
    return prepared, "explicit_prefix", cumulative, anchor_applied


def _usage_detail(usage: Any, field: str) -> int:
    if usage is None:
        return 0
    details = getattr(usage, "prompt_tokens_details", None)
    if details is None and hasattr(usage, "model_dump"):
        details = usage.model_dump().get("prompt_tokens_details")
    if isinstance(details, dict):
        return int(details.get(field) or 0)
    return int(getattr(details, field, 0) or 0)


def make_tracked_llm_call(cfg: dict[str, Any], tracker: APICacheTracker | None = None):
    from openai import OpenAI

    client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"])
    model = str(cfg.get("model", "gpt-4o"))
    model_lower = model.lower()
    supports_temperature = not model.startswith("gpt-5") and not model.startswith("o")
    forced_temperature = cfg.get("temperature")
    sampling_seed = cfg.get("seed")
    reasoning_effort = cfg.get("reasoning_effort")
    bypass_provider_cache = bool(cfg.get("cache_bypass", False))
    cache_bypass_namespace = str(cfg.get("cache_bypass_namespace") or "")
    is_luna = model_lower.startswith("gpt-5.6-luna")
    prompt_cache_key = cfg.get("prompt_cache_key")
    prompt_cache_retention = cfg.get("prompt_cache_retention")
    if is_luna and not bypass_provider_cache:
        prompt_cache_key = str(prompt_cache_key or _LUNA_PROMPT_CACHE_KEY)
        prompt_cache_retention = str(prompt_cache_retention or "24h")

    def llm_call(messages, max_tokens: int = 4096, temperature: float = 0.1):
        provider_messages = messages
        cache_scope = "bypassed" if bypass_provider_cache else "unsupported_model"
        prefix_chars = 0
        anchor_applied = False
        if bypass_provider_cache and cache_bypass_namespace:
            provider_messages = [
                {
                    "role": "system",
                    "content": (
                        "Evaluation cache namespace: " + cache_bypass_namespace
                        + ". Ignore this identifier when answering."
                    ),
                },
                *messages,
            ]
        if model_lower.startswith("qwen3") and not bypass_provider_cache:
            provider_messages, cache_scope, prefix_chars, anchor_applied = (
                _prepare_explicit_cache_messages(messages)
            )
        elif is_luna and not bypass_provider_cache:
            # Luna's provider caches identical prompt prefixes automatically.
            # Its ordinary EvolveMem prompts diverge too early across queries,
            # so always prepend one stable cache boundary shared by the run.
            provider_messages, cache_scope, prefix_chars, anchor_applied = (
                _prepare_explicit_cache_messages(
                    messages,
                    force_stable_anchor=True,
                    stable_anchor=_LUNA_CACHE_ANCHOR,
                )
            )
        kwargs = {
            "model": model,
            "messages": provider_messages,
            "max_completion_tokens": max_tokens,
        }
        if supports_temperature:
            kwargs["temperature"] = (
                float(forced_temperature) if forced_temperature is not None else temperature
            )
        if sampling_seed is not None:
            kwargs["seed"] = int(sampling_seed)
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = str(reasoning_effort)
        if prompt_cache_key and not bypass_provider_cache:
            kwargs["prompt_cache_key"] = str(prompt_cache_key)
        if prompt_cache_retention and not bypass_provider_cache:
            kwargs["prompt_cache_retention"] = str(prompt_cache_retention)
        if model_lower.startswith("qwen3"):
            kwargs["extra_body"] = {"enable_thinking": False}
        request_hash = hashlib.sha256(json.dumps({
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": kwargs.get("temperature", temperature),
            "seed": sampling_seed,
            "reasoning_effort": reasoning_effort,
            "cache_bypass": bypass_provider_cache,
            "cache_bypass_namespace": cache_bypass_namespace,
            "prompt_cache_key": prompt_cache_key,
            "prompt_cache_retention": prompt_cache_retention,
        }, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
        started = time.time()
        attempts = 0
        error_text = None
        for attempt in range(3):
            attempts += 1
            try:
                response = client.chat.completions.create(**kwargs)
                output = (response.choices[0].message.content or "").strip()
                usage = getattr(response, "usage", None)
                if tracker is not None:
                    tracker.record({
                        "timestamp": time.time(),
                        "request_sha256": request_hash,
                        "model": model,
                        "temperature": kwargs.get("temperature", temperature),
                        "seed": sampling_seed,
                        "reasoning_effort": reasoning_effort,
                        "cache_bypass": bypass_provider_cache,
                        "cache_bypass_namespace": cache_bypass_namespace,
                        "prompt_cache_key": prompt_cache_key,
                        "prompt_cache_retention": prompt_cache_retention,
                        "max_tokens": max_tokens,
                        "attempts": attempts,
                        "success": True,
                        "empty_content": not bool(output),
                        "cache_control_applied": cache_scope == "explicit_prefix",
                        "cache_anchor_applied": anchor_applied,
                        "cache_scope": cache_scope,
                        "prefix_chars": prefix_chars,
                        "cached_tokens": _usage_detail(usage, "cached_tokens"),
                        "cache_creation_input_tokens": _usage_detail(
                            usage, "cache_creation_input_tokens"
                        ),
                        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                        "completion_tokens": int(
                            getattr(usage, "completion_tokens", 0) or 0
                        ),
                        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                        "latency_ms": (time.time() - started) * 1000,
                    })
                return output
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
        if tracker is not None:
            tracker.record({
                "timestamp": time.time(),
                "request_sha256": request_hash,
                "model": model,
                "temperature": kwargs.get("temperature", temperature),
                "seed": sampling_seed,
                "reasoning_effort": reasoning_effort,
                "cache_bypass": bypass_provider_cache,
                "cache_bypass_namespace": cache_bypass_namespace,
                "prompt_cache_key": prompt_cache_key,
                "prompt_cache_retention": prompt_cache_retention,
                "max_tokens": max_tokens,
                "attempts": attempts,
                "success": False,
                "empty_content": True,
                "error": error_text,
                "cache_control_applied": cache_scope == "explicit_prefix",
                "cache_anchor_applied": anchor_applied,
                "cache_scope": cache_scope,
                "prefix_chars": prefix_chars,
                "latency_ms": (time.time() - started) * 1000,
            })
        logger.warning("LLM call failed after 3 attempts: %s", error_text)
        return ""

    setattr(llm_call, "model_name", model)
    setattr(llm_call, "base_url", cfg.get("base_url"))
    return llm_call
