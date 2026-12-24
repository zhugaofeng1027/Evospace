"""OpenAI-compatible vLLM client with JSON mode, retries, seed, and exact token accounting.

Supports comma-separated replica base URLs for thread-safe round-robin concurrency
across multiple local GPUs serving the exact same frozen backbone.
"""

from __future__ import annotations

import itertools
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)


def parse_json_robust(raw: str) -> Any:
    """3-stage JSON parser: direct -> strip markdown fences -> outermost {...}/[...]."""
    text = str(raw or "").strip()
    if not text:
        return None

    # Stage 1: direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Stage 2: strip markdown fences
    cleaned = text
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

    # Stage 3: extract outermost JSON object or array
    obj_start = cleaned.find("{")
    arr_start = cleaned.find("[")
    candidates: list[tuple[int, str, str]] = []
    if obj_start != -1:
        candidates.append((obj_start, "{", "}"))
    if arr_start != -1:
        candidates.append((arr_start, "[", "]"))
    candidates.sort(key=lambda x: x[0])

    for start, open_ch, close_ch in candidates:
        end = cleaned.rfind(close_ch)
        if end > start:
            snippet = cleaned[start : end + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                # Truncated array repair
                if open_ch == "[":
                    last_brace = snippet.rfind("}")
                    if last_brace > 0:
                        repaired = snippet[: last_brace + 1].rstrip().rstrip(",") + "\n]"
                        try:
                            return json.loads(repaired)
                        except json.JSONDecodeError:
                            pass
                # Balanced brace scan for object
                if open_ch == "{":
                    depth = 0
                    in_str = False
                    esc = False
                    for idx in range(start, len(cleaned)):
                        ch = cleaned[idx]
                        if esc:
                            esc = False
                            continue
                        if ch == "\\" and in_str:
                            esc = True
                            continue
                        if ch == '"':
                            in_str = not in_str
                            continue
                        if not in_str:
                            if ch == "{":
                                depth += 1
                            elif ch == "}":
                                depth -= 1
                                if depth == 0:
                                    try:
                                        return json.loads(cleaned[start : idx + 1])
                                    except json.JSONDecodeError:
                                        break
    return None


@dataclass
class PhaseUsage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    json_calls: int = 0
    json_valid: int = 0
    retries: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_s": round(self.latency_s, 3),
            "json_calls": self.json_calls,
            "json_valid": self.json_valid,
            "json_valid_rate": (
                round(self.json_valid / self.json_calls, 4) if self.json_calls else 1.0
            ),
            "retries": self.retries,
        }


class UsageLedger:
    """Thread-safe exact accounting of tokens, calls, JSON validity, and model provenance."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._phases: dict[str, PhaseUsage] = {}
        self._models_by_phase: dict[str, set[str]] = {}

    def record(
        self,
        *,
        phase: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_s: float,
        is_json: bool = False,
        json_ok: bool = True,
        retry_increment: int = 0,
    ) -> None:
        with self._lock:
            pu = self._phases.setdefault(phase, PhaseUsage())
            pu.calls += 1
            pu.prompt_tokens += int(prompt_tokens)
            pu.completion_tokens += int(completion_tokens)
            pu.latency_s += float(latency_s)
            if is_json:
                pu.json_calls += 1
                if json_ok:
                    pu.json_valid += 1
            pu.retries += int(retry_increment)
            self._models_by_phase.setdefault(phase, set()).add(str(model))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            phases = {k: v.to_dict() for k, v in sorted(self._phases.items())}
            models = {k: sorted(v) for k, v in sorted(self._models_by_phase.items())}
            tot_prompt = sum(v.prompt_tokens for v in self._phases.values())
            tot_comp = sum(v.completion_tokens for v in self._phases.values())
            tot_calls = sum(v.calls for v in self._phases.values())
            tot_lat = sum(v.latency_s for v in self._phases.values())
            meta_calls = sum(
                v.json_calls for k, v in self._phases.items() if k.startswith("evolution_meta")
            )
            meta_valid = sum(
                v.json_valid for k, v in self._phases.items() if k.startswith("evolution_meta")
            )
            return {
                "totals": {
                    "calls": tot_calls,
                    "prompt_tokens": tot_prompt,
                    "completion_tokens": tot_comp,
                    "total_tokens": tot_prompt + tot_comp,
                    "latency_s": round(tot_lat, 3),
                    "meta_json_calls": meta_calls,
                    "meta_json_valid": meta_valid,
                    "meta_json_valid_rate": (
                        round(meta_valid / meta_calls, 4) if meta_calls else 1.0
                    ),
                },
                "by_phase": phases,
                "models_by_phase": models,
            }

    def phase_delta(self, before: dict[str, Any], phase_prefix: str = "") -> dict[str, int]:
        after = self.snapshot()
        p_after = after["by_phase"]
        p_before = before.get("by_phase", {})
        prompt_t = 0
        comp_t = 0
        calls = 0
        for k, v in p_after.items():
            if phase_prefix and not k.startswith(phase_prefix):
                continue
            prev = p_before.get(k, {})
            prompt_t += v["prompt_tokens"] - prev.get("prompt_tokens", 0)
            comp_t += v["completion_tokens"] - prev.get("completion_tokens", 0)
            calls += v["calls"] - prev.get("calls", 0)
        return {
            "calls": calls,
            "prompt_tokens": prompt_t,
            "completion_tokens": comp_t,
            "total_tokens": prompt_t + comp_t,
        }


@dataclass
class ChatResult:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    parsed: Any = None
    json_valid: bool = True
    retries_used: int = 0


class LLMClient:
    """Thread-safe OpenAI-compatible client with JSON-mode + validation retries."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        timeout_s: float = 180.0,
        seed: int | None = 42,
        ledger: UsageLedger | None = None,
        transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        urls = [u.strip().rstrip("/") for u in str(base_url).split(",") if u.strip()]
        if not urls and transport is None:
            raise ValueError("base_url must be non-empty when transport is not provided")
        self.base_urls = urls or ["http://mock.local/v1"]
        self._url_cycle = itertools.cycle(self.base_urls)
        self._cycle_lock = threading.Lock()
        self.model = str(model)
        self.api_key = str(api_key or "EMPTY")
        self.timeout_s = float(timeout_s)
        self.seed = seed
        self.ledger = ledger if ledger is not None else UsageLedger()
        self._transport = transport

    def _next_url(self) -> str:
        with self._cycle_lock:
            return next(self._url_cycle)

    def _http_post(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._transport is not None:
            return self._transport(payload)
        url = f"{self._next_url()}/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                # Retry on transient connection/5xx errors; if response_format unsupported on 400, surface quickly
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 400:
                    err_body = ""
                    try:
                        err_body = exc.read().decode("utf-8", errors="ignore")
                    except Exception:
                        pass
                    if "response_format" in err_body and "response_format" in payload:
                        payload = dict(payload)
                        payload.pop("response_format", None)
                        body = json.dumps(payload).encode("utf-8")
                        req = urllib.request.Request(
                            url,
                            data=body,
                            headers={
                                "Content-Type": "application/json",
                                "Authorization": f"Bearer {self.api_key}",
                            },
                            method="POST",
                        )
                        continue
                    raise RuntimeError(f"HTTP 400 from {url}: {err_body[:400]}") from exc
                time.sleep(min(2.0 * (attempt + 1), 8.0))
        raise RuntimeError(f"LLM request failed after retries ({url}): {last_err}")

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        json_mode: bool = False,
        phase: str = "general",
        seed: int | None = None,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        use_seed = self.seed if seed is None else seed
        if use_seed is not None:
            payload["seed"] = int(use_seed)
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        resp = self._http_post(payload)
        dt = time.perf_counter() - t0

        choices = resp.get("choices") or []
        content = ""
        if choices:
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "")
        usage = resp.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        if pt == 0:
            # Estimate only when mock/server omits usage
            pt = max(1, sum(len(str(m.get("content", "")).split()) for m in messages))
        if ct == 0 and content:
            ct = max(1, len(content.split()))

        parsed = parse_json_robust(content) if json_mode else None
        json_ok = (parsed is not None) if json_mode else True
        self.ledger.record(
            phase=phase,
            model=self.model,
            prompt_tokens=pt,
            completion_tokens=ct,
            latency_s=dt,
            is_json=json_mode,
            json_ok=json_ok,
        )
        return ChatResult(
            content=content,
            prompt_tokens=pt,
            completion_tokens=ct,
            latency_s=dt,
            parsed=parsed,
            json_valid=json_ok,
        )

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        validator: Callable[[Any], tuple[bool, str]] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        phase: str = "evolution_meta",
        max_retries: int = 2,
        seed: int | None = None,
    ) -> ChatResult:
        """Structured JSON call with automatic schema/domain repair retries."""
        convo = list(messages)
        total_pt = 0
        total_ct = 0
        total_dt = 0.0
        last_res = ChatResult(content="", json_valid=False)
        for attempt in range(max_retries + 1):
            cur_seed = None if seed is None else int(seed) + attempt
            res = self.chat(
                convo,
                max_tokens=max_tokens,
                temperature=temperature,
                json_mode=True,
                phase=phase,
                seed=cur_seed,
            )
            total_pt += res.prompt_tokens
            total_ct += res.completion_tokens
            total_dt += res.latency_s
            last_res = res

            if res.parsed is None:
                err_msg = "Output was not valid JSON. Return ONLY a valid JSON object matching the schema."
            elif validator is not None:
                ok, err_msg = validator(res.parsed)
                if ok:
                    return ChatResult(
                        content=res.content,
                        prompt_tokens=total_pt,
                        completion_tokens=total_ct,
                        latency_s=total_dt,
                        parsed=res.parsed,
                        json_valid=True,
                        retries_used=attempt,
                    )
            else:
                return ChatResult(
                    content=res.content,
                    prompt_tokens=total_pt,
                    completion_tokens=total_ct,
                    latency_s=total_dt,
                    parsed=res.parsed,
                    json_valid=True,
                    retries_used=attempt,
                )

            if attempt < max_retries:
                self.ledger.record(
                    phase=phase,
                    model=self.model,
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_s=0.0,
                    is_json=False,
                    retry_increment=1,
                )
                convo = list(messages) + [
                    {"role": "assistant", "content": res.content[:1500]},
                    {
                        "role": "user",
                        "content": (
                            f"Your previous JSON failed validation: {err_msg}\n"
                            "Fix ONLY the invalid fields and return a single valid JSON object."
                        ),
                    },
                ]

        return ChatResult(
            content=last_res.content,
            prompt_tokens=total_pt,
            completion_tokens=total_ct,
            latency_s=total_dt,
            parsed=last_res.parsed,
            json_valid=False,
            retries_used=max_retries,
        )

    def as_callable(self, *, phase: str, json_mode: bool = False) -> Callable[[list[dict], int, float], str]:
        """Adapter matching legacy evospace callable signature (messages, max_tokens, temperature) -> str."""
        def _call(messages: list[dict], max_tokens: int, temperature: float) -> str:
            res = self.chat(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                json_mode=json_mode,
                phase=phase,
            )
            return res.content
        return _call
