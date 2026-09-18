"""Query-level extraction, retrieval, and answer-layer measurements."""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable


DEFAULT_ANSWER_COVERAGE_THRESHOLD = 0.75


def normalized_tokens(value: Any) -> list[str]:
    text = unicodedata.normalize("NFKC", str(value or "")).lower()
    return re.findall(r"[a-z0-9]+", text)


def answer_token_coverage(reference: Any, text: Any) -> float:
    """Fraction of reference tokens present in one candidate text."""
    reference_tokens = normalized_tokens(reference)
    if not reference_tokens:
        return 0.0
    candidate_tokens = set(normalized_tokens(text))
    return sum(token in candidate_tokens for token in reference_tokens) / len(
        reference_tokens
    )


def evidence_session_ids(evidence: Iterable[Any], sample_id: str) -> set[str]:
    """Map LoCoMo evidence ids such as D8:6; D9:17 to memory session ids."""
    result: set[str] = set()
    for raw in evidence or []:
        for match in re.finditer(r"\bD(\d+)\s*:\s*\d+\b", str(raw), re.I):
            result.add(f"{sample_id}::session_{int(match.group(1))}")
    return result


def _content(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("content") or "")
    return str(getattr(item, "content", "") or "")


def _session_id(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("session_id") or item.get("source_session_id") or "")
    return str(
        getattr(item, "session_id", None)
        or getattr(item, "source_session_id", None)
        or ""
    )


def _max_coverage(reference: Any, items: Iterable[Any]) -> float:
    return max(
        (answer_token_coverage(reference, _content(item)) for item in items),
        default=0.0,
    )


def compute_layer_metrics(
    *,
    reference: Any,
    memories: list[Any],
    retrieved: list[Any],
    evidence: Iterable[Any],
    sample_id: str,
    score: float,
    answer_coverage_threshold: float = DEFAULT_ANSWER_COVERAGE_THRESHOLD,
) -> dict[str, Any]:
    """Measure where a query currently fails in the memory pipeline."""
    evidence_sessions = evidence_session_ids(evidence, sample_id)
    evidence_memories = [
        item for item in memories if _session_id(item) in evidence_sessions
    ]
    evidence_retrieved = [
        item for item in retrieved if _session_id(item) in evidence_sessions
    ]
    memory_coverage = _max_coverage(reference, memories)
    evidence_memory_coverage = _max_coverage(reference, evidence_memories)
    context_coverage = _max_coverage(reference, retrieved)
    answer_in_memory = memory_coverage >= answer_coverage_threshold
    answer_in_context = context_coverage >= answer_coverage_threshold
    if float(score) >= 1.0:
        failure_layer = "correct"
    elif not answer_in_memory:
        failure_layer = "extraction_gap"
    elif not answer_in_context:
        failure_layer = "retrieval_gap"
    else:
        failure_layer = "answer_gap"
    return {
        "answer_coverage_threshold": answer_coverage_threshold,
        "answer_memory_coverage": memory_coverage,
        "answer_evidence_memory_coverage": evidence_memory_coverage,
        "answer_context_coverage": context_coverage,
        "answer_in_memory": answer_in_memory,
        "answer_in_evidence_memory": (
            evidence_memory_coverage >= answer_coverage_threshold
        ),
        "answer_in_context": answer_in_context,
        "evidence_session_ids": sorted(evidence_sessions),
        "evidence_session_memory_exists": bool(evidence_memories),
        "evidence_session_retrieved": bool(evidence_retrieved),
        "failure_layer": failure_layer,
        "targeted_reextraction_eligible": bool(
            float(score) < 1.0
            and evidence_sessions
            and evidence_memories
            and evidence_memory_coverage < answer_coverage_threshold
        ),
    }
