"""Gold-free session localization for failure-driven memory repair."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Callable


LOCATION_PROMPT = """Select the sessions most likely to contain evidence for the question.
Use only the supplied question and session catalog. Return a JSON array ordered from
most to least likely. Each item must contain session_id, confidence, and rationale.
Return at most {top_k} items and no prose outside JSON.

{payload_json}"""

_STOPWORDS = {
    "a", "an", "and", "are", "did", "do", "does", "for", "from", "how",
    "in", "is", "it", "of", "on", "the", "to", "was", "were", "what",
    "when", "where", "which", "who", "why", "with",
}


def _tokens(value: Any) -> set[str]:
    return {
        token for token in re.findall(r"[a-z0-9]+", str(value or "").lower())
        if token not in _STOPWORDS
    }


def build_session_catalog(
    memories: list[dict],
    sample_id: str,
    *,
    max_chars_per_session: int = 900,
) -> list[dict]:
    """Build deterministic memory summaries for one conversation only."""
    prefix = f"{sample_id}::"
    grouped: dict[str, list[dict]] = defaultdict(list)
    for memory in memories:
        session_id = str(memory.get("session_id") or "")
        if session_id.startswith(prefix):
            grouped[session_id].append(memory)
    catalog = []
    for session_id, rows in sorted(grouped.items()):
        contents = []
        seen = set()
        for row in rows:
            content = " ".join(str(row.get("content") or "").split())
            if content and content not in seen:
                seen.add(content)
                contents.append(content)
        summary = " ".join(contents)[:max_chars_per_session]
        dates = [
            str(row.get("source_date") or row.get("timestamp") or "")
            for row in rows
            if row.get("source_date") or row.get("timestamp")
        ]
        persons = sorted({
            str(person)
            for row in rows
            for person in row.get("persons") or []
            if person
        })
        topics = sorted({
            str(row.get("topic")) for row in rows if row.get("topic")
        })
        catalog.append({
            "session_id": session_id,
            "date": dates[0] if dates else "",
            "persons": persons,
            "topics": topics,
            "summary": summary,
        })
    return catalog


def build_location_payload(
    *,
    qid: str,
    question: str,
    session_catalog: list[dict],
    top_k: int = 2,
) -> dict:
    """Return the complete and deliberately gold-free locator input."""
    return {
        "qid": str(qid),
        "question": str(question),
        "top_k": max(1, int(top_k)),
        "session_catalog": session_catalog,
    }


def _parse_json(raw: str) -> Any:
    text = str(raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines.pop()
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                return None
    return None


def rank_sessions_by_overlap(
    question: str,
    session_catalog: list[dict],
) -> list[str]:
    """Deterministic no-gold fallback based on question/catalog overlap."""
    question_tokens = _tokens(question)
    scored = []
    for row in session_catalog:
        searchable = " ".join([
            str(row.get("summary") or ""),
            " ".join(row.get("persons") or []),
            " ".join(row.get("topics") or []),
        ])
        overlap = question_tokens & _tokens(searchable)
        scored.append((len(overlap), str(row["session_id"])))
    return [session_id for _, session_id in sorted(
        scored, key=lambda item: (-item[0], item[1])
    )]


def locate_sessions(
    *,
    llm_call: Callable[[list[dict], int, float], str],
    qid: str,
    question: str,
    session_catalog: list[dict],
    top_k: int = 2,
) -> dict:
    """Locate top sessions with an LLM and validated no-gold fallback."""
    payload = build_location_payload(
        qid=qid,
        question=question,
        session_catalog=session_catalog,
        top_k=top_k,
    )
    messages = [
        {
            "role": "system",
            "content": "You route questions to conversation sessions. Output JSON only.",
        },
        {
            "role": "user",
            "content": LOCATION_PROMPT.format(
                top_k=payload["top_k"],
                payload_json=json.dumps(payload, ensure_ascii=False),
            ),
        },
    ]
    raw = llm_call(messages, 512, 0.0)
    parsed = _parse_json(raw)
    if isinstance(parsed, dict):
        parsed = (
            parsed.get("sessions")
            or parsed.get("selected_sessions")
            or parsed.get("result")
            or []
        )
    allowed = {str(row["session_id"]) for row in session_catalog}
    selected = []
    decisions = []
    if isinstance(parsed, list):
        for item in parsed:
            if not isinstance(item, dict):
                continue
            session_id = str(item.get("session_id") or "")
            if session_id not in allowed or session_id in selected:
                continue
            selected.append(session_id)
            decisions.append({
                "session_id": session_id,
                "confidence": float(item.get("confidence") or 0.0),
                "rationale": str(item.get("rationale") or ""),
            })
            if len(selected) >= payload["top_k"]:
                break
    fallback = rank_sessions_by_overlap(question, session_catalog)
    assignment_type = "llm"
    if not selected:
        assignment_type = "lexical_fallback"
    elif len(selected) < payload["top_k"]:
        assignment_type = "llm_plus_lexical"
    for session_id in fallback:
        if len(selected) >= payload["top_k"]:
            break
        if session_id not in selected:
            selected.append(session_id)
            decisions.append({
                "session_id": session_id,
                "confidence": 0.0,
                "rationale": "lexical fallback",
            })
    return {
        "qid": str(qid),
        "question": str(question),
        "assignment_type": assignment_type,
        "selected_session_ids": selected,
        "decisions": decisions,
        "request_fields": sorted(payload),
        "request_payload": payload,
        "raw_response": str(raw or ""),
    }
