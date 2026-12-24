"""Conversation-isolated runtime harness execution for EvoSpace v2.

Enforces:
- Strict per-conversation MultiViewIndex isolation (zero cross-conversation retrieval).
- Unified BAAI/bge-base-en-v1.5 embeddings (768-dim, L2-normalized, thread-safe lock).
- Fine-grained atomic M0 extraction (window=20, overlap=2) + M1 policy-guided extraction.
- R0..R2 retrieval (dense budget, hybrid multi-view RRF/weighted/MMR, query planning).
- Hybrid Gold-Free M2 evidence-gated source look-up accepting ONLY InferenceQuery.
- Dataset-agnostic P0..P2 answering emphasizing concise yet semantically complete outputs.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import re
import threading
from collections import Counter
import copy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from evospace.multi_retriever import (
    MultiViewIndex,
    RetrievalConfig,
    RetrievedMemory,
    format_context,
    retrieve_multiview,
)
from evospace.self_guided_targeting import build_session_catalog, locate_sessions

from .capabilities import EXTRACTION_PROMPT_VERSION, HarnessState
from .data_splits import ConversationRecord, InferenceQuery, QAItem, SessionRecord, SplitBundle
from .llm_client import LLMClient, parse_json_robust
from .scoring import mr1_metrics

logger = logging.getLogger(__name__)


GENERIC_EXTRACTION_SYSTEM = (
    "You are an exhaustive, high-precision atomic memory extractor. Extract EVERY distinct fact "
    "from conversation transcripts into fine-grained, self-contained JSON memory entries. "
    "Never collapse multiple distinct facts into a vague summary. Return ONLY valid JSON."
)

GENERIC_EXTRACTION_PROMPT = """Extract atomic, fine-grained, self-contained memory entries from the dialogue window below.

[Previous Context Summary (for entity disambiguation only)]
{prev_context}

[Session Date: {date_str}]
{dialogue_text}

[Atomic Extraction Requirements]
1. Exhaustive Atomic Coverage: Create a SEPARATE entry for EVERY distinct fact, event, preference, opinion, plan, feeling, relationship, possession, activity, work/study detail, travel, health, or background fact mentioned by either speaker. Do NOT merge multiple unrelated events into one vague summary sentence.
2. Exact Details & Entities: Preserve exact proper nouns, book/movie/song/show/brand/organization/pet/place names, exact numbers, counts, frequencies, and durations verbatim.
3. Complete Lists: Whenever a speaker mentions multiple items in a category (e.g., multiple hobbies, activities, places, works, possessions, or recommendations), include EVERY single item explicitly (do not drop items or summarize as "several things").
4. Explicit Attribution & Natural Dates: Replace all pronouns (he/she/they/it/we) with actual speaker/entity names. Anchor every relative time reference ("yesterday", "last week", "two years ago", "next Friday") to concrete natural English dates matching the session date style (e.g., "21 December 2022", "May 2023", "2022") using the Session Date ({date_str}). NEVER output hyphenated ISO dates (like 2022-12-21).
5. Completeness Over Brevity: Aim to extract 12 to 25 atomic entries for a rich 20-turn window (fewer only if the window genuinely has very few facts). Every entry must stand alone clearly.

[Output JSON Format]
Return ONLY a JSON object:
{{
  "memories": [
    {{
      "content": "One complete, atomic, self-contained factual sentence with exact names, entities, and natural dates (e.g. '21 December 2022')",
      "keywords": ["kw1", "kw2", "kw3"],
      "timestamp": "natural readable date such as '21 December 2022', 'May 2023', '2022', or null (NEVER hyphenated ISO)",
      "location": "place or null",
      "persons": ["Name1"],
      "entities": ["Entity1"],
      "topic": "short specific topic phrase"
    }}
  ]
}}"""


ABSTENTION_MARKERS = (
    "not mentioned",
    "unknown",
    "not specified",
    "cannot determine",
    "can't determine",
    "cannot be determined",
    "no information",
    "not provided",
    "does not mention",
    "doesn't mention",
    "insufficient information",
    "not stated",
    "unclear",
    "not clear",
    "no relevant",
    "not available",
)


def is_abstention(answer: str) -> bool:
    low = str(answer or "").strip().lower()
    if not low or low in ("none", "n/a", "null"):
        return True
    return any(m in low for m in ABSTENTION_MARKERS)


class ThreadSafeEmbedder:
    """Thread-safe wrapper around local SentenceTransformer (BAAI/bge-base-en-v1.5, 768-dim)."""

    def __init__(self, model_name_or_path: str, device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = str(model_name_or_path)
        self.device = str(device)
        self._lock = threading.Lock()
        self._model = SentenceTransformer(self.model_name, device=self.device)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(
        self,
        texts: list[str],
        *,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
        batch_size: int = 128,
    ):
        with self._lock:
            return self._model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                normalize_embeddings=normalize_embeddings,
            )


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(name)).strip("_") or "model"


def _parse_date_sort_key(ts: str | None) -> tuple[int, str]:
    if not ts:
        return (1, "")
    s = str(ts).strip().strip("'\"")
    for fmt in (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d (%a) %H:%M",
        "%d %B %Y",
        "%d %B, %Y",
        "%B %d, %Y",
        "%B %Y",
        "%Y",
    ):
        try:
            dt = datetime.strptime(s, fmt)
            return (0, dt.strftime("%Y-%m-%d"))
        except ValueError:
            continue
    m = re.search(r"\b(19|20)\d{2}\b", s)
    if m:
        return (0, f"{m.group(0)}-00-00")
    return (1, s)


def _segment_turns(
    turns: tuple[dict[str, Any], ...],
    window_size: int = 20,
    overlap: int = 2,
) -> list[list[dict[str, Any]]]:
    n = len(turns)
    if n == 0:
        return []
    if n <= window_size:
        return [list(turns)]
    step = max(1, window_size - overlap)
    windows = []
    start = 0
    while start < n:
        end = min(start + window_size, n)
        windows.append(list(turns[start:end]))
        if end >= n:
            break
        start += step
    return windows


def _ensure_str_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x or "").strip()]
    if isinstance(val, str) and val.strip():
        return [s.strip() for s in val.split(",") if s.strip()]
    return []


def _extract_session_memories(
    session: SessionRecord,
    llm: LLMClient,
    *,
    phase: str,
    window_size: int = 20,
    overlap: int = 2,
) -> list[dict[str, Any]]:
    if not session.turns:
        return []

    windows = _segment_turns(session.turns, window_size=window_size, overlap=overlap)
    out: list[dict[str, Any]] = []
    prev_summary: list[str] = []

    for win in windows:
        dia_ids = [str(t.get("dia_id") or "") for t in win if t.get("dia_id")]
        dialogue_lines = []
        for idx, t in enumerate(win):
            did = t.get("dia_id") or f"T{idx+1}"
            spk = t.get("speaker") or "Speaker"
            txt = str(t.get("text") or "").strip()
            if txt:
                dialogue_lines.append(f"[{did}] {spk}: {txt}")
        if not dialogue_lines:
            continue

        prompt = GENERIC_EXTRACTION_PROMPT.format(
            prev_context="\n".join(f"- {c}" for c in prev_summary[-4:]) if prev_summary else "(none)",
            date_str=session.date_str or "unknown",
            dialogue_text="\n".join(dialogue_lines),
        )
        messages = [
            {"role": "system", "content": GENERIC_EXTRACTION_SYSTEM},
            {"role": "user", "content": prompt},
        ]

        parsed_items: list[dict[str, Any]] = []
        for attempt in range(2):
            res = llm.chat(
                messages,
                max_tokens=3072,
                temperature=0.0 if attempt == 0 else 0.1,
                json_mode=True,
                phase=phase,
            )
            data = res.parsed if res.parsed is not None else parse_json_robust(res.content)
            if isinstance(data, dict):
                raw_list = data.get("memories") or data.get("entries") or data.get("facts") or []
            elif isinstance(data, list):
                raw_list = data
            else:
                raw_list = []
            if isinstance(raw_list, list) and raw_list:
                for item in raw_list:
                    if not isinstance(item, dict):
                        continue
                    content = str(
                        item.get("content") or item.get("lossless_restatement") or item.get("fact") or ""
                    ).strip()
                    if len(content.split()) < 3:
                        continue
                    ts = item.get("timestamp")
                    if isinstance(ts, str) and ts.strip().lower() in ("null", "none", ""):
                        ts = None
                    loc = item.get("location")
                    if isinstance(loc, str) and loc.strip().lower() in ("null", "none", ""):
                        loc = None
                    parsed_items.append(
                        {
                            "content": content,
                            "keywords": _ensure_str_list(item.get("keywords")),
                            "timestamp": ts or (session.date_str or None),
                            "location": loc,
                            "persons": _ensure_str_list(item.get("persons")),
                            "entities": _ensure_str_list(item.get("entities")),
                            "topic": str(item.get("topic") or "").strip() or None,
                            "session_id": session.session_id,
                            "source_sample_id": session.conv_id,
                            "source_date": session.date_str,
                            "dia_ids": dia_ids,
                        }
                    )
                if parsed_items:
                    break

        if not parsed_items:
            for line in dialogue_lines[:10]:
                parsed_items.append(
                    {
                        "content": line,
                        "keywords": [],
                        "timestamp": session.date_str or None,
                        "location": None,
                        "persons": [],
                        "entities": [],
                        "topic": None,
                        "session_id": session.session_id,
                        "source_sample_id": session.conv_id,
                        "source_date": session.date_str,
                        "dia_ids": dia_ids,
                    }
                )

        out.extend(parsed_items)
        prev_summary = [m["content"] for m in parsed_items[-4:]]

    return out


def _union_str_list(a: list[str] | None, b: list[str] | None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for src in (a or (), b or ()):
        for x in src:
            s = str(x or "").strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                out.append(s)
    return out


def consolidate_within_session_memories(
    mems: list[dict[str, Any]],
    embeddings: np.ndarray | None,
    *,
    dedup_sim_threshold: float,
) -> list[dict[str, Any]]:
    """Mem0-style deterministic within-session greedy cosine deduplication.

    CRITICAL INVARIANT: Only merges memories sharing the EXACT same non-empty `session_id`.
    Cross-session memories are NEVER merged even if cosine similarity == 1.0.
    """
    if not mems or embeddings is None or dedup_sim_threshold >= 1.0:
        return [copy.deepcopy(m) for m in mems]

    embs = np.asarray(embeddings, dtype=np.float32)
    if embs.ndim != 2 or embs.shape[0] != len(mems):
        return [copy.deepcopy(m) for m in mems]

    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    embs_norm = embs / norms

    consolidated: list[dict[str, Any]] = []
    # Map session_id -> list of (pos_in_consolidated, rep_orig_idx)
    kept_by_session: dict[str, list[tuple[int, int]]] = {}

    for i, raw_m in enumerate(mems):
        sid = str(raw_m.get("session_id") or "").strip()
        # Never merge memories with missing session_id across each other
        sess_key = sid if sid else f"__nosess_{i}"
        sess_reps = kept_by_session.setdefault(sess_key, [])

        best_pos = -1
        best_sim = -1.0
        if sess_reps:
            rep_indices = [orig_idx for _, orig_idx in sess_reps]
            sims = embs_norm[rep_indices] @ embs_norm[i]
            top_local = int(np.argmax(sims))
            best_sim = float(sims[top_local])
            if best_sim >= dedup_sim_threshold:
                best_pos = sess_reps[top_local][0]
                best_local = top_local

        if best_pos >= 0:
            kept = consolidated[best_pos]
            cand_content = str(raw_m.get("content") or "").strip()
            kept_content = str(kept.get("content") or "").strip()
            if len(cand_content) > len(kept_content):
                kept["content"] = cand_content
                sess_reps[best_local] = (best_pos, i)
            kept["persons"] = _union_str_list(kept.get("persons"), raw_m.get("persons"))
            kept["keywords"] = _union_str_list(kept.get("keywords"), raw_m.get("keywords"))
            kept["entities"] = _union_str_list(kept.get("entities"), raw_m.get("entities"))
            kept["dia_ids"] = _union_str_list(kept.get("dia_ids"), raw_m.get("dia_ids"))
            if not kept.get("timestamp") and raw_m.get("timestamp"):
                kept["timestamp"] = raw_m.get("timestamp")
            if not kept.get("location") and raw_m.get("location"):
                kept["location"] = raw_m.get("location")
            if not kept.get("topic") and raw_m.get("topic"):
                kept["topic"] = raw_m.get("topic")
        else:
            pos = len(consolidated)
            consolidated.append(copy.deepcopy(raw_m))
            sess_reps.append((pos, i))

    return consolidated


class ConversationMemoryStore:
    """Per-conversation isolated memory cache & MultiViewIndex builder."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        backbone_model: str,
        embedder: Any,
        llm: LLMClient,
        concurrency: int = 16,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.backbone_slug = _slugify(backbone_model)
        self.embedder = embedder
        self.llm = llm
        self.concurrency = max(1, int(concurrency))
        self._mem_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self._index_cache: dict[tuple[str, str, float], tuple[list[dict[str, Any]], MultiViewIndex]] = {}
        self._lock = threading.Lock()

    def _disk_path(self, conv_id: str, policy_hash: str) -> Path:
        return (
            self.cache_dir
            / "memories"
            / self.backbone_slug
            / f"{conv_id}_{EXTRACTION_PROMPT_VERSION}_{policy_hash[:12]}.json"
        )

    def get_memories(
        self,
        conv: ConversationRecord,
        harness: HarnessState,
        *,
        phase: str = "evolution_extract",
        llm: LLMClient | None = None,
    ) -> list[dict[str, Any]]:
        active_llm = llm if llm is not None else self.llm
        ph = harness.extraction_policy_hash()
        key = (conv.conv_id, ph)
        with self._lock:
            if key in self._mem_cache:
                return self._mem_cache[key]

        disk = self._disk_path(conv.conv_id, ph)
        if disk.exists():
            mems = json.loads(disk.read_text(encoding="utf-8"))
            self._assert_isolated(conv.conv_id, mems)
            with self._lock:
                self._mem_cache[key] = mems
            return mems

        mems: list[dict[str, Any]] = []
        if self.concurrency > 1 and len(conv.sessions) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(self.concurrency, len(conv.sessions))) as ex:
                futs = [
                    ex.submit(
                        _extract_session_memories,
                        sess,
                        active_llm,
                        phase=phase,
                    )
                    for sess in conv.sessions
                ]
                for fut in futs:
                    mems.extend(fut.result())
        else:
            for sess in conv.sessions:
                mems.extend(
                    _extract_session_memories(
                        sess,
                        active_llm,
                        phase=phase,
                    )
                )

        self._assert_isolated(conv.conv_id, mems)
        disk.parent.mkdir(parents=True, exist_ok=True)
        tmp = disk.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(mems, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, disk)

        with self._lock:
            self._mem_cache[key] = mems
        return mems

    def get_index(
        self,
        conv: ConversationRecord,
        harness: HarnessState,
        *,
        phase: str = "evolution_extract",
        llm: LLMClient | None = None,
    ) -> tuple[list[dict[str, Any]], MultiViewIndex]:
        ph = harness.extraction_policy_hash()
        dedup_thr = (
            float(harness.dedup_sim_threshold)
            if (harness.enable_memory_consolidation and harness.dedup_sim_threshold < 1.0)
            else 1.0
        )
        key = (conv.conv_id, ph, dedup_thr)
        with self._lock:
            if key in self._index_cache:
                return self._index_cache[key]

        base_key = (conv.conv_id, ph, 1.0)
        with self._lock:
            base_pair = self._index_cache.get(base_key)
        if base_pair is None:
            raw_mems = self.get_memories(conv, harness, phase=phase, llm=llm)
            self._assert_isolated(conv.conv_id, raw_mems)
            base_idx = MultiViewIndex(raw_mems, embedder=self.embedder)
            base_pair = (raw_mems, base_idx)
            with self._lock:
                self._index_cache[base_key] = base_pair

        if dedup_thr >= 1.0:
            return base_pair

        raw_mems, base_idx = base_pair
        consolidated_mems = consolidate_within_session_memories(
            raw_mems,
            base_idx.embeddings,
            dedup_sim_threshold=dedup_thr,
        )
        self._assert_isolated(conv.conv_id, consolidated_mems)
        cons_idx = MultiViewIndex(consolidated_mems, embedder=self.embedder)
        logger.info(
            "M1 within-session dedup [%s thr=%.2f]: %d -> %d memories (-%d)",
            conv.conv_id,
            dedup_thr,
            len(raw_mems),
            len(consolidated_mems),
            len(raw_mems) - len(consolidated_mems),
        )
        with self._lock:
            self._index_cache[key] = (consolidated_mems, cons_idx)
        return consolidated_mems, cons_idx

    @staticmethod
    def _assert_isolated(conv_id: str, mems: list[dict[str, Any]]) -> None:
        prefix = f"{conv_id}::"
        for m in mems:
            sid = str(m.get("session_id") or "")
            if not sid.startswith(prefix):
                raise AssertionError(
                    f"Conversation isolation violation: memory session_id={sid!r} does not belong to {conv_id!r}"
                )


def _to_retrieval_config(harness: HarnessState, *, reference_date: str | None = None) -> RetrievalConfig:
    return RetrievalConfig(
        semantic_top_k=harness.semantic_top_k,
        keyword_top_k=harness.keyword_top_k if harness.enable_lexical else 0,
        structured_top_k=harness.structured_top_k if harness.enable_structured else 0,
        max_context=min(30, harness.max_context),
        enable_entity_swap=False,
        fusion_mode=harness.effective_fusion_mode(),
        weight_semantic=harness.weight_semantic,
        weight_keyword=harness.weight_keyword,
        weight_structured=harness.weight_structured,
        time_decay_half_life_days=harness.time_decay_half_life_days,
        reference_date=reference_date,
        mmr_diversity_weight=harness.mmr_diversity_weight,
        answer_style=harness.answer_style,
    )


def _plan_subqueries(
    query: InferenceQuery,
    harness: HarnessState,
    llm: LLMClient,
    *,
    phase: str,
) -> list[str]:
    mode_hint = (
        "Decompose the question into distinct sub-questions needed to gather all bridge facts."
        if harness.planning_mode == "decompose"
        else "Identify the distinct information items required and write one focused search query per item."
    )
    prompt = (
        f"{mode_hint}\n"
        f"Question: {query.question}\n"
        f"Return ONLY a JSON object with key 'sub_queries' containing 1 to {harness.max_subqs} concise search queries."
    )
    res = llm.chat(
        [
            {"role": "system", "content": "You plan targeted retrieval sub-queries. Output JSON only."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=200,
        temperature=0.0,
        json_mode=True,
        phase=phase,
    )
    parsed = res.parsed
    subqs: list[str] = []
    if isinstance(parsed, dict):
        raw_sq = parsed.get("sub_queries") or parsed.get("queries") or []
        if isinstance(raw_sq, list):
            subqs = [str(s).strip() for s in raw_sq if str(s or "").strip()][: harness.max_subqs]
    if query.question not in subqs:
        subqs = [query.question] + subqs[: max(0, harness.max_subqs - 1)]
    return subqs


def _retrieve_single_query_isolated(
    index: MultiViewIndex,
    query_text: str,
    harness: HarnessState,
    *,
    max_context_override: int | None = None,
    reference_date: str | None = None,
) -> list[RetrievedMemory]:
    """Retrieve from one isolated MultiViewIndex, ensuring lexical/structured views activate even when fusion_mode='semantic_only'."""
    rcfg = _to_retrieval_config(harness, reference_date=reference_date)
    limit = min(30, max_context_override if max_context_override is not None else harness.max_context)
    rcfg.max_context = limit

    # If lexical or structured view is enabled while fusion_mode is still 'semantic_only',
    # interleave enabled views round-robin so semantic_top_k >= max_context never starves lexical/structured hits.
    if (harness.enable_lexical or harness.enable_structured) and harness.fusion_mode == "semantic_only":
        from evospace.multi_retriever import analyze_query

        analysis = analyze_query(query_text)
        view_lists: list[tuple[str, list[tuple[int, float]]]] = [
            ("semantic", index.semantic_search(query_text, top_k=harness.semantic_top_k))
        ]
        if harness.enable_lexical and harness.keyword_top_k > 0:
            view_lists.append(("keyword", index.keyword_search(analysis["keywords"], top_k=harness.keyword_top_k)))
        if harness.enable_structured and harness.structured_top_k > 0:
            view_lists.append(
                (
                    "structured",
                    index.structured_search(
                        persons=analysis["persons"] or None,
                        entities=analysis["entities"] or None,
                        top_k=harness.structured_top_k,
                    ),
                )
            )
        seen: set[int] = set()
        merged_items: list[tuple[int, float, str]] = []
        max_len = max((len(v) for _, v in view_lists), default=0)
        for rank in range(max_len):
            for vname, items in view_lists:
                if rank < len(items):
                    doc_idx, score = items[rank]
                    if doc_idx not in seen:
                        seen.add(doc_idx)
                        merged_items.append((doc_idx, score, vname))
                        if len(merged_items) >= limit:
                            break
            if len(merged_items) >= limit:
                break

        results: list[RetrievedMemory] = []
        for i, score, source in merged_items[:limit]:
            m = index.memories[i]
            results.append(
                RetrievedMemory(
                    content=m.get("content", ""),
                    score=score,
                    persons=m.get("persons", []),
                    timestamp=m.get("timestamp"),
                    location=m.get("location"),
                    entities=m.get("entities", []),
                    topic=m.get("topic"),
                    source=source,
                    memory_id=m.get("memory_id"),
                    session_id=m.get("session_id") or m.get("source_session_id"),
                    source_sample_id=m.get("source_sample_id") or m.get("sample_id"),
                    source_date=m.get("source_date"),
                    dia_ids=list(m.get("dia_ids") or []),
                )
            )
        return results

    return retrieve_multiview(index, query_text, config=rcfg, category=None, reference_date=reference_date)


def _materialize_memory(m: dict[str, Any], score: float, source: str) -> RetrievedMemory:
    return RetrievedMemory(
        content=m.get("content", ""),
        score=score,
        persons=list(m.get("persons") or []),
        timestamp=m.get("timestamp"),
        location=m.get("location"),
        entities=list(m.get("entities") or []),
        topic=m.get("topic"),
        source=source,
        memory_id=m.get("memory_id"),
        session_id=m.get("session_id") or m.get("source_session_id"),
        source_sample_id=m.get("source_sample_id") or m.get("sample_id"),
        source_date=m.get("source_date"),
        dia_ids=list(m.get("dia_ids") or []),
    )


def _expand_amem_neighbors(
    query_text: str,
    primary_hits: list[RetrievedMemory],
    index: MultiViewIndex,
    harness: HarnessState,
    *,
    max_seeds: int = 4,
    max_added: int = 6,
    cross_session_min_sim: float = 0.55,
    hard_context_cap: int = 28,
) -> list[RetrievedMemory]:
    """A-MEM 1-hop associative neighbor linking (same-session temporal + cross-session entity).

    Appends up to `max_added` deduplicated neighbor memories to the tail WITHOUT evicting
    any primary hits (effective context cap = min(max_context + 6, 28)).
    """
    if (
        not harness.enable_memory_consolidation
        or harness.neighbor_link_hops < 1
        or not primary_hits
        or not index.memories
    ):
        return primary_hits

    effective_cap = min(harness.max_context + max_added, hard_context_cap)
    room = min(max_added, max(0, effective_cap - len(primary_hits)))
    if room <= 0:
        return primary_hits

    # Fast lookup from (session_id, content) -> index position (cached on index)
    lookup = getattr(index, "_evov2_mem_lookup", None)
    if lookup is None:
        lookup = {}
        for i, m in enumerate(index.memories):
            key = (str(m.get("session_id") or m.get("source_session_id") or ""), str(m.get("content") or ""))
            lookup.setdefault(key, i)
        setattr(index, "_evov2_mem_lookup", lookup)

    # Query cosine similarity vector (uses index cache & lock)
    q_sims: np.ndarray | None = None
    if index.embeddings is not None and index.embedder is not None:
        with index._embedder_lock:
            qe = index._semantic_query_cache.get(query_text)
            if qe is None:
                qe = index.embedder.encode(
                    [query_text],
                    show_progress_bar=False,
                    normalize_embeddings=True,
                )
                index._semantic_query_cache[query_text] = qe
        q_sims = (index.embeddings @ qe.T).flatten()

    primary_indices: set[int] = set()
    hit_indices: list[int | None] = []
    for h in primary_hits:
        key = (str(h.session_id or ""), str(h.content or ""))
        idx = lookup.get(key)
        hit_indices.append(idx)
        if idx is not None:
            primary_indices.add(idx)

    n_mems = len(index.memories)
    # cand_idx -> (relevance_score, source_tag)
    candidates: dict[int, tuple[float, str]] = {}

    def _add_cand(c_idx: int, src: str) -> None:
        if c_idx in primary_indices:
            return
        sim = float(q_sims[c_idx]) if q_sims is not None else 0.0
        prev = candidates.get(c_idx)
        if prev is None or sim > prev[0]:
            candidates[c_idx] = (sim, src)

    for seed_idx in [i for i in hit_indices[:max_seeds] if i is not None]:
        seed_mem = index.memories[seed_idx]
        seed_sid = str(seed_mem.get("session_id") or seed_mem.get("source_session_id") or "")

        # 1. Same-session immediate temporal neighbors (idx - 1, idx + 1)
        if seed_sid:
            for nb_idx in (seed_idx - 1, seed_idx + 1):
                if 0 <= nb_idx < n_mems:
                    nb_sid = str(
                        index.memories[nb_idx].get("session_id")
                        or index.memories[nb_idx].get("source_session_id")
                        or ""
                    )
                    if nb_sid == seed_sid:
                        _add_cand(nb_idx, "neighbor_temporal")

        # 2. Cross-session entity/person link: top-1 memory from a DIFFERENT session_id
        #    sharing >=1 non-empty entity/person AND query cosine sim >= 0.55
        if q_sims is not None:
            seed_entities = {str(e).strip().lower() for e in (seed_mem.get("entities") or []) if str(e).strip()}
            seed_persons = {str(p).strip().lower() for p in (seed_mem.get("persons") or []) if str(p).strip()}
            linked_entity_docs: set[int] = set()
            linked_person_docs: set[int] = set()
            for e in seed_entities:
                linked_entity_docs |= index.entity_index.get(e, set())
            for p in seed_persons:
                linked_person_docs |= index.person_index.get(p, set())
            cross_pool = linked_entity_docs | linked_person_docs

            best_cross_idx = -1
            best_cross_key: tuple[float, int, int] = (-1.0, 0, 0)
            for c_idx in cross_pool:
                if c_idx in primary_indices:
                    continue
                c_sid = str(
                    index.memories[c_idx].get("session_id")
                    or index.memories[c_idx].get("source_session_id")
                    or ""
                )
                if not c_sid or c_sid == seed_sid:
                    continue
                sim = float(q_sims[c_idx])
                if sim < cross_session_min_sim:
                    continue
                is_ent_match = 1 if c_idx in linked_entity_docs else 0
                rank_key = (sim, is_ent_match, -c_idx)
                if rank_key > best_cross_key:
                    best_cross_key = rank_key
                    best_cross_idx = c_idx
            if best_cross_idx >= 0:
                _add_cand(best_cross_idx, "neighbor_entity")

    if not candidates:
        return primary_hits

    ranked = sorted(candidates.items(), key=lambda kv: (-kv[1][0], kv[0]))[:room]
    neighbors = [
        _materialize_memory(index.memories[c_idx], score=sc, source=src)
        for c_idx, (sc, src) in ranked
    ]
    return list(primary_hits) + neighbors


def retrieve_for_query(
    query: InferenceQuery,
    index: MultiViewIndex,
    harness: HarnessState,
    llm: LLMClient,
    *,
    phase_prefix: str,
) -> tuple[list[RetrievedMemory], float]:
    """Retrieve isolated context for one InferenceQuery; also returns max raw BGE cosine similarity."""
    sem_top = index.semantic_search(query.question, top_k=1)
    max_bge_sim = float(sem_top[0][1]) if sem_top else 0.0

    if not harness.enable_query_planning:
        hits = _retrieve_single_query_isolated(
            index,
            query.question,
            harness,
            reference_date=query.question_date,
        )
    else:
        subqs = _plan_subqueries(query, harness, llm, phase=f"{phase_prefix}_plan")
        merged: dict[str, RetrievedMemory] = {}
        for sq in subqs:
            for h in _retrieve_single_query_isolated(
                index,
                sq,
                harness,
                max_context_override=harness.subq_top_k,
                reference_date=query.question_date,
            ):
                prev = merged.get(h.content)
                if prev is None or h.score > prev.score:
                    merged[h.content] = h
        hits = sorted(merged.values(), key=lambda x: -x.score)[: min(30, harness.max_context)]

    if harness.chronological_sort and len(hits) > 1:
        hits = sorted(hits, key=lambda h: _parse_date_sort_key(h.timestamp or h.source_date))

    if harness.enable_memory_consolidation and harness.neighbor_link_hops >= 1:
        hits = _expand_amem_neighbors(query.question, hits, index, harness)

    return hits, max_bge_sim


def _format_reader_context(
    hits: list[RetrievedMemory],
    harness: HarnessState,
    *,
    max_items: int = 30,
) -> str:
    """Format retrieved memories for QA/verification/sufficiency LLM calls.

    When M1 include_rich_provenance=True, prepends a compact provenance prefix
    `[<timestamp> | <persons>]` (or `[<timestamp>]` if persons is empty), omitting
    redundant boilerplate and avoiding duplicating timestamps already present in content.
    """
    if not hits:
        return "(no retrieved memories)"
    limit = min(max_items, len(hits))
    if not (harness.enable_memory_consolidation and harness.include_rich_provenance):
        return format_context(hits, max_items=limit)

    parts: list[str] = []
    for i, m in enumerate(hits[:limit], 1):
        header_fields: list[str] = []
        ts = str(m.timestamp or m.source_date or "").strip()
        content = str(m.content or "").strip()
        if ts and ts.lower() not in content.lower():
            header_fields.append(ts)
        persons = _union_str_list(m.persons, None)
        if persons:
            header_fields.append(", ".join(persons))
        if header_fields:
            parts.append(f"[Context {i}] [{' | '.join(header_fields)}] {content}")
        else:
            parts.append(f"[Context {i}] {content}")
    return "\n".join(parts)


def _build_answer_messages(query: InferenceQuery, context_str: str, harness: HarnessState) -> list[dict[str, str]]:
    if harness.answer_style == "extractive_span":
        style_inst = (
            "Give a direct, concise, semantically complete best-evidence answer grounded in the memory context. "
            "State the exact fact, complete natural English date (e.g., '21 December 2022', 'May 2023', '2022'; "
            "never hyphenated ISO dates), complete named entity or title, complete comma-separated list of all "
            "relevant items, or a brief grounded inference when clues exist. Avoid verbose conversational filler, "
            "NEVER omit essential factual details, and do not refuse to answer when relevant clues exist."
        )
        schema_hint = 'Return ONLY a JSON object: {"answer": "<concise complete answer>"}'
    elif harness.answer_style == "step_then_concise":
        style_inst = (
            "Briefly identify all relevant facts, clues, and dates in 'reasoning' (1-2 sentences), then give a "
            "direct, concise yet semantically complete best-evidence answer in 'answer' (for factual who/what/when/where/which "
            "questions: exact short phrase, natural English date like '21 December 2022' or 'May 2023', exact entity, "
            "or full comma-separated list — no conversational filler, no missing details). "
            "For open-ended or inferential questions (e.g., why, how, would, might), give your concise judgment "
            "together with a brief supporting reason in one short clause (under 15 words) rather than a bare one-word answer."
        )
        schema_hint = 'Return ONLY a JSON object: {"reasoning": "<brief grounded reasoning>", "answer": "<concise complete answer>"}'
    else:
        style_inst = (
            "Answer the question concisely and directly using the best available evidence in the provided memory "
            "context, keeping the complete essential fact, natural English date (e.g., '21 December 2022' or 'May 2023'), "
            "or entity without verbose filler sentences."
        )
        schema_hint = 'Return ONLY a JSON object: {"answer": "<concise answer>"}'

    rules_block = ""
    if harness.reflective_rules:
        bullets = "\n".join(f"- {r}" for r in harness.reflective_rules)
        rules_block = f"\nGuidelines:\n{bullets}\n"

    q_date_line = f"Question Date: {query.question_date}\n" if query.question_date else ""
    user_prompt = (
        f"{style_inst}\n"
        f"{rules_block}\n"
        f"{q_date_line}"
        f"Question: {query.question}\n\n"
        f"Memory Context:\n{context_str}\n\n"
        f"{schema_hint}"
    )
    return [
        {
            "role": "system",
            "content": "You are an accurate memory-grounded QA assistant. Respond in valid JSON only.",
        },
        {"role": "user", "content": user_prompt},
    ]


def _parse_answer_json(raw: str, parsed: Any) -> str:
    if isinstance(parsed, dict):
        ans = parsed.get("answer")
        if ans is not None:
            return str(ans).strip()
    fallback = parse_json_robust(raw)
    if isinstance(fallback, dict) and fallback.get("answer") is not None:
        return str(fallback["answer"]).strip()
    txt = str(raw or "").strip()
    return txt.splitlines()[0].strip() if txt else ""


def _run_answer_llm(
    query: InferenceQuery,
    hits: list[RetrievedMemory],
    harness: HarnessState,
    llm: LLMClient,
    *,
    phase: str,
) -> str:
    ctx = _format_reader_context(hits, harness, max_items=min(30, len(hits)))
    msgs = _build_answer_messages(query, ctx, harness)
    res = llm.chat(
        msgs,
        max_tokens=512,
        temperature=0.0,
        json_mode=True,
        phase=phase,
    )
    return _parse_answer_json(res.content, res.parsed)


def _run_answer_verification(
    query: InferenceQuery,
    hits: list[RetrievedMemory],
    draft: str,
    harness: HarnessState,
    llm: LLMClient,
    *,
    phase: str,
) -> str:
    ctx = _format_reader_context(hits, harness, max_items=min(30, len(hits)))
    if harness.verification_mode == "strict":
        mode_inst = (
            "Strictly verify every detail of the draft answer against the context. "
            "Rewrite it into a concise yet semantically complete verbatim span supported by the context."
        )
    else:
        mode_inst = (
            "Check whether the context explicitly contradicts the draft answer or provides a more "
            "accurate specific fact. Only revise if clearly supported; otherwise keep the draft unchanged."
        )
    msgs = [
        {"role": "system", "content": "You verify draft answers strictly against evidence. Output JSON only."},
        {
            "role": "user",
            "content": (
                f"{mode_inst}\n\n"
                f"Question: {query.question}\n"
                f"Draft Answer: {draft}\n\n"
                f"Context:\n{ctx}\n\n"
                'Return ONLY a JSON object: {"revised": true/false, "answer": "<final verified answer>"}'
            ),
        },
    ]
    res = llm.chat(msgs, max_tokens=256, temperature=0.0, json_mode=True, phase=phase)
    verified = _parse_answer_json(res.content, res.parsed)
    return verified or draft


def _check_evidence_sufficiency(
    query: InferenceQuery,
    draft_answer: str | None,
    hits: list[RetrievedMemory],
    harness: HarnessState,
    llm: LLMClient,
    *,
    phase: str,
) -> tuple[bool, str]:
    """Calibrated gold-free LLM fallback check for M2 Hybrid Gate.

    In 'conservative' mode (default), escalates ONLY when ZERO relevant direct evidence supports
    the draft answer (requires both evidence_found=false AND verdict='INSUFFICIENT').
    """
    ctx = _format_reader_context(hits, harness, max_items=min(20, len(hits))) if hits else "(empty context)"
    draft_line = f"Current L1 Draft Answer: {draft_answer}\n" if draft_answer else ""

    if harness.lookup_strictness == "conservative":
        inst = (
            "You are a STRICT, CONSERVATIVE escalation gate. A draft answer has already been produced "
            "from the retrieved memories.\n"
            "Set evidence_found=false and verdict='INSUFFICIENT' ONLY if the context contains ZERO relevant "
            "evidence answering the question (the specific requested fact, entity, date, or event is completely "
            "absent and the draft answer is unsupported or guessing).\n"
            "If ANY retrieved memory supports the draft answer (even briefly or implicitly), you MUST output "
            "evidence_found=true and verdict='SUFFICIENT'."
        )
    elif harness.lookup_strictness == "balanced":
        inst = (
            "Check whether the retrieved context supports the draft answer completely. "
            "Mark verdict='INSUFFICIENT' and evidence_found=false only if a core entity, date, list item, "
            "or multi-hop bridge fact required by the question is clearly missing from the context."
        )
    else:
        inst = (
            "Mark verdict='INSUFFICIENT' and evidence_found=false whenever the context does not contain "
            "an explicit verbatim-level statement confirming the exact answer."
        )

    msgs = [
        {
            "role": "system",
            "content": "You decide whether retrieved memory context contains direct evidence for a question. Output JSON only.",
        },
        {
            "role": "user",
            "content": (
                f"{inst}\n\n"
                f"Question: {query.question}\n"
                f"{draft_line}\n"
                f"Retrieved Memory Context:\n{ctx}\n\n"
                'Return ONLY a JSON object: {"evidence_found": true/false, "verdict": "SUFFICIENT" or "INSUFFICIENT", "missing_info": "<brief phrase or empty>"}'
            ),
        },
    ]
    res = llm.chat(msgs, max_tokens=160, temperature=0.0, json_mode=True, phase=phase)
    parsed = res.parsed
    if isinstance(parsed, dict):
        verdict = str(parsed.get("verdict") or "SUFFICIENT").strip().upper()
        ev_found = parsed.get("evidence_found", True)
        if isinstance(ev_found, str):
            ev_found = ev_found.strip().lower() not in ("false", "0", "no")
        missing = str(parsed.get("missing_info") or "").strip()
        if harness.lookup_strictness == "conservative":
            # Require BOTH zero-evidence confirmation AND INSUFFICIENT verdict
            insufficient = (not bool(ev_found)) and (verdict == "INSUFFICIENT")
            return (not insufficient), missing
        return (verdict != "INSUFFICIENT"), missing
    return True, ""


def _select_focused_turns(
    turns: tuple[dict[str, Any], ...],
    query_text: str,
    max_turns: int,
) -> list[dict[str, Any]]:
    if len(turns) <= max_turns:
        return list(turns)
    q_toks = {t for t in re.findall(r"[a-z0-9]+", query_text.lower()) if len(t) > 2}
    best_idx = 0
    best_score = -1
    for i, t in enumerate(turns):
        t_toks = set(re.findall(r"[a-z0-9]+", str(t.get("text") or "").lower()))
        score = len(q_toks & t_toks)
        if score > best_score:
            best_score = score
            best_idx = i
    half = max_turns // 2
    start = max(0, min(best_idx - half, len(turns) - max_turns))
    return list(turns[start : start + max_turns])


def run_gold_free_source_lookup(
    *,
    query: InferenceQuery,
    conv: ConversationRecord,
    conv_memories: list[dict[str, Any]],
    hits: list[RetrievedMemory],
    missing_info: str,
    harness: HarnessState,
    llm: LLMClient,
    phase: str,
) -> tuple[list[RetrievedMemory], list[str]]:
    """ReadAgent-style gold-free source look-up strictly inside conv.

    Accepts ONLY InferenceQuery (architecturally impossible to see gold answers or f1).
    Does NOT mutate conv_memories (ephemeral per-query augmentation only).
    """
    assert isinstance(query, InferenceQuery), "M2 source lookup only accepts gold-free InferenceQuery"
    catalog = build_session_catalog(conv_memories, conv.conv_id, max_chars_per_session=600)
    if not catalog:
        return [], []

    prov_counts = Counter(
        h.session_id for h in hits if h.session_id and h.session_id.startswith(f"{conv.conv_id}::")
    )
    enriched_catalog = []
    for row in catalog:
        c = dict(row)
        c["l1_hit_count"] = prov_counts.get(row["session_id"], 0)
        enriched_catalog.append(c)

    loc = locate_sessions(
        llm_call=llm.as_callable(phase=phase, json_mode=False),
        qid=query.qid,
        question=f"{query.question} (missing: {missing_info})" if missing_info else query.question,
        session_catalog=enriched_catalog,
        top_k=harness.lookup_top_sessions,
    )
    selected_ids = [
        sid for sid in loc.get("selected_session_ids", []) if str(sid).startswith(f"{conv.conv_id}::")
    ][: harness.lookup_top_sessions]

    sess_by_id = {s.session_id: s for s in conv.sessions}
    focus_query = f"{query.question} {missing_info}".strip()
    transcript_blocks = []
    for sid in selected_ids:
        sess = sess_by_id.get(sid)
        if sess is None or not sess.turns:
            continue
        turns = _select_focused_turns(sess.turns, focus_query, harness.lookup_max_turns_per_session)
        lines = [f"[Session {sess.session_id} | Date: {sess.date_str or 'unknown'}]"]
        for t in turns:
            did = t.get("dia_id") or "?"
            spk = t.get("speaker") or "?"
            txt = str(t.get("text") or "").strip()
            if txt:
                lines.append(f"[{did}] {spk}: {txt}")
        transcript_blocks.append("\n".join(lines))

    if not transcript_blocks:
        return [], selected_ids

    prompt = (
        "Read the raw conversation session(s) below and extract 1 to 5 concise, verbatim-grounded "
        "factual statements that DIRECTLY help answer the question. "
        "If the session transcripts contain NO new relevant evidence answering the question, return {\"facts\": []}.\n"
        "Preserve exact names, titles, numbers, and lists from the dialogue. Anchor relative dates into "
        "natural English dates (e.g., '21 December 2022', 'May 2023') using the Session Date — NEVER hyphenated ISO dates.\n\n"
        f"Question: {query.question}\n"
        f"Missing Info Hint: {missing_info or 'any directly relevant detail'}\n\n"
        + "\n\n".join(transcript_blocks)
        + '\n\nReturn ONLY a JSON object: {"facts": [{"content": "...", "timestamp": "natural date or null", "session_id": "..."}]}'
    )
    res = llm.chat(
        [
            {"role": "system", "content": "You extract concise verbatim evidence from dialogue transcripts. Output JSON only."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=512,
        temperature=0.0,
        json_mode=True,
        phase=phase,
    )
    parsed = res.parsed
    raw_facts = []
    if isinstance(parsed, dict):
        raw_facts = parsed.get("facts") or parsed.get("memories") or []
    elif isinstance(parsed, list):
        raw_facts = parsed

    ephemeral: list[RetrievedMemory] = []
    default_sid = selected_ids[0] if selected_ids else None
    default_date = sess_by_id[default_sid].date_str if (default_sid and default_sid in sess_by_id) else None
    if isinstance(raw_facts, list):
        for item in raw_facts[:5]:
            if isinstance(item, str) and item.strip():
                ephemeral.append(
                    RetrievedMemory(
                        content=item.strip(),
                        score=1.0,
                        timestamp=default_date,
                        source="source_lookup",
                        session_id=default_sid,
                        source_sample_id=conv.conv_id,
                        source_date=default_date,
                    )
                )
            elif isinstance(item, dict):
                content = str(item.get("content") or item.get("fact") or "").strip()
                if content:
                    sid = str(item.get("session_id") or (default_sid or ""))
                    sess_date = sess_by_id[sid].date_str if sid in sess_by_id else default_date
                    ts = item.get("timestamp")
                    if isinstance(ts, str) and ts.strip().lower() in ("null", "none", ""):
                        ts = None
                    ephemeral.append(
                        RetrievedMemory(
                            content=content,
                            score=1.0,
                            timestamp=ts or sess_date,
                            source="source_lookup",
                            session_id=sid or default_sid,
                            source_sample_id=conv.conv_id,
                            source_date=sess_date,
                        )
                    )
    return ephemeral, selected_ids


@dataclass
class QueryEvalResult:
    qid: str
    conv_id: str
    question: str
    answer: str
    response: str
    category: int
    f1: float
    bleu1: float
    escalated: bool = False
    escalation_reason: str = ""
    lookup_sessions: list[str] = field(default_factory=list)
    retrieved_contents: list[str] = field(default_factory=list)
    retrieved_session_ids: list[str] = field(default_factory=list)
    max_bge_sim: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "qid": self.qid,
            "conv_id": self.conv_id,
            "question": self.question,
            "answer": self.answer,
            "response": self.response,
            "category": self.category,
            "f1": round(self.f1, 6),
            "bleu1": round(self.bleu1, 6),
            "escalated": self.escalated,
            "escalation_reason": self.escalation_reason,
            "lookup_sessions": self.lookup_sessions,
            "max_bge_sim": round(self.max_bge_sim, 4),
        }


@dataclass
class SplitEvalSummary:
    split_name: str
    n_qas: int
    mean_f1: float
    mean_bleu1: float
    escalation_rate: float
    abstention_rate: float
    avg_pred_words: float
    per_category_f1: dict[str, float]
    rows: list[QueryEvalResult]
    token_usage: dict[str, int]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "split_name": self.split_name,
            "n_qas": self.n_qas,
            "mean_f1": round(self.mean_f1 * 100.0, 2),
            "mean_f1_raw": round(self.mean_f1, 6),
            "mean_bleu1": round(self.mean_bleu1 * 100.0, 2),
            "escalation_rate": round(self.escalation_rate, 4),
            "abstention_rate": round(self.abstention_rate, 4),
            "avg_pred_words": round(self.avg_pred_words, 2),
            "per_category_f1": {k: round(v * 100.0, 2) for k, v in sorted(self.per_category_f1.items())},
            "token_usage": self.token_usage,
        }


def evaluate_split(
    *,
    bundle: SplitBundle,
    harness: HarnessState,
    store: ConversationMemoryStore,
    llm: LLMClient,
    concurrency: int = 16,
    phase_prefix: str = "evolution_eval",
    extract_phase: str = "evolution_extract",
) -> SplitEvalSummary:
    """Evaluate a HarnessState over a SplitBundle with strict per-conversation isolation."""
    usage_before = llm.ledger.snapshot()

    conv_assets: dict[str, tuple[list[dict[str, Any]], MultiViewIndex]] = {}
    for conv_id, conv in bundle.conversations.items():
        conv_assets[conv_id] = store.get_index(conv, harness, phase=extract_phase, llm=llm)

    def _run_one(qa: QAItem) -> QueryEvalResult:
        iq: InferenceQuery = qa.to_inference_query()
        conv = bundle.conversations[iq.conv_id]
        conv_mems, index = conv_assets[iq.conv_id]

        hits, max_sim = retrieve_for_query(
            iq, index, harness, llm, phase_prefix=phase_prefix
        )

        escalated = False
        esc_reason = ""
        lookup_sessions: list[str] = []
        missing_info = ""
        draft_answer: str | None = None

        if harness.enable_source_lookup:
            # Deterministic Hybrid Trigger 1: BGE similarity threshold
            if harness.lookup_sim_threshold is not None and max_sim < harness.lookup_sim_threshold:
                escalated = True
                esc_reason = f"sim<{harness.lookup_sim_threshold}"

            # Deterministic Hybrid Trigger 2: L1 draft abstention check
            if not escalated:
                draft_answer = _run_answer_llm(iq, hits, harness, llm, phase=f"{phase_prefix}_l1")
                if harness.lookup_on_abstention and is_abstention(draft_answer):
                    escalated = True
                    esc_reason = "abstention"

            # Calibrated conservative LLM zero-evidence fallback (strictly checks draft + context)
            if not escalated:
                sufficient, missing_info = _check_evidence_sufficiency(
                    iq, draft_answer, hits, harness, llm, phase=f"{phase_prefix}_m2_gate"
                )
                if not sufficient:
                    escalated = True
                    esc_reason = f"llm_gate_{harness.lookup_strictness}"

            if escalated:
                ephemeral, lookup_sessions = run_gold_free_source_lookup(
                    query=iq,
                    conv=conv,
                    conv_memories=conv_mems,
                    hits=hits,
                    missing_info=missing_info,
                    harness=harness,
                    llm=llm,
                    phase=f"{phase_prefix}_m2_lookup",
                )
                if ephemeral:
                    keep_cap = min(30, max(harness.max_context, len(hits)))
                    hits = ephemeral + hits[: max(0, keep_cap - len(ephemeral))]
                    # Re-answer strictly using active answer_style & reflective_rules;
                    # only overwrite non-abstaining L1 draft if new answer is substantive.
                    re_answer = _run_answer_llm(iq, hits, harness, llm, phase=f"{phase_prefix}_l1")
                    if re_answer and (not is_abstention(re_answer) or draft_answer is None or is_abstention(draft_answer)):
                        draft_answer = re_answer
                # If no new evidence was found and L1 draft already exists, preserve L1 draft untouched!

        if draft_answer is None:
            draft_answer = _run_answer_llm(iq, hits, harness, llm, phase=f"{phase_prefix}_l1")

        final_answer = draft_answer
        if harness.enable_answer_verification:
            final_answer = _run_answer_verification(
                iq, hits, draft_answer, harness, llm, phase=f"{phase_prefix}_verify"
            )

        m = mr1_metrics(final_answer, qa.answer)
        return QueryEvalResult(
            qid=qa.qid,
            conv_id=qa.conv_id,
            question=qa.question,
            answer=qa.answer,
            response=final_answer,
            category=qa.category,
            f1=m["f1"],
            bleu1=m["bleu1"],
            escalated=escalated,
            escalation_reason=esc_reason,
            lookup_sessions=lookup_sessions,
            retrieved_contents=[
                (f"[{h.timestamp}] {h.content}" if h.timestamp else h.content)
                for h in hits
            ],
            retrieved_session_ids=[str(h.session_id or "") for h in hits if h.session_id],
            max_bge_sim=max_sim,
        )

    if concurrency > 1 and len(bundle.qas) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(concurrency, len(bundle.qas))) as ex:
            rows = list(ex.map(_run_one, bundle.qas))
    else:
        rows = [_run_one(qa) for qa in bundle.qas]

    n = len(rows)
    mean_f1 = (sum(r.f1 for r in rows) / n) if n else 0.0
    mean_b1 = (sum(r.bleu1 for r in rows) / n) if n else 0.0
    esc_rate = (sum(1 for r in rows if r.escalated) / n) if n else 0.0
    abs_rate = (sum(1 for r in rows if is_abstention(r.response)) / n) if n else 0.0
    avg_words = (sum(len(r.response.split()) for r in rows) / n) if n else 0.0

    cat_buckets: dict[int, list[float]] = {}
    for r in rows:
        cat_buckets.setdefault(r.category, []).append(r.f1)
    per_cat = {str(c): (sum(vs) / len(vs)) for c, vs in cat_buckets.items() if vs}

    token_delta = llm.ledger.phase_delta(usage_before)
    return SplitEvalSummary(
        split_name=bundle.name,
        n_qas=n,
        mean_f1=mean_f1,
        mean_bleu1=mean_b1,
        escalation_rate=esc_rate,
        abstention_rate=abs_rate,
        avg_pred_words=avg_words,
        per_category_f1=per_cat,
        rows=rows,
        token_usage=token_delta,
    )
