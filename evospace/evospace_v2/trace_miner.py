"""Data-driven D_train Trace Miner (replaces handcrafted recipes).

Runs STRICTLY on D_train (conv-26). Never touches D_val or D_test references.
Computes deterministic 3-layer bottleneck attribution (Extraction / Retrieval / Utilization),
general length/abstention statistics (avg_pred_words, avg_ref_words, overlong_rate, abstention_rate),
maintains Sibling Rollback Memory, and produces a compact (<2,500 tokens) structured DIAGNOSE call.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .capabilities import CAPABILITY_REGISTRY, HarnessState
from .harness_runner import QueryEvalResult, SplitEvalSummary, is_abstention
from .llm_client import LLMClient
from .scoring import simple_tokenize

CONTENT_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "did", "do", "does", "for", "from", "had", "has", "have", "he", "her",
        "him", "his", "how", "i", "in", "is", "it", "its", "of", "on", "or",
        "she", "that", "the", "their", "them", "there", "they", "this", "to",
        "was", "were", "what", "when", "where", "which", "who", "will", "with",
        "would", "you", "your",
    }
)


def _norm_tokens(text: Any) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def _content_tokens(text: str) -> set[str]:
    return {
        t
        for t in _norm_tokens(text)
        if (t.isdigit() or len(t) > 1) and t not in CONTENT_STOPWORDS
    }


def _max_memory_coverage(answer: str, memory_texts: list[str]) -> float:
    """Strict single-memory / pair-memory coverage of a reference answer.

    - Short reference (<= 3 content tokens): requires normalized token-sequence substring match
      in a single memory OR single-memory content-token recall >= 0.75.
    - Multi-word / multi-hop reference (> 3 content tokens): allows a single memory OR at most
      a pair of 2 memories to jointly cover the reference content tokens.
    """
    ref_c = _content_tokens(answer)
    if not ref_c:
        ref_c = set(_norm_tokens(answer))
    if not ref_c:
        return 1.0
    if not memory_texts:
        return 0.0

    ans_norm = " ".join(_norm_tokens(answer))
    padded_ans = f" {ans_norm} " if ans_norm else ""

    if len(ref_c) <= 3:
        best_cov = 0.0
        for m_text in memory_texts:
            if padded_ans:
                m_norm = " ".join(_norm_tokens(m_text))
                if padded_ans in f" {m_norm} ":
                    return 1.0
            m_toks = _content_tokens(m_text)
            cov = len(ref_c & m_toks) / len(ref_c)
            if cov > best_cov:
                best_cov = cov
                if best_cov >= 1.0:
                    return 1.0
        return best_cov

    # Multi-word / multi-hop reference (> 3 content tokens): single or pair-of-2 memories
    unique_hits: set[frozenset[str]] = set()
    best_cnt = 0
    target_cnt = len(ref_c)
    for m_text in memory_texts:
        if padded_ans:
            m_norm = " ".join(_norm_tokens(m_text))
            if padded_ans in f" {m_norm} ":
                return 1.0
        overlap = frozenset(ref_c & _content_tokens(m_text))
        if overlap:
            c = len(overlap)
            if c > best_cnt:
                best_cnt = c
                if best_cnt >= target_cnt:
                    return 1.0
            unique_hits.add(overlap)

    if len(unique_hits) >= 2:
        top_sets = sorted(unique_hits, key=len, reverse=True)[:50]
        n_sets = len(top_sets)
        for i in range(n_sets):
            a = top_sets[i]
            if len(a) * 2 <= best_cnt:
                break
            for j in range(i + 1, n_sets):
                union_cnt = len(a | top_sets[j])
                if union_cnt > best_cnt:
                    best_cnt = union_cnt
                    if best_cnt >= target_cnt:
                        return 1.0

    return best_cnt / target_cnt


def _is_temporal_question(q: str) -> bool:
    ql = q.lower().strip()
    return any(
        ql.startswith(p) or f" {p}" in ql
        for p in ("when ", "what year", "what date", "how long", "what month", "how many years", "how many months")
    )


def _is_multihop_or_list_question(q: str) -> bool:
    ql = q.lower().strip()
    return any(
        k in ql
        for k in ("what kinds", "what types", "which ", "both ", "what are ", "all the ", "how many", "why did", "would ")
    )


@dataclass
class RollbackRecord:
    round_idx: int
    capabilities_edited: list[str]
    patch_summary: str
    patch_signature: str
    delta_train: float
    delta_val: float
    reason: str
    regressed_count_train: int
    top_regressed_examples: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round_idx,
            "capabilities_edited": self.capabilities_edited,
            "patch_summary": self.patch_summary,
            "patch_signature": self.patch_signature,
            "delta_train_pp": round(self.delta_train * 100.0, 2),
            "delta_val_pp": round(self.delta_val * 100.0, 2),
            "reason": self.reason,
            "regressed_count_train": self.regressed_count_train,
            "top_regressed_examples": self.top_regressed_examples[:2],
        }


def compute_bottleneck_attribution(
    train_eval: SplitEvalSummary,
    train_memories_by_conv: dict[str, list[dict[str, Any]]],
    *,
    fail_f1_threshold: float = 0.5,
    tau_cov: float = 0.75,
) -> dict[str, Any]:
    """Deterministic strict 3-layer bottleneck attribution + length/abstention stats on D_train."""
    mem_texts_by_conv: dict[str, list[str]] = {}
    for cid, mems in train_memories_by_conv.items():
        texts: list[str] = []
        for m in mems:
            content = str(m.get("content") or "").strip()
            ts = str(m.get("timestamp") or "").strip()
            texts.append(f"[{ts}] {content}" if ts else content)
        mem_texts_by_conv[cid] = texts

    buckets: dict[str, list[QueryEvalResult]] = {
        "extraction_gap": [],
        "retrieval_gap": [],
        "utilization_gap": [],
    }
    overlong_all = 0
    overlong_failed = 0
    temporal_total = 0
    temporal_failed = 0
    multihop_total = 0
    multihop_failed = 0
    abstention_failed = 0
    total_pred_words = 0
    total_ref_words = 0

    for row in train_eval.rows:
        pred_w = len(str(row.response).split())
        ref_w = len(str(row.answer).split())
        total_pred_words += pred_w
        total_ref_words += ref_w

        pred_toks = simple_tokenize(row.response)
        ref_toks_all = simple_tokenize(row.answer)
        is_overlong = len(pred_toks) > 2 * len(ref_toks_all) + 3
        if is_overlong:
            overlong_all += 1

        is_temp = _is_temporal_question(row.question)
        is_mh = _is_multihop_or_list_question(row.question)
        if is_temp:
            temporal_total += 1
        if is_mh:
            multihop_total += 1

        if row.f1 >= fail_f1_threshold:
            continue

        if is_temp:
            temporal_failed += 1
        if is_mh:
            multihop_failed += 1
        if is_abstention(row.response):
            abstention_failed += 1
        if is_overlong:
            overlong_failed += 1

        mem_texts = mem_texts_by_conv.get(row.conv_id, [])
        ctx_texts = list(row.retrieved_contents)

        cov_ctx = _max_memory_coverage(row.answer, ctx_texts)
        if cov_ctx >= tau_cov:
            buckets["utilization_gap"].append(row)
        else:
            cov_mem = _max_memory_coverage(row.answer, mem_texts)
            if cov_mem >= tau_cov:
                buckets["retrieval_gap"].append(row)
            else:
                buckets["extraction_gap"].append(row)

    n_all = max(1, len(train_eval.rows))
    n_failed = sum(len(v) for v in buckets.values())
    denom = max(1, n_failed)
    p_m = len(buckets["extraction_gap"]) / denom
    p_r = len(buckets["retrieval_gap"]) / denom
    p_p = len(buckets["utilization_gap"]) / denom

    representatives: dict[str, list[dict[str, Any]]] = {}
    for bname, items in buckets.items():
        items_sorted = sorted(items, key=lambda r: (r.f1, r.qid))
        reps = []
        for r in items_sorted[:2]:
            reps.append(
                {
                    "qid": r.qid,
                    "question": r.question[:180],
                    "prediction": r.response[:140],
                    "train_reference": r.answer[:120],
                    "f1": round(r.f1, 2),
                    "error_tag": bname,
                    "top_snippets": [s[:140] for s in r.retrieved_contents[:3]],
                }
            )
        representatives[bname] = reps

    comp_scores = {"M": p_m, "R": p_r, "P": p_p}
    heuristic_dominant = max(comp_scores.items(), key=lambda kv: kv[1])[0]

    return {
        "n_train": train_eval.n_qas,
        "train_f1": round(train_eval.mean_f1 * 100.0, 2),
        "n_failed": n_failed,
        "bottleneck_counts": {
            "extraction_gap_M": len(buckets["extraction_gap"]),
            "retrieval_gap_R": len(buckets["retrieval_gap"]),
            "utilization_gap_P": len(buckets["utilization_gap"]),
        },
        "bottleneck_vector": {
            "p_M": round(p_m, 3),
            "p_R": round(p_r, 3),
            "p_P": round(p_p, 3),
        },
        "heuristic_dominant": heuristic_dominant,
        "error_stats": {
            "avg_pred_words": round(total_pred_words / n_all, 2),
            "avg_ref_words": round(total_ref_words / n_all, 2),
            "overlong_rate": round(overlong_all / n_all, 3),
            "abstention_rate": round(train_eval.abstention_rate, 3),
            "overlong_share_of_failures": round(overlong_failed / denom, 3),
            "abstention_share_of_failures": round(abstention_failed / denom, 3),
            "temporal_error_rate": round(temporal_failed / max(1, temporal_total), 3),
            "multihop_list_error_rate": round(multihop_failed / max(1, multihop_total), 3),
        },
        "representative_traces": representatives,
    }


def diagnose_train(
    *,
    train_eval: SplitEvalSummary,
    train_memories_by_conv: dict[str, list[dict[str, Any]]],
    harness: HarnessState,
    active_caps: list[str],
    registry_pool: tuple[str, ...],
    rollback_history: list[RollbackRecord],
    llm: LLMClient,
    seed: int = 42,
) -> dict[str, Any]:
    """Run deterministic attribution + 7B/8B-safe structured DIAGNOSE strictly on D_train."""
    attr = compute_bottleneck_attribution(train_eval, train_memories_by_conv)

    unopened = [
        {
            "id": cid,
            "component": CAPABILITY_REGISTRY[cid].component,
            "name": CAPABILITY_REGISTRY[cid].name,
            "summary": CAPABILITY_REGISTRY[cid].summary,
        }
        for cid in registry_pool
        if cid not in set(active_caps)
    ]

    compact_payload = {
        "current_harness_summary": {
            "semantic_top_k": harness.semantic_top_k,
            "max_context": harness.max_context,
            "enable_lexical": harness.enable_lexical,
            "enable_structured": harness.enable_structured,
            "fusion_mode": harness.effective_fusion_mode(),
            "mmr_diversity_weight": harness.mmr_diversity_weight,
            "enable_query_planning": harness.enable_query_planning,
            "answer_style": harness.answer_style,
            "reflective_rules": harness.reflective_rules,
            "enable_answer_verification": harness.enable_answer_verification,
            "enable_memory_consolidation": harness.enable_memory_consolidation,
            "dedup_sim_threshold": harness.dedup_sim_threshold,
            "include_rich_provenance": harness.include_rich_provenance,
            "neighbor_link_hops": harness.neighbor_link_hops,
            "enable_source_lookup": harness.enable_source_lookup,
        },
        "active_capabilities": sorted(active_caps),
        "unopened_capabilities": unopened,
        "train_attribution": {
            "train_f1": attr["train_f1"],
            "n_failed": attr["n_failed"],
            "bottleneck_vector": attr["bottleneck_vector"],
            "bottleneck_counts": attr["bottleneck_counts"],
            "error_stats": attr["error_stats"],
        },
        "representative_train_failures": attr["representative_traces"],
        "recent_rollbacks": [rb.to_dict() for rb in rollback_history[-5:]],
    }

    prompt = (
        "Analyze the training failure attribution, length statistics (avg_pred_words vs avg_ref_words, "
        "overlong_rate, abstention_rate), and representative failure traces below.\n"
        "Identify the single dominant bottleneck component ('R' for Retrieval, 'P' for Prompt/Answering/Formatting, "
        "or 'M' for Memory Extraction/Source Lookup) and synthesize 3 to 5 concise, dataset-agnostic failure patterns.\n"
        "Ground dominant_component directly in train_attribution.bottleneck_vector (p_M for M, p_R for R, p_P for P) "
        "and error_stats: choose 'M' when p_M is largest, 'R' when p_R is largest, and 'P' when p_P is largest "
        "(or when severe verbosity/overlong_rate clearly dominates). "
        "If avg_pred_words is much larger than avg_ref_words or overlong_rate is high, explicitly note verbose answer phrasing as a key P failure pattern.\n\n"
        f"{json.dumps(compact_payload, ensure_ascii=False)}\n\n"
        "Return ONLY a JSON object matching this exact schema:\n"
        '{\n'
        '  "dominant_component": "R" | "P" | "M",\n'
        '  "mined_failure_patterns": ["pattern 1", "pattern 2", "pattern 3"],\n'
        '  "evidence_summary": "<= 50 words summarizing bottleneck evidence",\n'
        '  "confidence": 0.0\n'
        '}'
    )

    def _validate(obj: Any) -> tuple[bool, str]:
        if not isinstance(obj, dict):
            return False, "Output must be a JSON object"
        dom = str(obj.get("dominant_component") or "").strip().upper()
        if dom not in ("R", "P", "M"):
            return False, "dominant_component must be one of 'R', 'P', 'M'"
        pats = obj.get("mined_failure_patterns")
        if not isinstance(pats, list) or len(pats) < 1:
            return False, "mined_failure_patterns must be a non-empty list of strings"
        try:
            conf = float(obj.get("confidence", 0.5))
        except (TypeError, ValueError):
            return False, "confidence must be a float in [0.0, 1.0]"
        if not (0.0 <= conf <= 1.0):
            return False, "confidence must be in [0.0, 1.0]"
        return True, ""

    res = llm.chat_json(
        [
            {"role": "system", "content": "You diagnose agent memory/retrieval/prompt failures from trace data. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        validator=_validate,
        max_tokens=512,
        temperature=0.0,
        phase="evolution_meta_diagnose",
        max_retries=2,
        seed=seed,
    )

    if res.json_valid and isinstance(res.parsed, dict):
        dom = str(res.parsed["dominant_component"]).strip().upper()
        pats = [str(p).strip() for p in res.parsed["mined_failure_patterns"] if str(p).strip()][:5]
        summary = str(res.parsed.get("evidence_summary") or "").strip()
        conf = float(res.parsed.get("confidence", 0.7))
    else:
        dom = attr["heuristic_dominant"]
        pats = [
            f"Dominant deterministic failure bucket is {dom} (p_M={attr['bottleneck_vector']['p_M']}, p_R={attr['bottleneck_vector']['p_R']}, p_P={attr['bottleneck_vector']['p_P']})."
        ]
        summary = "Deterministic bottleneck fallback after JSON parse failure."
        conf = 0.5

    return {
        "dominant_component": dom,
        "mined_failure_patterns": pats,
        "evidence_summary": summary,
        "confidence": round(conf, 3),
        "json_valid": res.json_valid,
        "retries_used": res.retries_used,
        "attribution": attr,
    }
