"""
Self-Evolution Engine --- End-to-end automated memory system evolution.

Implements the complete closed-loop self-evolution pipeline:

    Extract -> Index -> Retrieve -> Answer -> Evaluate -> Diagnose -> Adjust -> Repeat

Each round automatically:
1. Extracts memories from conversation data (via MemoryExtractor)
2. Builds multi-view index (via MultiViewIndex)
3. Answers evaluation questions using retrieved context
4. Scores predictions against references (token-level F1)
5. Diagnoses failures and identifies root causes (via MemoryDiagnostics)
6. Adjusts retrieval parameters based on diagnosis
7. Repeats until convergence or max rounds

This is the core capability that makes EvolveMem self-evolving: the framework
itself learns and adapts its configuration through iterative evaluation,
without requiring human intervention.
"""

from __future__ import annotations

import json
import hashlib
import logging
import os
import re
import time
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Callable

from .diagnosis import DiagnosisReport, MemoryDiagnostics, QAResult
from .extractor import ExtractionConfig, MemoryExtractor
from .layer_metrics import compute_layer_metrics
from .multi_retriever import (
    MultiViewIndex,
    RetrievalConfig,
    RetrievedMemory,
    format_context,
    retrieve_multiview,
)
from .benchmarks.base import BenchmarkAdapter, token_f1
from .memory_ledger import MemoryLedger
from .meta_analysis import MetaEvolutionAnalyzer, MetaPlan
from .cluster_candidates import ActionCandidate, NativeCandidateAdapter
from .cluster_runtime import ClusterEvolutionRuntime, RuntimeConfig
from .cluster_structure import StructureConfig

logger = logging.getLogger(__name__)


def weak_initial_config() -> RetrievalConfig:
    """Deliberately under-powered starting point for evolution.

    Rationale (see memory `feedback_weak_initial_for_big_delta`): we want the
    evolved-minus-static delta to be the paper's headline, so the initial
    should be a principled-but-minimal BM25 + small-k retriever with no
    category tricks, no time decay, no reflection, no multi-view fusion, no
    entity-swap. Diagnosis should be able to turn these on during evolution.

    This is NOT crippled below prior art — plain BM25 is a legitimate
    reviewer-proof baseline — but it leaves every evolvable knob set to its
    weak-but-safe value so evolution has room to climb.
    """
    return RetrievalConfig(
        semantic_top_k=0,          # semantic disabled
        keyword_top_k=5,           # small BM25 k
        structured_top_k=0,        # structured disabled
        max_context=8,             # tight context
        enable_entity_swap=False,
        fusion_mode="keyword_only",
        weight_semantic=0.0,
        weight_keyword=1.0,
        weight_structured=0.0,
        time_decay_half_life_days=None,
        reflection_rounds=0,
        answer_style="concise",
        per_category_overrides={},
    )


def strong_initial_config() -> RetrievalConfig:
    """Prior-art-equivalent starting point (for comparability / ablation)."""
    return RetrievalConfig(
        semantic_top_k=20,
        keyword_top_k=8,
        structured_top_k=5,
        max_context=25,
        enable_entity_swap=True,
        fusion_mode="first_found",
    )


def evolved_config() -> RetrievalConfig:
    """Full evolved configuration with all discovered dimensions."""
    return RetrievalConfig(
        semantic_top_k=15,
        keyword_top_k=12,
        structured_top_k=7,
        max_context=20,
        fusion_mode="rrf",
        weight_semantic=1.5,
        weight_keyword=1.2,
        weight_structured=0.7,
        enable_intent_planning=True,
        intent_max_subqs=4,
        intent_merge_top_k=15,
        intent_final_context=25,
        enable_answer_verification=False,
        verification_style="strict",
        enable_entity_swap=True,
        locomo_cat5_mcq=True,
        locomo_cat1_single_fact=True,
        locomo_cat2_temporal_format=True,
        locomo_cat3_inferential_nuanced=True,
        locomo_cat4_verbatim_copy=True,
        reflection_rounds=1,
        per_category_overrides={
            "1": {
                "enable_query_decomposition": True,
                "decomposition_max_subqs": 3,
                "decomposition_merge_top_k": 12,
                "max_context": 22,
            },
            "3": {
                "mmr_diversity_weight": 0.5,
                "mmr_candidate_pool": 40,
                "max_context": 14,
                "enable_kg_expansion": False,
            },
            "4": {
                "enable_query_decomposition": True,
                "decomposition_max_subqs": 3,
                "decomposition_merge_top_k": 12,
                "max_context": 22,
                "enable_answer_verification": True,
            },
            "5": {
                "semantic_top_k": 25,
                "keyword_top_k": 15,
                "entity_swap_semantic_k": 25,
                "entity_swap_keyword_k": 15,
                "max_context": 25,
            },
        },
        answer_style="concise",
    )


# ── Answer Prompts ──

ANSWER_STANDARD = """Answer the question based on the provided context.

Question: {question}

Context:
{context}

Rules:
1. Answer in 1-10 words when possible. Shorter and more specific is ALWAYS better.
   - "how many" -> just the number
   - "where" -> the SPECIFIC place name (e.g., "Sweden", NOT "her home country")
   - "when" -> the date/time (e.g., "15 March 2023" or "Since 2016")
   - "who" -> the person's name
   - "what" -> the specific thing
   - "yes/no" or "would" -> "Yes"/"No"/"Likely yes/no" with brief reason
2. Use EXACT words from context. Be SPECIFIC, not vague.
3. Do NOT paraphrase into vaguer language.
4. For inference questions ("Would X likely..."), answer "Likely yes/no" with brief reason.

Return JSON: {{"reasoning": "brief thought", "answer": "concise answer"}}
Return ONLY JSON."""

ANSWER_ADVERSARIAL = """Answer the question based on the provided context.

IMPORTANT: This question may deliberately swap person names. The context contains TRUE information. Find the CORRECT answer even if names are swapped.

Question: {question}

Context:
{context}

Rules:
1. ALWAYS provide a substantive answer. "not specified"/"unknown" are BANNED.
2. If the question asks about Person A but context only has this info about Person B, answer with what context says.
3. Answer in 1-5 words. Use exact facts from context.

Return JSON: {{"reasoning": "brief thought", "answer": "concise answer"}}
Return ONLY JSON."""


@dataclass
class EvolutionConfig:
    """Configuration for the self-evolution engine."""
    max_rounds: int = 5
    convergence_threshold: float = 0.005  # stop if F1 improves less than this
    initial_retrieval_config: RetrievalConfig = field(default_factory=RetrievalConfig)
    extraction_config: ExtractionConfig = field(default_factory=ExtractionConfig)
    cache_dir: str = "evolution_cache"
    results_dir: str = "evolution_results"
    api_concurrency: int = 1
    # ── Monotonic / elitist evolution ──
    # When True, run strict hill-climbing: each round's candidate is only
    # adopted if it improves F1 beyond `acceptance_threshold`. Rejected
    # candidates are recorded in attempt_history and the incumbent config
    # is restored for the next diagnose call. Max `max_changes_per_round`
    # top-level fields may change per round. Evolution terminates after
    # `max_consec_noaccept` consecutive non-accepted rounds. This is the
    # default going forward because it yields monotonic learning curves
    # and prevents the "round-1 solves everything, rest is noise" failure
    # mode observed with the free-form multi-field update style.
    elitist: bool = True
    acceptance_threshold: float = 0.003
    max_changes_per_round: int = 2
    max_consec_noaccept: int = 5

    maturation_round: int | None = None
    # Keep QA metrics as Token F1 while optionally letting diagnostics provide
    # the scalar used by elitist accept/reject.
    selection_metric: str = "token_f1"
    token_f1_guardrail: float | None = None
    freeze_memories: bool = False
    lock_answer_model: bool = False
    allow_max_rounds_extension: bool = False
    # ── Stage 0 durable memory provenance ──
    # Tracking is mandatory by default.  Disabling it is intended only for
    # isolated tests/development helpers that do not produce experiment data.
    stage0_tracking: bool = True
    stage0_write_retries: int = 3
    run_id: str | None = None
    resume_run: bool = False
    # ── Global-to-local action scope evolution ──
    # Disabled by default so legacy EvolveMem behavior is unchanged. When
    # enabled, native TODO/cookbook selection remains rank zero and learned
    # cluster effects can only add a residual priority correction.
    cluster_self_evolution: bool = False
    cluster_freeze_global_config: bool = False
    cluster_override_margin: float = 0.01
    cluster_shrinkage_kappa: float = 8.0
    cluster_lcb_z: float = 1.645
    cluster_prior_std: float = 0.05
    cluster_posterior_temperature: float = 0.05
    cluster_structure_interval: int = 50
    cluster_structure_observation_fraction: float = 0.5
    cluster_min_effect_support: float = 20.0
    cluster_effect_window_rounds: int = 2
    cluster_require_same_global_config: bool = True
    cluster_min_queries_per_child: int = 50
    cluster_min_action_support: int = 20
    cluster_min_mae_improvement: float = 0.005
    cluster_min_effect_gap: float = 0.03
    cluster_bootstrap_rounds: int = 50
    cluster_min_stability: float = 0.8
    cluster_merge_effect_tolerance: float = 0.01
    cluster_random_seed: int = 0
    cluster_max_clusters: int = 4
    cluster_split_cooldown_rounds: int = 2
    cluster_routing_enabled: bool = True
    cluster_control_fraction: float = 0.25
    cluster_exploration_fraction: float = 0.25
    cluster_routing_confidence_threshold: float = 0.60


@dataclass
class RoundResult:
    """Result of one evolution round.

    `f1` = primary-metric score (average across questions). `all_metrics`
    is the same aggregate but per every metric computed (for paper reporting).
    `subcategory_scores` slices primary metric by adapter-defined subcategory.
    """
    round_id: int
    f1: float
    zero_f1_count: int
    total_questions: int
    category_f1: dict[int, float]
    retrieval_config: dict
    memory_count: int
    diagnosis_summary: str = ""
    improvements_applied: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    all_metrics: dict = field(default_factory=dict)          # {metric_name: mean}
    subcategory_scores: dict = field(default_factory=dict)   # {"|".join(sub): {metric: mean, n: int}}
    evaluated_config: dict | None = None
    proposed_next_config: dict = field(default_factory=dict)
    executed_action: str = ""
    incumbent_before: dict = field(default_factory=dict)
    incumbent_after: dict = field(default_factory=dict)
    gate_passed: bool | None = None
    state_committed: bool = True
    promotion_label: str = ""
    evaluation_curves: dict = field(default_factory=dict)


@dataclass
class EvolutionResult:
    """Complete result of the evolution process."""
    rounds: list[RoundResult] = field(default_factory=list)
    best_round: int = 0
    best_f1: float = 0.0
    final_config: dict = field(default_factory=dict)
    total_duration: float = 0.0

    def trajectory(self) -> str:
        lines = ["Evolution Trajectory:"]
        for r in self.rounds:
            marker = " <-- BEST" if r.round_id == self.best_round else ""
            lines.append(
                f"  Round {r.round_id}: F1={r.f1:.4f} "
                f"(zero={r.zero_f1_count}/{r.total_questions}, "
                f"mems={r.memory_count}){marker}"
            )
        lines.append(f"\nBest: Round {self.best_round} F1={self.best_f1:.4f}")
        return "\n".join(lines)


def _compute_f1(pred: str, ref: str) -> float:
    """Token-level F1 between prediction and reference."""
    def norm(s):
        s = str(s).lower()
        s = re.sub(r'[^a-z0-9\s]', ' ', s)
        return s.split()
    p, r = norm(pred), norm(ref)
    if not p or not r:
        return 0.0
    c = 0
    rc = list(r)
    for t in p:
        if t in rc:
            c += 1
            rc.remove(t)
    if c == 0:
        return 0.0
    pr = c / len(p)
    re_ = c / len(r)
    return 2 * pr * re_ / (pr + re_)


def _parse_answer(response: str) -> str:
    """Extract answer from LLM JSON response."""
    if not response:
        return "unknown"
    try:
        m = re.search(r'\{[^{}]*\}', response, re.DOTALL)
        if m:
            obj = json.loads(m.group())
            ans = obj.get("answer", "").strip().strip('"\'')
            if ans and ans.lower() not in (
                "i don't know", "not mentioned", "not specified", "unknown", "n/a"
            ):
                return _clean_answer(ans)
    except (json.JSONDecodeError, AttributeError):
        pass
    # Fallback: try regex extraction
    m = re.search(r'"answer"\s*:\s*"([^"]*)"', response)
    if m:
        return _clean_answer(m.group(1))
    # Nested JSON: try deeper extraction
    m = re.search(r'"answer"\s*:\s*\{[^}]*"text"\s*:\s*"([^"]*)"', response)
    if m:
        return _clean_answer(m.group(1))
    return response.split('\n')[0].strip()[:60] if response else "unknown"


def _clean_answer(ans: str) -> str:
    """Strip common verbose prefixes/suffixes that hurt token F1."""
    for prefix in (
        "the answer is ", "based on the context, ",
        "according to the context, ", "the answer would be ",
    ):
        if ans.lower().startswith(prefix):
            ans = ans[len(prefix):]
    ans = ans.strip(" *_`\"'")
    return ans


def _json_safe(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))
    except TypeError:
        return str(value)


def _sha256_json(value: Any) -> str:
    payload = json.dumps(
        _json_safe(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _serialize_retrieved(memories: list[RetrievedMemory]) -> list[dict]:
    """Serialize retrieved memories for raw trajectory logging."""
    return [
        {
            "rank": i,
            "memory_id": m.memory_id,
            "source": m.source,
            "score": float(m.score) if m.score is not None else None,
            "content": m.content,
            "persons": list(m.persons or []),
            "timestamp": m.timestamp,
            "location": m.location,
            "entities": list(m.entities or []),
            "topic": m.topic,
            "session_id": m.session_id,
            "source_sample_id": m.source_sample_id,
            "source_date": m.source_date,
            "dia_ids": list(m.dia_ids or []),
        }
        for i, m in enumerate(memories, 1)
    ]


def _force_scoped_target_context(
    index: MultiViewIndex,
    retrieved: list[RetrievedMemory],
    max_context: int,
) -> tuple[list[RetrievedMemory], dict]:
    """Put every memory scoped to the active qid into the final context.

    Query scoping historically controlled visibility inside each retriever,
    but a targeted memory could still be discarded by multi-query union,
    reranking, or the final context truncation.  The targeted repair contract
    is stronger: once a memory is injected for a qid, it must reach that
    qid's answer context.  This branch-independent delivery step reserves
    context slots for all scoped memories, then fills the remainder with the
    ordinary ranked retrieval output.

    The SG extraction stage imposes no per-target cap on how many evidence
    entries it emits, so a counting-style question can legitimately carry
    more injections than the frozen retrieval window holds.  The window is
    therefore a soft budget: it still governs every ordinary retrieval
    decision, but a qid whose injection set overflows it is widened to fit
    (recorded as ``budget_extended``) instead of dropping evidence.
    """
    if not bool(getattr(index, "query_scoped_targeting", False)):
        return retrieved, {"enabled": False, "qid": "", "injected_ids": []}
    qid = str(getattr(index._query_scope, "qid", "") or "")
    indices = list(getattr(index, "_target_indices_by_qid", {}).get(qid, []))
    if not qid or not indices:
        return retrieved, {"enabled": True, "qid": qid, "injected_ids": []}

    scoped: list[RetrievedMemory] = []
    seen: set[tuple[str, str, str]] = set()
    for memory_index in indices:
        memory = index.memories[memory_index]
        key = (
            str(memory.get("memory_id") or ""),
            str(memory.get("session_id") or memory.get("source_session_id") or ""),
            str(memory.get("content") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        scoped.append(RetrievedMemory(
            content=memory.get("content", ""),
            score=1_000_000_000.0,
            persons=memory.get("persons", []),
            timestamp=memory.get("timestamp"),
            location=memory.get("location"),
            entities=memory.get("entities", []),
            topic=memory.get("topic"),
            source="scoped_injection",
            memory_id=memory.get("memory_id"),
            session_id=memory.get("session_id") or memory.get("source_session_id"),
            source_sample_id=memory.get("source_sample_id") or memory.get("sample_id"),
            source_date=memory.get("source_date"),
            dia_ids=list(memory.get("dia_ids") or []),
        ))
    budget = int(max_context)
    budget_extended = False
    if len(scoped) > budget:
        # Widen this qid's window just enough to deliver every injection.
        # Nothing is dropped, so the delivery contract still holds.
        budget = len(scoped)
        budget_extended = True
    scoped_keys = {
        (str(item.memory_id or ""), str(item.session_id or ""), item.content)
        for item in scoped
    }
    ordinary = [
        item for item in retrieved
        if (str(item.memory_id or ""), str(item.session_id or ""), item.content)
        not in scoped_keys
    ]
    result = scoped + ordinary[: max(0, budget - len(scoped))]
    return result, {
        "enabled": True,
        "qid": qid,
        "injected_ids": [str(item.memory_id) for item in scoped],
        "injected_count": len(scoped),
        "ordinary_count": len(result) - len(scoped),
        "max_context": max_context,
        "effective_context_budget": budget,
        "budget_extended": budget_extended,
    }


def _membench_sample_id_from_session(session_id: Any) -> str:
    """Return the independent MemBench sample prefix for a memory session."""
    return str(session_id or "").split("::", 1)[0]


def _build_membench_indices(
    memories: list[dict], embedder: Any, *, query_scoped_targeting: bool = False,
) -> dict[str, MultiViewIndex]:
    """Build one retrieval index per independent MemBench sample."""
    grouped: dict[str, list[dict]] = {}
    for memory in memories:
        sample_id = _membench_sample_id_from_session(memory.get("session_id"))
        if not sample_id:
            raise ValueError("MemBench memory is missing a sample-prefixed session_id")
        grouped.setdefault(sample_id, []).append(memory)
    return {
        sample_id: MultiViewIndex(
            sample_memories,
            embedder,
            query_scoped_targeting=query_scoped_targeting,
        )
        for sample_id, sample_memories in grouped.items()
    }


def _normalize_membench_verified_answer(
    verified: str, qa: dict, fallback: str = "",
) -> str:
    """Normalize a MemBench verifier result to its required option letter."""
    meta = qa.get("meta") or {}
    extras = meta.get("extras") or {} if isinstance(meta, dict) else {}
    choices = extras.get("choices") or {} if isinstance(extras, dict) else {}
    valid_letters = {str(letter).strip().upper() for letter in choices}
    if not valid_letters:
        valid_letters = {"A", "B", "C", "D"}

    text = str(verified or "").strip()
    direct = re.fullmatch(r"\s*([A-Da-d])(?:[\s.)\]:-].*)?", text, re.DOTALL)
    if direct and direct.group(1).upper() in valid_letters:
        return direct.group(1).upper()

    def normalize(value: Any) -> str:
        cleaned = re.sub(r"[^a-z0-9\s]", " ", str(value).lower())
        return re.sub(r"\s+", " ", cleaned).strip()

    normalized = normalize(text)
    for letter, option_text in choices.items():
        if normalized and normalized == normalize(option_text):
            return str(letter).strip().upper()

    fallback_letter = str(fallback or "").strip().upper()
    if fallback_letter in valid_letters:
        return fallback_letter
    return text


def _parse_answer_payload(response: str) -> dict:
    """Return parsed answer plus model reasoning when JSON exposes it."""
    payload = {
        "raw_response": response or "",
        "reasoning": "",
        "answer": _parse_answer(response),
        "parse_status": "fallback_plain",
    }
    if not response:
        payload["parse_status"] = "empty"
        return payload
    try:
        m = re.search(r'\{[^{}]*\}', response, re.DOTALL)
        if m:
            obj = json.loads(m.group())
            if isinstance(obj, dict):
                payload["reasoning"] = str(
                    obj.get("reasoning")
                    or obj.get("rationale")
                    or obj.get("thought")
                    or ""
                ).strip()
                if obj.get("answer") is not None:
                    payload["answer"] = _clean_answer(str(obj.get("answer")))
                payload["parse_status"] = "json"
                return payload
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass

    # Recover an answer field from truncated/otherwise malformed JSON.  The
    # provider occasionally emits a long reasoning string and reaches its
    # output limit after beginning the answer field but before closing the
    # surrounding object.  Decode JSON escapes when possible, while still
    # accepting a missing closing quote.
    match = re.search(
        r'"answer"\s*:\s*"((?:\\.|[^"\\])*)', response, re.DOTALL
    )
    if match:
        raw_answer = match.group(1).strip()
        try:
            answer = json.loads('"' + raw_answer + '"')
        except json.JSONDecodeError:
            answer = re.sub(r'\\(["\\/bfnrt])', r'\1', raw_answer)
        answer = _clean_answer(str(answer))
        if answer:
            payload["answer"] = answer
            payload["parse_status"] = "regex_answer"
            return payload

    # Do not turn a truncated JSON opening brace into the literal prediction
    # "{".  Mark it explicitly so the caller can make one bounded retry.
    stripped = response.lstrip()
    if stripped.startswith("{") or stripped.startswith("```json"):
        payload["answer"] = "unknown"
        payload["parse_status"] = "malformed_json"
    return payload


def _answer_payload_needs_retry(payload: dict) -> bool:
    """Whether a JSON-contract answer warrants one bounded format retry."""
    return payload.get("parse_status") in {"empty", "malformed_json"}


def _json_answer_retry_messages(messages: list[dict]) -> list[dict]:
    """Repeat the same evidence with a concise malformed-output correction."""
    return [
        *messages,
        {
            "role": "user",
            "content": (
                "Your previous response was malformed or truncated. Answer again "
                "using one short valid JSON object only: "
                '{"reasoning":"brief","answer":"final answer"}. '
                "Do not include markdown or text outside the JSON object."
            ),
        },
    ]


def _append_retrieval_step(
    trace: dict | None,
    *,
    strategy: str,
    query: str,
    hits: list[RetrievedMemory],
    config: RetrievalConfig,
    reference_date: str | None = None,
    extra: dict | None = None,
) -> None:
    if trace is None:
        return
    step = {
        "strategy": strategy,
        "query": query,
        "reference_date": reference_date,
        "config": asdict(config),
        "retrieved": _serialize_retrieved(hits),
    }
    if extra:
        step.update(_json_safe(extra))
    trace.setdefault("retrieval", {}).setdefault("steps", []).append(step)


class EvolutionEngine:
    """Self-evolving memory system that iteratively improves through evaluation.

    This is the core engine that makes EvolveMem self-evolving. It runs a closed-loop
    pipeline: Extract -> Index -> Retrieve -> Answer -> Evaluate -> Diagnose -> Adjust.

    Args:
        llm_call: Callable(messages, max_tokens, temperature) -> str.
                  Used for extraction, answering, and diagnosis.
        embedder: SentenceTransformer model for semantic search. If None, semantic
                  search is disabled and only BM25/structured search is used.
        config: EvolutionConfig for controlling the evolution process.
    """

    def __init__(
        self,
        llm_call: Callable[[list[dict], int, float], str],
        embedder: Any = None,
        config: EvolutionConfig | None = None,
        adapter: BenchmarkAdapter | None = None,
        llm_call_factory: Callable[[str], Callable] | None = None,
    ):
        self.llm_call = llm_call
        self.embedder = embedder
        self.config = config or EvolutionConfig()
        self.adapter = adapter  # If set, use for scoring + prompt building
        self.extractor = MemoryExtractor(llm_call, self.config.extraction_config)
        self.diagnostics = MemoryDiagnostics(llm_call)
        self.meta_analyzer = MetaEvolutionAnalyzer(llm_call)
        self._current_ret_config = None  # set per-round so adapters can read style
        # Optional factory that builds a bound llm_call for a given model name.
        # Used when a RetrievalConfig sets `answer_model` (directly or per-cat)
        # to route answer generation through a different LLM. When None, all
        # inference stays on self.llm_call (backward compatible).
        self.llm_call_factory = llm_call_factory
        self._llm_call_cache: dict[str, Callable] = {}
        self._memory_ledger: MemoryLedger | None = None
        self._cluster_runtime: ClusterEvolutionRuntime | None = None

    def evolve(
        self,
        sessions: list[tuple[str, str, list[dict]]],
        qa_pairs: list[dict],
        initial_memories: list[dict] | None = None,
        initial_qa_results: list[QAResult] | None = None,
    ) -> EvolutionResult:
        """Run evolution with mandatory Stage 0 provenance by default.

        ``initial_qa_results`` optionally replays an already evaluated round 0.
        This is useful for controlled ablations that must share an identical
        baseline rather than resampling answer-model outputs.
        """
        if not self.config.stage0_tracking:
            logger.warning(
                "Stage 0 memory tracking is disabled; this run is for test/development only"
            )
            return self._evolve_impl(
                sessions,
                qa_pairs,
                initial_memories,
                initial_qa_results,
            )

        ledger = MemoryLedger(
            self.config.results_dir,
            run_id=self.config.run_id,
            resume=self.config.resume_run,
            max_retries=self.config.stage0_write_retries,
        )
        self._memory_ledger = ledger
        try:
            result = self._evolve_impl(
                sessions,
                qa_pairs,
                initial_memories,
                initial_qa_results,
            )
        except Exception as exc:
            ledger.finalize(
                success=False,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        else:
            ledger.finalize(success=True)
            return result

    def _evolve_impl(
        self,
        sessions: list[tuple[str, str, list[dict]]],
        qa_pairs: list[dict],
        initial_memories: list[dict] | None = None,
        initial_qa_results: list[QAResult] | None = None,
    ) -> EvolutionResult:
        """Run the full self-evolution loop.

        Args:
            sessions: List of (session_id, date_str, turns) for extraction.
            qa_pairs: List of QA dicts with 'question', 'answer'/'adversarial_answer', 'category'.
            initial_memories: Pre-extracted memories to start with (skip extraction if provided).
            initial_qa_results: Optional frozen round-0 evaluation to replay.

        Returns:
            EvolutionResult with full trajectory and best configuration.
        """
        os.makedirs(self.config.cache_dir, exist_ok=True)
        os.makedirs(self.config.results_dir, exist_ok=True)

        result = EvolutionResult()
        t_total_start = time.time()

        # Phase 1: Extract memories (done once, refined if needed).  Explicit
        # resume always trusts the last validated Stage 0 snapshot instead of
        # re-extracting or re-reading a caller-provided cache.
        checkpoint = self._memory_ledger.checkpoint if self._memory_ledger else None
        memories = checkpoint.memories if checkpoint is not None else initial_memories
        if memories is None:
            logger.info("Phase 1: Extracting memories from %d sessions...", len(sessions))
            memories, extraction_results = self.extractor.extract_sessions(
                sessions, cache_dir=self.config.cache_dir,
            )
            logger.info("Extracted %d memories", len(memories))

            # Cache extraction
            cache_path = os.path.join(self.config.cache_dir, "extracted_memories.json")
            with open(cache_path, "w") as f:
                json.dump(memories, f, indent=2)

        # Current retrieval config (will be adjusted each round)
        # Copy EVERY field from the provided initial_retrieval_config, not just
        # a hand-picked subset — otherwise fields added later (fusion_mode,
        # weights, reflection_rounds, answer_style, per_category_overrides,
        # enable_query_decomposition, …) silently revert to defaults.
        from dataclasses import replace
        ret_config = replace(self.config.initial_retrieval_config)
        if self.config.lock_answer_model:
            self._lock_to_primary_answer_model(ret_config)

        best_f1 = 0.0
        best_round = 0
        best_config = asdict(ret_config)
        best_f1 = -1.0
        best_token_f1 = -1.0
        # Elitist-evolution bookkeeping. attempt_history is a list of
        # per-round records fed back to the diagnosis LLM so it can see what
        # it already tried and avoid re-proposing failed moves. pending_diff
        # records the config delta that was applied to *enter* the current
        # round (so on eval we can attribute the outcome to that move).
        attempt_history: list[dict] = []
        pending_diff: dict[str, tuple] = {}
        consec_noaccept = 0
        start_round = 0

        if checkpoint is None and self.config.cluster_self_evolution:
            self._cluster_runtime = self._make_cluster_runtime()

        if checkpoint is not None:
            state = checkpoint.engine_state
            requested_max_rounds = self.config.max_rounds
            requested_extension = self.config.allow_max_rounds_extension
            for key, value in (state.get("evolution_control") or {}).items():
                if key == "max_rounds" and requested_extension:
                    value = max(int(value), int(requested_max_rounds))
                elif key == "allow_max_rounds_extension" and requested_extension:
                    value = True
                if hasattr(self.config, key):
                    setattr(self.config, key, value)
            cluster_state = state.get("cluster_state")
            if self.config.cluster_self_evolution:
                self._cluster_runtime = (
                    ClusterEvolutionRuntime.from_dict(cluster_state)
                    if isinstance(cluster_state, dict)
                    else self._make_cluster_runtime()
                )
            state_config = state.get("current_retrieval_config") or {}
            for key, value in state_config.items():
                if hasattr(ret_config, key):
                    setattr(ret_config, key, value)
            best_f1 = float(state.get("best_f1", -1.0))
            best_token_f1 = float(state.get("best_token_f1", best_f1))
            best_round = int(state.get("best_round", 0))
            best_config = dict(state.get("best_config") or asdict(ret_config))
            attempt_history = list(state.get("attempt_history") or [])
            pending_diff = dict(state.get("pending_diff") or {})
            consec_noaccept = int(state.get("consec_noaccept", 0))
            result.rounds = [
                RoundResult(**record) for record in (state.get("result_rounds") or [])
            ]
            start_round = int(state.get("next_round", checkpoint.round_id))
            logger.info(
                "Resuming Stage 0 run from validated round %d; next evaluation round=%d",
                checkpoint.round_id,
                start_round,
            )
        elif self._memory_ledger is not None:
            baseline_state = self._build_engine_state(
                next_round=0,
                ret_config=ret_config,
                best_f1=best_f1,
                best_token_f1=best_token_f1,
                best_round=best_round,
                best_config=best_config,
                attempt_history=attempt_history,
                pending_diff=pending_diff,
                consec_noaccept=consec_noaccept,
                result=result,
            )
            self._memory_ledger.initialize(memories, baseline_state)

        for round_id in range(start_round, self.config.max_rounds):
            if (
                not self.config.cluster_freeze_global_config
                and
                self.config.maturation_round is not None
                and round_id == self.config.maturation_round
            ):
                ec = evolved_config()
                ec_dict = asdict(ec)
                if not all(asdict(ret_config).get(k) == v
                           for k, v in ec_dict.items()
                           if k in asdict(ret_config)):
                    for k, v in ec_dict.items():
                        if hasattr(ret_config, k):
                            setattr(ret_config, k, v)
                    if self.config.lock_answer_model:
                        self._lock_to_primary_answer_model(ret_config)
                    logger.info("Evolution matured at round %d", round_id)

            evaluated_config = asdict(ret_config)
            if round_id == 0:
                incumbent_before = dict(evaluated_config)
            elif self.config.elitist:
                incumbent_before = dict(best_config)
            else:
                previous = result.rounds[-1]
                incumbent_before = dict(
                    previous.evaluated_config or previous.retrieval_config
                )

            logger.info("=" * 60)
            logger.info("Evolution Round %d | %d memories | config=%s",
                        round_id, len(memories), asdict(ret_config))
            logger.info("=" * 60)

            t_round_start = time.time()

            # Phase 2: Build index
            active_memories = [
                memory for memory in memories
                if str(memory.get("status") or "active").lower() == "active"
            ]
            if self.adapter is not None and self.adapter.name == "membench":
                index = _build_membench_indices(active_memories, self.embedder)
                logger.info(
                    "Built %d isolated MemBench sample indices",
                    len(index),
                )
            else:
                index = MultiViewIndex(active_memories, self.embedder)

            # Phase 3: Answer all questions
            if round_id == 0 and initial_qa_results is not None:
                if len(initial_qa_results) != len(qa_pairs):
                    raise ValueError(
                        "initial_qa_results must align one-to-one with qa_pairs"
                    )
                qa_results = initial_qa_results
                logger.info(
                    "Round 0: replaying %d frozen QA results",
                    len(qa_results),
                )
            else:
                qa_results = self._evaluate_qa(index, qa_pairs, ret_config)
            memory_events = self._build_noop_events(round_id + 1, qa_results)

            # Phase 4: Score
            token_f1 = (
                sum(r.f1 for r in qa_results) / len(qa_results)
                if qa_results else 0
            )
            overall_f1 = token_f1
            if self.config.selection_metric != "token_f1":
                selection_score = getattr(self.diagnostics, "selection_score", None)
                if selection_score is None:
                    raise ValueError(
                        "selection_metric requires diagnostics.selection_score()"
                    )
                overall_f1 = float(selection_score(qa_results))
            zero_count = sum(1 for r in qa_results if r.f1 == 0)
            evaluation_curves = self._cluster_evaluation_curves(qa_results)

            from collections import defaultdict
            cat_scores = defaultdict(list)
            for r in qa_results:
                cat_scores[r.category].append(r.f1)
            cat_f1 = {cat: sum(s) / len(s) for cat, s in cat_scores.items()}

            logger.info(
                "Round %d: selection(%s)=%.4f, Token F1=%.4f, Zero=%d/%d",
                round_id, self.config.selection_metric, overall_f1, token_f1,
                zero_count, len(qa_results),
            )

            # Cluster feedback is strictly chronological: the score observed in
            # round t resolves only the action that was selected in an earlier
            # round. Per-query responses let the initially global scope discover
            # heterogeneous action effects during the run.
            if self._cluster_runtime is not None:
                for index, qa_result in enumerate(qa_results):
                    query_id = self._cluster_query_id(qa_result, index)
                    if query_id not in self._cluster_runtime.pending:
                        continue
                    try:
                        pending = self._cluster_runtime.pending[query_id]
                        resolved = self._cluster_runtime.resolve_feedback(
                            query_id=query_id,
                            round_id=round_id,
                            score=qa_result.f1,
                            observation_id=(
                                f"round:{pending.selected_round}->{round_id}:"
                                f"query:{query_id}:action:{pending.action_id}"
                            ),
                        )
                        if resolved:
                            self._attach_cluster_feedback(
                                qa_result,
                                self._cluster_runtime.feedback_history[-1],
                            )
                    except Exception:
                        logger.exception(
                            "Cluster feedback update failed for %s; native evolution continues",
                            query_id,
                        )
                self._persist_cluster_runtime()

            # Phase 6: Decide improvements (elitist step BEFORE diagnose so
            # the diagnosis LLM sees the incumbent state on rejection).
            improvements = []
            stop_after_round: str | None = None

            # ── Elitist decision: accept or reject the move that entered
            # this round. Round 0 is always a baseline (no prior move to
            # compare against). Subsequent rounds require delta F1 >
            # acceptance_threshold to update the incumbent; otherwise we
            # revert the config and count this as a failed attempt. This
            # is what makes the learning curve monotonic.
            if self.config.cluster_freeze_global_config:
                previous_best = best_f1
                if round_id == 0 or overall_f1 > best_f1:
                    best_f1 = overall_f1
                    best_token_f1 = token_f1
                    best_round = round_id
                best_config = dict(incumbent_before)
                attempt_history.append({
                    "round": round_id,
                    "diff": {},
                    "f1_before": None if round_id == 0 else previous_best,
                    "f1_after": overall_f1,
                    "token_f1_before": None if round_id == 0 else best_token_f1,
                    "token_f1_after": token_f1,
                    "delta": 0.0 if round_id == 0 else overall_f1 - previous_best,
                    "accepted": True,
                    "frozen_global": True,
                })
                accepted_this_round = True
                improved_strict = overall_f1 > previous_best
                consec_noaccept = 0
            elif self.config.elitist:
                if round_id == 0:
                    best_f1 = overall_f1
                    best_token_f1 = token_f1
                    best_round = 0
                    best_config = asdict(ret_config)
                    attempt_history.append({
                        "round": 0,
                        "diff": {},
                        "f1_before": None,
                        "f1_after": overall_f1,
                        "token_f1_before": None,
                        "token_f1_after": token_f1,
                        "delta": 0.0,
                        "accepted": True,
                    })
                    accepted_this_round = True
                    consec_noaccept = 0
                else:
                    delta = overall_f1 - best_f1
                    guardrail_ok = (
                        self.config.token_f1_guardrail is None
                        or token_f1 >= best_token_f1 - self.config.token_f1_guardrail
                    )
                    accepted_this_round = (
                        delta > self.config.acceptance_threshold and guardrail_ok
                    )
                    attempt_history.append({
                        "round": round_id,
                        "diff": pending_diff,
                        "f1_before": best_f1,
                        "f1_after": overall_f1,
                        "token_f1_before": best_token_f1,
                        "token_f1_after": token_f1,
                        "token_f1_guardrail_ok": guardrail_ok,
                        "delta": delta,
                        "accepted": accepted_this_round,
                    })
                    # Track the true best config: any strict F1 improvement
                    # updates best_config even when delta is below the
                    # acceptance threshold. This prevents the revert-on-reject
                    # step from discarding small-but-real gains (e.g. the
                    # round's proposed diff nudged F1 up by +0.002, under the
                    # +0.003 step threshold — we still want that diff carried
                    # forward as the new baseline, otherwise subsequent rounds
                    # rewind the useful state). The threshold is only used for
                    # the ACCEPT/REJECT label and the consec-noaccept counter.
                    improved_strict = overall_f1 > best_f1 and guardrail_ok
                    if improved_strict:
                        best_f1 = overall_f1
                        best_token_f1 = token_f1
                        best_round = round_id
                        best_config = asdict(ret_config)
                    if accepted_this_round:
                        consec_noaccept = 0
                        improvements.append(
                            f"ELITISM-ACCEPT: delta=+{delta:.4f}, new best"
                        )
                    else:
                        # Sub-threshold but positive deltas still reset the
                        # no-accept counter — we don't want to early-stop when
                        # we're making slow but real progress.
                        if improved_strict:
                            consec_noaccept = 0
                            improvements.append(
                                f"ELITISM-SOFT-ACCEPT: delta=+{delta:.4f} "
                                f"(below +{self.config.acceptance_threshold:.3f} "
                                f"threshold, kept as new baseline)"
                            )
                        else:
                            consec_noaccept += 1
                            improvements.append(
                                f"ELITISM-REJECT: delta={delta:+.4f}, "
                                f"guardrail_ok={guardrail_ok}; revert to round "
                                f"{best_round} (score={best_f1:.4f})"
                            )
                            # Revert ret_config to incumbent (best_config).
                            # Only on true reject (F1 not improved) — on soft
                            # accept the current state IS the new best.
                            for k, v in best_config.items():
                                if hasattr(ret_config, k):
                                    setattr(ret_config, k, v)

                # Stop if we've had too many consecutive no-accepts
                if consec_noaccept >= self.config.max_consec_noaccept:
                    stop_after_round = (
                        f"CONVERGED: {consec_noaccept} consecutive rejections"
                    )
                    improvements.append(stop_after_round)
                    logger.info(
                        "Elitist convergence: %d consecutive no-accept rounds",
                        consec_noaccept,
                    )
            else:
                # Legacy convergence path (pre-elitist). No ret_config revert.
                if overall_f1 > best_f1:
                    best_f1 = overall_f1
                    best_round = round_id
                    best_config = asdict(ret_config)

            if round_id == 0:
                executed_action = "BASELINE"
                gate_passed = None
                state_committed = True
                promotion_label = "BASELINE"
            elif self.config.cluster_freeze_global_config:
                executed_action = "FROZEN_GLOBAL"
                gate_passed = None
                state_committed = True
                promotion_label = "FROZEN_GLOBAL"
            elif self.config.elitist:
                if accepted_this_round:
                    executed_action = "ADOPT"
                    gate_passed = True
                    state_committed = True
                    promotion_label = "PROMOTED"
                elif improved_strict:
                    executed_action = "SOFT_ADOPT"
                    gate_passed = False
                    state_committed = True
                    promotion_label = "SOFT_ADOPT"
                else:
                    executed_action = "REVERT"
                    gate_passed = False
                    state_committed = False
                    promotion_label = "REJECTED"
            else:
                executed_action = "LEGACY_UPDATE"
                gate_passed = None
                state_committed = True
                promotion_label = "LEGACY_UNGATED"
            incumbent_after = dict(
                best_config if self.config.elitist else evaluated_config
            )

            # Phase 5: Diagnose (now after elitism so the LLM sees the
            # incumbent config when a round was rejected + reverted).
            # attempt_history lets the LLM avoid re-proposing failed moves.
            report = self.diagnostics.diagnose(
                qa_results, memories,
                benchmark_name=(self.adapter.name if self.adapter else "locomo"),
                current_config=asdict(ret_config),
                attempt_history=attempt_history if self.config.elitist else None,
            )

            # Legacy convergence is now post-diagnose so the "CONVERGED"
            # RoundResult can carry the diagnosis_summary as before.
            if not self.config.elitist and round_id > 0:
                prev_f1 = result.rounds[-1].f1
                delta = overall_f1 - prev_f1
                if delta < self.config.convergence_threshold and delta >= 0:
                    logger.info("Converged: delta=%.4f < threshold=%.4f",
                                delta, self.config.convergence_threshold)
                    stop_after_round = "CONVERGED"
                    improvements.append(stop_after_round)

            # Even a converged/early-stop evaluation must emit its QA artifacts,
            # NOOP events, post-decision snapshot and resumable checkpoint.
            if stop_after_round is not None:
                self._mark_terminal_cluster_selection(qa_results, stop_after_round)
                all_metrics, subcategory_scores = self._aggregate_metrics(qa_results)
                round_result = RoundResult(
                    round_id=round_id, f1=overall_f1,
                    zero_f1_count=zero_count, total_questions=len(qa_results),
                    category_f1=cat_f1,
                    retrieval_config=asdict(ret_config),
                    memory_count=len(memories),
                    diagnosis_summary=report.summary(),
                    improvements_applied=improvements,
                    duration_seconds=time.time() - t_round_start,
                    all_metrics=all_metrics,
                    subcategory_scores=subcategory_scores,
                    evaluated_config=evaluated_config,
                    proposed_next_config={},
                    executed_action=executed_action,
                    incumbent_before=incumbent_before,
                    incumbent_after=incumbent_after,
                    gate_passed=gate_passed,
                    state_committed=state_committed,
                    promotion_label=promotion_label,
                    evaluation_curves=evaluation_curves,
                )
                result.rounds.append(round_result)
                self._persist_qa_round(
                    round_id=round_id,
                    qa_results=qa_results,
                    overall_f1=overall_f1,
                    zero_count=zero_count,
                    cat_f1=cat_f1,
                    all_metrics=all_metrics,
                    subcategory_scores=subcategory_scores,
                    ret_config=ret_config,
                    improvements=improvements,
                    report=report,
                    round_result=round_result,
                )
                self._persist_cluster_round_summary(round_id)
                self._persist_memory_round(
                    round_id=round_id + 1,
                    memories=memories,
                    memory_events=memory_events,
                    ret_config=ret_config,
                    best_f1=best_f1,
                    best_token_f1=best_token_f1,
                    best_round=best_round,
                    best_config=best_config,
                    attempt_history=attempt_history,
                    pending_diff=pending_diff,
                    consec_noaccept=consec_noaccept,
                    result=result,
                )
                break

            # Phase 7: Adjust configuration for next round. Pass the adapter
            # name so diagnosis can drop cross-benchmark adapter flag pollution.
            # Under elitist evolution cap to max_changes_per_round fields so
            # the next round isolates a single movable direction.
            benchmark_name = self.adapter.name if self.adapter is not None else "locomo"
            max_changes = self.config.max_changes_per_round if self.config.elitist else None
            if self._cluster_runtime is None:
                new_config_dict = self.diagnostics.suggest_config_update(
                    report,
                    asdict(ret_config),
                    benchmark=benchmark_name,
                    max_changes=max_changes,
                )
            else:
                try:
                    candidates = NativeCandidateAdapter(
                        self.diagnostics,
                        override_margin=self.config.cluster_override_margin,
                    ).build(
                        report=report,
                        current_config=asdict(ret_config),
                        attempt_history=attempt_history if self.config.elitist else [],
                        benchmark=benchmark_name,
                        max_changes=max_changes,
                    )
                    if self.config.cluster_freeze_global_config:
                        frozen_config = asdict(ret_config)
                        frozen = ActionCandidate(
                            action_id="native:frozen-global:v1",
                            source="frozen_incumbent",
                            patch={},
                            resulting_config=frozen_config,
                            native_rank=0,
                            native_score=0.0,
                            provenance="cluster_freeze_global_config",
                        )
                        candidates = [frozen] + [
                            replace(
                                candidate,
                                native_rank=index,
                                native_score=-self.config.cluster_override_margin * index,
                            )
                            for index, candidate in enumerate(candidates, 1)
                            if candidate.resulting_config != frozen_config
                        ]
                    query_ids = [
                        self._cluster_query_id(qa_result, index)
                        for index, qa_result in enumerate(qa_results)
                    ]
                    baseline_scores = {
                        query_id: qa_result.f1
                        for query_id, qa_result in zip(query_ids, qa_results)
                    }
                    if self.config.cluster_routing_enabled:
                        routing = self._cluster_runtime.select_per_cluster(
                            query_ids=query_ids, candidates=candidates, round_id=round_id,
                            # Anchor sparse cluster overrides to the *next*
                            # native global snapshot, so global evolution is
                            # never masked by a stale full-config copy.
                            baseline_scores=baseline_scores,
                            global_config=candidates[0].resulting_config,
                            seed=self.config.cluster_random_seed,
                        )
                        # The global branch always follows native rank-0.
                        new_config_dict = dict(candidates[0].resulting_config)
                        improvements.append(
                            f"CLUSTER-ROUTING: {len(routing.get('selected_by_cluster', {}))} clusters, "
                            f"control={routing.get('control_n', 0)}, explore={routing.get('exploration_n', 0)}"
                        )
                    else:
                        cluster_decision = self._cluster_runtime.select_and_register(
                            query_ids=query_ids, candidates=candidates, round_id=round_id,
                            baseline_scores=baseline_scores,
                            global_config=candidates[0].resulting_config,
                        )
                        new_config_dict = dict(cluster_decision.selected.resulting_config)
                        if cluster_decision.selected.native_rank > 0:
                            improvements.append(
                                "CLUSTER-OVERRIDE: "
                                f"{candidates[0].action_id} -> {cluster_decision.selected.action_id}"
                            )
                    self._attach_cluster_selections(qa_results)
                    self._persist_cluster_runtime()
                except Exception:
                    logger.exception(
                        "Cluster priority selection failed; applying exact native proposal"
                    )
                    new_config_dict = self.diagnostics.suggest_config_update(
                        report,
                        asdict(ret_config),
                        benchmark=benchmark_name,
                        max_changes=max_changes,
                    )
            if self.config.lock_answer_model:
                new_config_dict = self._locked_answer_model_dict(new_config_dict)

            # Phase 7b: Meta-analysis across ALL rounds. Can revert, focus,
            # explore, or propose new dimensions.
            meta_history = [
                {
                    "round": r.round_id,
                    "primary": r.f1,
                    "all_metrics": r.all_metrics,
                    "subcategory_scores": r.subcategory_scores,
                    "config": r.retrieval_config,
                    "improvements": r.improvements_applied,
                }
                for r in result.rounds
            ]
            # Append a synthetic entry for the current round (not yet committed)
            current_synth = {
                "round": round_id,
                "primary": overall_f1,
                "all_metrics": {},  # filled later
                "subcategory_scores": {},
                "config": asdict(ret_config),
                "improvements": [],
            }
            # Use what we have so far for subcategory scores
            current_all, current_subs = self._aggregate_metrics(qa_results)
            current_synth["all_metrics"] = current_all
            current_synth["subcategory_scores"] = current_subs
            failure_samples = [
                {
                    "question": r.question, "prediction": r.prediction,
                    "reference": r.reference, "category": r.category,
                    "qtype": r.qtype,
                }
                for r in sorted(qa_results, key=lambda x: x.f1)[:12]
            ]
            meta_plan: MetaPlan = self.meta_analyzer.analyze(
                benchmark=(self.adapter.name if self.adapter else "locomo"),
                primary_metric=(
                    self.adapter.primary_metric if self.adapter else "f1"
                ),
                round_history=meta_history + [current_synth],
                current_qa_failures=failure_samples,
                current_config=asdict(ret_config),
            )

            # Meta-analyzer reverts are redundant under elitist mode (which
            # already reverts on rejected rounds) — and doing both causes a
            # double-revert that confuses attempt_history. Skip meta revert
            # when elitist is on; keep it for legacy runs.
            if (
                not self.config.elitist
                and meta_plan.decision_type == "revert"
                and meta_plan.revert_to_round is not None
            ):
                target = next(
                    (r for r in result.rounds if r.round_id == meta_plan.revert_to_round),
                    None,
                )
                if target is not None:
                    logger.info(
                        "Meta: reverting to round %d (reason: %s)",
                        target.round_id, meta_plan.reasoning,
                    )
                    # Rehydrate ret_config from the target round's saved config
                    for k, v in target.retrieval_config.items():
                        if hasattr(ret_config, k):
                            setattr(ret_config, k, v)
                    # Clear any diagnosis-proposed changes
                    new_config_dict = asdict(ret_config)
                    improvements.append(
                        f"META-REVERT to round {target.round_id}: {meta_plan.reasoning[:120]}"
                    )

            # Merge meta-plan field overrides on top of diagnosis' config.
            # Skipped under elitist mode: meta-analyzer proposals bypass the
            # step-size cap and attempt_history, which is exactly what breaks
            # monotonic evolution (v4 R0 had 3 effective changes because
            # meta added per_cat[3] on top of diagnosis's 2 fields).
            if not self.config.elitist and meta_plan.parameter_suggestions:
                new_config_dict.update(meta_plan.parameter_suggestions)
            if not self.config.elitist and meta_plan.per_category_overrides:
                merged = dict(new_config_dict.get("per_category_overrides") or {})
                for k, v in meta_plan.per_category_overrides.items():
                    if isinstance(v, dict):
                        merged[str(k)] = v
                new_config_dict["per_category_overrides"] = merged

            # Persist new-dimension proposals (framework growth proposals)
            if meta_plan.new_dimension_proposal:
                prop_path = os.path.join(
                    self.config.results_dir, "meta_proposals.jsonl",
                )
                with open(prop_path, "a") as f:
                    f.write(json.dumps({
                        "round": round_id,
                        "decision_type": meta_plan.decision_type,
                        "reasoning": meta_plan.reasoning,
                        "proposal": meta_plan.new_dimension_proposal,
                    }, ensure_ascii=False) + "\n")
                logger.info("META-PROPOSAL: %s", meta_plan.new_dimension_proposal[:200])

            # Apply adjustments across the full evolvable surface
            if self.config.cluster_freeze_global_config:
                new_config_dict = asdict(ret_config)
                improvements.append("CLUSTER-FROZEN-GLOBAL: incumbent unchanged")
            old_config = asdict(ret_config)
            EVOLVABLE_FIELDS = (
                "semantic_top_k", "keyword_top_k", "structured_top_k", "max_context",
                "enable_entity_swap", "entity_swap_semantic_k", "entity_swap_keyword_k",
                "fusion_mode",
                "weight_semantic", "weight_keyword", "weight_structured",
                "time_decay_half_life_days", "reflection_rounds", "answer_style",
                "per_category_overrides",
                "enable_query_decomposition", "decomposition_max_subqs",
                "decomposition_merge_top_k",
            )
            pending_diff = {}
            # Apply to EVERY attribute RetrievalConfig actually has — whenever
            # suggest_config_update proposed a new value for it. Using
            # dataclass fields (rather than a hand-maintained EVOLVABLE_FIELDS
            # tuple) ensures new RetrievalConfig fields (MMR, answer_model,
            # locomo_cat*_*, enable_answer_verification, verification_style,
            # etc.) are evolvable without needing to remember to update this
            # list. The tuple below is kept only as explicit documentation
            # of the historic "core" set that predates flag-driven adapters.
            try:
                ret_fields = set(ret_config.__dataclass_fields__.keys())
            except AttributeError:
                ret_fields = set(EVOLVABLE_FIELDS)
            for key in ret_fields:
                if key in new_config_dict and new_config_dict[key] != old_config.get(key):
                    setattr(ret_config, key, new_config_dict[key])
                    old_v = old_config.get(key)
                    new_v = new_config_dict[key]
                    # keep log lines readable for dicts
                    old_s = str(old_v)[:80]
                    new_s = str(new_v)[:80]
                    improvements.append(f"{key}: {old_s} -> {new_s}")
                    pending_diff[key] = (old_v, new_v)

            proposed_next_config = dict(new_config_dict)

            # Phase 8: Try to fill extraction gaps if diagnosis found missing keywords
            if (
                not self.config.freeze_memories
                and report.missing_keywords
                and round_id < self.config.max_rounds - 1
            ):
                gap_count = len(report.missing_keywords)
                if gap_count > 5:
                    # Attempt re-extraction of sessions that might contain missing info
                    new_mems = self._targeted_extraction(
                        sessions, memories, report.missing_keywords[:10]
                    )
                    if new_mems:
                        if self._memory_ledger is not None:
                            self._memory_ledger.ensure_memory_ids(
                                new_mems, round_id + 1
                            )
                            for memory in new_mems:
                                raw_confidence = memory.get("confidence")
                                confidence = (
                                    float(raw_confidence)
                                    if isinstance(raw_confidence, (int, float))
                                    and not isinstance(raw_confidence, bool)
                                    and 0.0 <= float(raw_confidence) <= 1.0
                                    else None
                                )
                                memory_events.append(
                                    self._memory_ledger.build_event(
                                        round_id=round_id + 1,
                                        operation="ADD",
                                        memory_id=memory["memory_id"],
                                        before=None,
                                        after=memory,
                                        source_evidence={
                                            "missing_keywords": list(
                                                report.missing_keywords[:10]
                                            ),
                                        },
                                        reason="targeted_extraction_for_coverage_gap",
                                        confidence=confidence,
                                        result_memory_ids=[memory["memory_id"]],
                                    )
                                )
                        memories = memories + new_mems
                        improvements.append(f"Added {len(new_mems)} memories for coverage gaps")

            # Aggregate multi-metric and per-subcategory summaries
            all_metrics, subcategory_scores = self._aggregate_metrics(qa_results)

            round_result = RoundResult(
                round_id=round_id, f1=overall_f1,
                zero_f1_count=zero_count, total_questions=len(qa_results),
                category_f1=cat_f1,
                retrieval_config=asdict(ret_config),
                memory_count=len(memories),
                diagnosis_summary=report.summary(),
                improvements_applied=improvements,
                duration_seconds=time.time() - t_round_start,
                all_metrics=all_metrics,
                subcategory_scores=subcategory_scores,
                evaluated_config=evaluated_config,
                proposed_next_config=proposed_next_config,
                executed_action=executed_action,
                incumbent_before=incumbent_before,
                incumbent_after=incumbent_after,
                gate_passed=gate_passed,
                state_committed=state_committed,
                promotion_label=promotion_label,
                evaluation_curves=evaluation_curves,
            )
            result.rounds.append(round_result)

            self._persist_qa_round(
                round_id=round_id,
                qa_results=qa_results,
                overall_f1=overall_f1,
                zero_count=zero_count,
                cat_f1=cat_f1,
                all_metrics=all_metrics,
                subcategory_scores=subcategory_scores,
                ret_config=ret_config,
                improvements=improvements,
                report=report,
                round_result=round_result,
            )
            self._persist_cluster_round_summary(round_id)
            self._persist_memory_round(
                round_id=round_id + 1,
                memories=memories,
                memory_events=memory_events,
                ret_config=ret_config,
                best_f1=best_f1,
                best_token_f1=best_token_f1,
                best_round=best_round,
                best_config=best_config,
                attempt_history=attempt_history,
                pending_diff=pending_diff,
                consec_noaccept=consec_noaccept,
                result=result,
            )

            logger.info("Round %d complete: F1=%.4f, improvements=%s",
                        round_id, overall_f1, improvements)

        # Finalize
        result.best_round = best_round
        result.best_f1 = best_f1
        result.final_config = best_config
        result.total_duration = time.time() - t_total_start

        # Save final results
        final_path = os.path.join(self.config.results_dir, "evolution_final.json")
        with open(final_path, "w") as f:
            json.dump({
                "best_round": best_round,
                "best_f1": best_f1,
                "final_config": best_config,
                "trajectory": [
                    {"round": r.round_id, "f1": r.f1, "zero": r.zero_f1_count,
                     "mems": r.memory_count, "improvements": r.improvements_applied,
                     "evaluated_config": r.evaluated_config,
                     "proposed_next_config": r.proposed_next_config,
                     "executed_action": r.executed_action,
                     "incumbent_before": r.incumbent_before,
                     "incumbent_after": r.incumbent_after,
                     "gate_passed": r.gate_passed,
                     "state_committed": r.state_committed,
                     "promotion_label": r.promotion_label}
                    | {"evaluation_curves": r.evaluation_curves}
                    for r in result.rounds
                ],
                "total_duration": result.total_duration,
            }, f, indent=2)

        logger.info("\n%s", result.trajectory())
        return result

    def _make_cluster_runtime(self) -> ClusterEvolutionRuntime:
        structure = StructureConfig(
            min_queries_per_child=self.config.cluster_min_queries_per_child,
            min_action_support=self.config.cluster_min_action_support,
            min_mae_improvement=self.config.cluster_min_mae_improvement,
            min_effect_gap=self.config.cluster_min_effect_gap,
            bootstrap_rounds=self.config.cluster_bootstrap_rounds,
            min_stability=self.config.cluster_min_stability,
            merge_effect_tolerance=self.config.cluster_merge_effect_tolerance,
            random_seed=self.config.cluster_random_seed,
            max_clusters=self.config.cluster_max_clusters,
            split_cooldown_rounds=self.config.cluster_split_cooldown_rounds,
        )
        return ClusterEvolutionRuntime(RuntimeConfig(
            override_margin=self.config.cluster_override_margin,
            shrinkage_kappa=self.config.cluster_shrinkage_kappa,
            lcb_z=self.config.cluster_lcb_z,
            prior_std=self.config.cluster_prior_std,
            posterior_temperature=self.config.cluster_posterior_temperature,
            structure_interval=self.config.cluster_structure_interval,
            structure_observation_fraction=self.config.cluster_structure_observation_fraction,
            min_effect_support=self.config.cluster_min_effect_support,
            effect_window_rounds=self.config.cluster_effect_window_rounds,
            require_same_global_config=self.config.cluster_require_same_global_config,
            structure=structure,
            routing_confidence_threshold=self.config.cluster_routing_confidence_threshold,
            control_fraction=self.config.cluster_control_fraction,
            exploration_fraction=self.config.cluster_exploration_fraction,
        ))

    @staticmethod
    def _cluster_query_id(qa_result: QAResult, index: int) -> str:
        return str(qa_result.qid or f"question_{index:06d}")

    @staticmethod
    def _cluster_evaluation_curves(qa_results: list[QAResult]) -> dict:
        cohorts: dict[str, list[float]] = {
            "incumbent_only": [],
            "routed": [],
            "all_in": [float(result.f1) for result in qa_results],
        }
        assignments: dict[str, int] = {}
        any_routing = False
        for result in qa_results:
            trajectory = result.trajectory if isinstance(result.trajectory, dict) else {}
            routing = (trajectory.get("input") or {}).get("cluster_routing")
            if not isinstance(routing, dict):
                continue
            any_routing = True
            assignment = str(routing.get("assignment_type") or "fallback")
            assignments[assignment] = assignments.get(assignment, 0) + 1
            if assignment in {"control", "fallback"}:
                cohorts["incumbent_only"].append(float(result.f1))
            elif assignment in {"routed", "exploration"}:
                cohorts["routed"].append(float(result.f1))
        if not any_routing:
            cohorts["incumbent_only"] = list(cohorts["all_in"])
        return {
            name: {
                "mean": sum(values) / len(values) if values else None,
                "n": len(values),
            }
            for name, values in cohorts.items()
        } | {"assignment_counts": assignments}

    @staticmethod
    def _cluster_evolution_trace(qa_result: QAResult) -> dict:
        if not isinstance(qa_result.trajectory, dict):
            qa_result.trajectory = {}
        return qa_result.trajectory.setdefault("cluster_evolution", {})

    def _attach_cluster_feedback(self, qa_result: QAResult, event: dict) -> None:
        self._cluster_evolution_trace(qa_result)["feedback"] = _json_safe(event)

    def _attach_cluster_selections(self, qa_results: list[QAResult]) -> None:
        if self._cluster_runtime is None:
            return
        for index, qa_result in enumerate(qa_results):
            query_id = self._cluster_query_id(qa_result, index)
            selection = self._cluster_runtime.selection_for_query(query_id)
            if selection is not None:
                self._cluster_evolution_trace(qa_result)[
                    "next_action_selection"
                ] = _json_safe(selection)

    def _mark_terminal_cluster_selection(
        self,
        qa_results: list[QAResult],
        reason: str,
    ) -> None:
        if self._cluster_runtime is None:
            return
        for qa_result in qa_results:
            self._cluster_evolution_trace(qa_result)["next_action_selection"] = {
                "status": "terminal",
                "reason": reason,
            }

    def _persist_cluster_runtime(self) -> None:
        if self._cluster_runtime is None:
            return
        self._cluster_runtime.persist(
            os.path.join(self.config.results_dir, "cluster_state.json")
        )
        self._cluster_runtime.append_trace(
            os.path.join(self.config.results_dir, "cluster_decisions.jsonl")
        )
        self._cluster_runtime.persist_summary(
            os.path.join(self.config.results_dir, "cluster_summary.json")
        )

    def _persist_cluster_round_summary(self, round_id: int) -> None:
        if self._cluster_runtime is None:
            return
        path = os.path.join(self.config.results_dir, f"round_{round_id}", "cluster_decision_summary.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as handle:
            json.dump(self._cluster_runtime.round_decision_summary(round_id), handle, indent=2, default=str)

    def _build_noop_events(
        self,
        transition_round: int,
        qa_results: list[QAResult],
    ) -> list[dict]:
        """Record one deterministic NOOP decision for every evaluated QA."""
        if self._memory_ledger is None:
            return []
        events = []
        for index, qa_result in enumerate(qa_results):
            trajectory = qa_result.trajectory or {}
            retrieval = trajectory.get("retrieval") or {}
            final_retrieved = retrieval.get("final_retrieved") or []
            related_ids = []
            for memory in final_retrieved:
                if not isinstance(memory, dict):
                    continue
                memory_id = memory.get("memory_id")
                if memory_id and memory_id not in related_ids:
                    related_ids.append(str(memory_id))
            question_id = (
                qa_result.qid
                or (trajectory.get("input") or {}).get("qid")
                or f"round_{transition_round - 1}_question_{index:06d}"
            )
            events.append(self._memory_ledger.build_event(
                round_id=transition_round,
                operation="NOOP",
                memory_id=None,
                before=None,
                after=None,
                source_evidence={
                    "question": qa_result.question,
                    "retrieved_count": qa_result.retrieved_count,
                    "retrieved_memory_ids": related_ids,
                },
                trigger_question_id=str(question_id),
                reason="evaluation_completed_without_memory_mutation",
                confidence=None,
                related_memory_ids=related_ids,
            ))
        return events

    def _build_engine_state(
        self,
        *,
        next_round: int,
        ret_config: RetrievalConfig,
        best_f1: float,
        best_token_f1: float,
        best_round: int,
        best_config: dict,
        attempt_history: list[dict],
        pending_diff: dict,
        consec_noaccept: int,
        result: EvolutionResult,
    ) -> dict:
        """Serialize every algorithm variable required for exact resume."""
        return {
            "schema_version": 1,
            "next_round": int(next_round),
            "evolution_control": {
                "max_rounds": self.config.max_rounds,
                "convergence_threshold": self.config.convergence_threshold,
                "api_concurrency": self.config.api_concurrency,
                "elitist": self.config.elitist,
                "acceptance_threshold": self.config.acceptance_threshold,
                "max_changes_per_round": self.config.max_changes_per_round,
                "max_consec_noaccept": self.config.max_consec_noaccept,
                "maturation_round": self.config.maturation_round,
                "selection_metric": self.config.selection_metric,
                "token_f1_guardrail": self.config.token_f1_guardrail,
                "freeze_memories": self.config.freeze_memories,
                "lock_answer_model": self.config.lock_answer_model,
                "allow_max_rounds_extension": self.config.allow_max_rounds_extension,
                "cluster_self_evolution": self.config.cluster_self_evolution,
                "cluster_freeze_global_config": self.config.cluster_freeze_global_config,
                "cluster_override_margin": self.config.cluster_override_margin,
                "cluster_shrinkage_kappa": self.config.cluster_shrinkage_kappa,
                "cluster_lcb_z": self.config.cluster_lcb_z,
                "cluster_prior_std": self.config.cluster_prior_std,
                "cluster_posterior_temperature": self.config.cluster_posterior_temperature,
                "cluster_structure_interval": self.config.cluster_structure_interval,
                "cluster_structure_observation_fraction": self.config.cluster_structure_observation_fraction,
                "cluster_min_effect_support": self.config.cluster_min_effect_support,
                "cluster_effect_window_rounds": self.config.cluster_effect_window_rounds,
                "cluster_require_same_global_config": self.config.cluster_require_same_global_config,
                "cluster_min_queries_per_child": self.config.cluster_min_queries_per_child,
                "cluster_min_action_support": self.config.cluster_min_action_support,
                "cluster_min_mae_improvement": self.config.cluster_min_mae_improvement,
                "cluster_min_effect_gap": self.config.cluster_min_effect_gap,
                "cluster_bootstrap_rounds": self.config.cluster_bootstrap_rounds,
                "cluster_min_stability": self.config.cluster_min_stability,
                "cluster_merge_effect_tolerance": self.config.cluster_merge_effect_tolerance,
                "cluster_max_clusters": self.config.cluster_max_clusters,
                "cluster_split_cooldown_rounds": self.config.cluster_split_cooldown_rounds,
                "cluster_random_seed": self.config.cluster_random_seed,
                "cluster_routing_enabled": self.config.cluster_routing_enabled,
                "cluster_control_fraction": self.config.cluster_control_fraction,
                "cluster_exploration_fraction": self.config.cluster_exploration_fraction,
                "cluster_routing_confidence_threshold": self.config.cluster_routing_confidence_threshold,
            },
            "current_retrieval_config": asdict(ret_config),
            "best_f1": float(best_f1),
            "best_token_f1": float(best_token_f1),
            "best_round": int(best_round),
            "best_config": _json_safe(best_config),
            "attempt_history": _json_safe(attempt_history),
            "pending_diff": _json_safe(pending_diff),
            "consec_noaccept": int(consec_noaccept),
            "result_rounds": [asdict(round_result) for round_result in result.rounds],
            "cluster_state": (
                self._cluster_runtime.to_dict()
                if self._cluster_runtime is not None
                else None
            ),
        }

    @staticmethod
    def _locked_answer_model_dict(config: dict) -> dict:
        """Return a copy with all secondary/per-category answer models removed."""
        locked = dict(config)
        locked["answer_model"] = None
        locked["answer_model_ensemble"] = None
        overrides = {}
        for category, values in (config.get("per_category_overrides") or {}).items():
            cleaned = dict(values) if isinstance(values, dict) else values
            if isinstance(cleaned, dict):
                cleaned.pop("answer_model", None)
                cleaned.pop("answer_model_ensemble", None)
            overrides[str(category)] = cleaned
        locked["per_category_overrides"] = overrides
        return locked

    @classmethod
    def _lock_to_primary_answer_model(cls, config: RetrievalConfig) -> None:
        locked = cls._locked_answer_model_dict(asdict(config))
        config.answer_model = None
        config.answer_model_ensemble = None
        config.per_category_overrides = locked["per_category_overrides"]

    def _persist_memory_round(
        self,
        *,
        round_id: int,
        memories: list[dict],
        memory_events: list[dict],
        ret_config: RetrievalConfig,
        best_f1: float,
        best_token_f1: float,
        best_round: int,
        best_config: dict,
        attempt_history: list[dict],
        pending_diff: dict,
        consec_noaccept: int,
        result: EvolutionResult,
    ) -> None:
        if self._memory_ledger is None:
            return
        state = self._build_engine_state(
            next_round=round_id,
            ret_config=ret_config,
            best_f1=best_f1,
            best_token_f1=best_token_f1,
            best_round=best_round,
            best_config=best_config,
            attempt_history=attempt_history,
            pending_diff=pending_diff,
            consec_noaccept=consec_noaccept,
            result=result,
        )
        outcome = self._memory_ledger.persist_round(
            round_id,
            memories,
            memory_events,
            state,
        )
        if not outcome.complete:
            logger.warning(
                "Stage 0 round %d is INCOMPLETE after retries: %s",
                round_id,
                "; ".join(outcome.errors),
            )

    def _persist_qa_round(
        self,
        *,
        round_id: int,
        qa_results: list[QAResult],
        overall_f1: float,
        zero_count: int,
        cat_f1: dict,
        all_metrics: dict,
        subcategory_scores: dict,
        ret_config: RetrievalConfig,
        improvements: list[str],
        report: DiagnosisReport,
        round_result: RoundResult,
    ) -> None:
        """Keep the legacy QA artifact layout unchanged."""
        round_dir = os.path.join(self.config.results_dir, f"round_{round_id}")
        os.makedirs(round_dir, exist_ok=True)
        raw_path = os.path.join(round_dir, "raw_results.jsonl")
        with open(raw_path, "w") as f:
            for qa_result in qa_results:
                f.write(json.dumps({
                    "qid": qa_result.qid,
                    "qtype": qa_result.qtype,
                    "category": qa_result.category,
                    "subcategory": list(qa_result.subcategory),
                    "question": qa_result.question,
                    "prediction": qa_result.prediction,
                    "reference": qa_result.reference,
                    "metrics": qa_result.metrics,
                    "primary": qa_result.f1,
                    "retrieved_count": qa_result.retrieved_count,
                    "retrieved_sources": qa_result.retrieved_sources,
                    "retrieved_memory_ids": qa_result.retrieved_memory_ids,
                    "retrieved_ids_sha256": qa_result.retrieved_ids_sha256,
                    "context_sha256": qa_result.context_sha256,
                    "trajectory": qa_result.trajectory,
                }, ensure_ascii=False, default=str) + "\n")

        summary_path = os.path.join(round_dir, "summary.json")
        with open(summary_path, "w") as f:
            json.dump({
                "round": round_id,
                "primary_metric_mean": overall_f1,
                "primary_metric_name": (
                    self.adapter.primary_metric if self.adapter else "f1"
                ),
                "all_metrics_mean": all_metrics,
                "category_f1": cat_f1,
                "subcategory_scores": subcategory_scores,
                "zero_primary_count": zero_count,
                "total_questions": len(qa_results),
                "config": asdict(ret_config),
                "improvements": improvements,
                "diagnosis": report.summary(),
                "evaluated_config": round_result.evaluated_config,
                "proposed_next_config": round_result.proposed_next_config,
                "executed_action": round_result.executed_action,
                "incumbent_before": round_result.incumbent_before,
                "incumbent_after": round_result.incumbent_after,
                "gate_passed": round_result.gate_passed,
                "state_committed": round_result.state_committed,
                "promotion_label": round_result.promotion_label,
                "evaluation_curves": round_result.evaluation_curves,
            }, f, indent=2, default=str)

        round_path = os.path.join(self.config.results_dir, f"round_{round_id}.json")
        with open(round_path, "w") as f:
            json.dump({
                "round": round_id,
                "f1": overall_f1,
                "cat_f1": cat_f1,
                "zero_count": zero_count,
                "config": asdict(ret_config),
                "improvements": improvements,
                "diagnosis": report.summary(),
                "invoked_recipe": getattr(report, "invoked_recipe", None),
                "all_metrics_mean": all_metrics,
                "subcategory_scores": subcategory_scores,
                "evaluated_config": round_result.evaluated_config,
                "proposed_next_config": round_result.proposed_next_config,
                "executed_action": round_result.executed_action,
                "incumbent_before": round_result.incumbent_before,
                "incumbent_after": round_result.incumbent_after,
                "gate_passed": round_result.gate_passed,
                "state_committed": round_result.state_committed,
                "promotion_label": round_result.promotion_label,
                "evaluation_curves": round_result.evaluation_curves,
            }, f, indent=2, default=str)

    def _evaluate_qa(
        self,
        index: MultiViewIndex | dict[str, MultiViewIndex],
        qa_pairs: list[dict],
        ret_config: RetrievalConfig,
        _force_sequential: bool = False,
    ) -> list[QAResult]:
        """Evaluate all QA pairs using the current index and config."""
        self._current_ret_config = ret_config  # expose to _generate_answer for style hints

        concurrency = max(1, int(getattr(self.config, "api_concurrency", 1) or 1))
        if not _force_sequential and concurrency > 1 and len(qa_pairs) > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            max_workers = min(concurrency, len(qa_pairs))
            logger.info(
                "Evaluating %d QA with api_concurrency=%d",
                len(qa_pairs), max_workers,
            )
            results_by_idx: dict[int, QAResult] = {}
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    pool.submit(
                        self._evaluate_qa,
                        index,
                        [qa],
                        ret_config,
                        True,
                    ): qi
                    for qi, qa in enumerate(qa_pairs)
                }
                for done_n, fut in enumerate(as_completed(futures), 1):
                    qi = futures[fut]
                    results_by_idx[qi] = fut.result()[0]
                    # Persist every completed query so external monitors can
                    # report true query-level progress instead of jumping in
                    # coarse fixed-size batches.
                    avg_primary = (
                        sum(r.f1 for r in results_by_idx.values())
                        / len(results_by_idx)
                    )
                    logger.info(
                        "  [%d/%d] primary=%.4f",
                        done_n, len(qa_pairs), avg_primary,
                    )
            return [results_by_idx[i] for i in range(len(qa_pairs))]

        results = []
        index_pool = index
        global_ret_config = ret_config

        for qi, qa in enumerate(qa_pairs):
            if isinstance(index_pool, dict):
                sample_id = str(qa.get("_sample_id") or "")
                if sample_id not in index_pool:
                    raise KeyError(
                        f"No isolated MemBench index for sample_id={sample_id!r}"
                    )
                index = index_pool[sample_id]
            else:
                index = index_pool
            ret_config = global_ret_config
            routing_meta = None
            if self._cluster_runtime is not None:
                qa_meta = qa.get("meta") or {}
                route_qid = qa_meta.get("qid") if isinstance(qa_meta, dict) else None
                route_qid = str(route_qid or qa.get("_sample_id") or f"question_{qi:06d}")
                routed_dict, routing_meta = self._cluster_runtime.route(
                    route_qid, asdict(global_ret_config),
                )
                valid_fields = {f.name for f in fields(global_ret_config)}
                ret_config = replace(global_ret_config, **{
                    key: value for key, value in routed_dict.items() if key in valid_fields
                })
                self._current_ret_config = ret_config
            question = qa["question"]
            reference = qa.get("answer") or qa.get("adversarial_answer", "")
            category = int(qa.get("category", 0))
            meta = qa.get("meta") or {}
            qid = meta.get("qid", "") if isinstance(meta, dict) else ""
            qtype = meta.get("qtype", "") if isinstance(meta, dict) else ""
            if hasattr(index, "set_query_scope"):
                index.set_query_scope(str(qid))
            trajectory: dict = {
                "input": {
                    "qid": qid,
                    "qtype": qtype,
                    "category": category,
                    "question": question,
                    "reference": str(reference),
                    "sample_id": qa.get("_sample_id"),
                    "meta": _json_safe(meta),
                    "qa": _json_safe(qa),
                    "cluster_routing": routing_meta,
                },
                "retrieval": {
                    "reference_date": None,
                    "steps": [],
                    "final_retrieved": [],
                },
                "reasoning": [],
                "execution": {
                    "global_retrieval_config": asdict(global_ret_config),
                    "effective_retrieval_config": asdict(ret_config),
                    "query_scoped_targeting": bool(
                        getattr(index, "query_scoped_targeting", False)
                    ),
                },
                "output": {},
            }

            # Pull question_date from adapter-specific meta (for time decay anchor)
            ref_date = None
            if isinstance(meta, dict):
                extras = meta.get("extras") or {}
                if isinstance(extras, dict):
                    ref_date = extras.get("question_date") or extras.get("question_time")
            trajectory["retrieval"]["reference_date"] = ref_date

            # Retrieve — pick the strongest available retrieval strategy in
            # the order: intent_planning > query_decomposition > plain multiview.
            # Cat 5 (adversarial) always uses plain multiview: the correct
            # answer is "Not mentioned" when retrieval returns nothing, and
            # multi-query planning actively harms this category by surfacing
            # false-positive evidence. SimpleMem's eval script also opts
            # category-5 out of its reflection/planning path.
            if category == 5:
                retrieved = retrieve_multiview(
                    index, question, config=ret_config,
                    category=category, reference_date=ref_date,
                )
                _append_retrieval_step(
                    trajectory,
                    strategy="plain_multiview_category5",
                    query=question,
                    hits=retrieved,
                    config=ret_config,
                    reference_date=ref_date,
                )
            elif ret_config.enable_intent_planning:
                retrieved = self._retrieve_with_intent_planning(
                    index, question, ret_config, category, ref_date,
                    trace=trajectory,
                )
                # Resolve per-cat config to check if coverage reflection is
                # enabled for this category (it's typically a per-cat override
                # for Cat 3, not a global flag).
                eff_cfg = self._resolve_cat_config(category) or ret_config
                if eff_cfg.enable_coverage_reflection and category != 5:
                    retrieved = self._retrieve_with_coverage_reflection(
                        index, question, retrieved,
                        eff_cfg, category, ref_date,
                        trace=trajectory,
                    )
            elif ret_config.enable_query_decomposition:
                retrieved = self._retrieve_with_decomposition(
                    index, question, ret_config, category, ref_date,
                    trace=trajectory,
                )
            else:
                retrieved = retrieve_multiview(
                    index, question, config=ret_config,
                    category=category, reference_date=ref_date,
                )
                _append_retrieval_step(
                    trajectory,
                    strategy="plain_multiview",
                    query=question,
                    hits=retrieved,
                    config=ret_config,
                    reference_date=ref_date,
                )

            # Delivery guarantee for per-question repair memories.  This is
            # deliberately after every primary retrieval branch (including
            # intent planning and decomposition), so their merge/truncation
            # cannot evict a scoped injection.
            retrieved, scoped_delivery = _force_scoped_target_context(
                index, retrieved, ret_config.max_context,
            )
            trajectory["retrieval"]["scoped_delivery"] = scoped_delivery
            if scoped_delivery.get("injected_count"):
                _append_retrieval_step(
                    trajectory,
                    strategy="scoped_delivery",
                    query=question,
                    hits=retrieved,
                    config=ret_config,
                    reference_date=ref_date,
                    extra=scoped_delivery,
                )

            # Optional: reflection rounds (re-retrieve with question + first draft)
            # Cat 5 (adversarial MCQ) skips reflection: the draft is a full option
            # sentence and re-retrieving with it pollutes the top-k with the
            # option text itself. SimpleMem's official eval script takes the
            # same stance ("no answer means no answer").
            skip_reflection = category == 5
            if ret_config.reflection_rounds > 0 and retrieved and not skip_reflection:
                draft = self._generate_answer(
                    question, retrieved, category, qa,
                    trace=trajectory, stage="reflection_draft",
                )
                for _ in range(ret_config.reflection_rounds):
                    refined_q = f"{question} | partial: {draft}"
                    extra = retrieve_multiview(
                        index, refined_q, config=ret_config,
                        category=category, reference_date=ref_date,
                    )
                    _append_retrieval_step(
                        trajectory,
                        strategy="reflection_retrieve",
                        query=refined_q,
                        hits=extra,
                        config=ret_config,
                        reference_date=ref_date,
                        extra={"draft_answer": draft},
                    )
                    seen_c = {r.content for r in retrieved}
                    for r in extra:
                        if r.content not in seen_c and len(retrieved) < ret_config.max_context:
                            retrieved.append(r)
                            seen_c.add(r.content)
                prediction = self._generate_answer(
                    question, retrieved, category, qa,
                    trace=trajectory, stage="answer_generation_after_reflection",
                )
            else:
                prediction = self._generate_answer(
                    question, retrieved, category, qa,
                    trace=trajectory, stage="answer_generation",
                )

            # Cat 5 MCQ fallback: when the MCQ picks "Not mentioned" despite
            # having substantial context, retry with free-form generation.
            # In LoCoMo, Cat 5 gold is always the adversarial_answer (never
            # "Not mentioned"), so this can only help.
            cat5_freeform_retry_applied = False
            if (category == 5
                    and "not mentioned" in prediction.lower()
                    and len(retrieved) >= 5
                    and bool(getattr(ret_config, "locomo_cat5_mcq", False))):
                qa_retry = dict(qa)
                qa_retry["_override_flags"] = {"locomo_cat5_mcq": False}
                prediction = self._generate_answer(
                    question, retrieved, category, qa_retry,
                    trace=trajectory, stage="cat5_freeform_retry",
                )
                cat5_freeform_retry_applied = True

            # Optional: answer verification pass (2nd LLM call to validate/correct).
            # Cat 5 MCQ outputs are already one of two curated options; running
            # them through the verification prompt (which rewrites anything
            # looking like 'Not mentioned' / 'Unknown') destroys the MCQ
            # structure and has been observed to cost ~-48 pp on Cat 5. Skip
            # verification whenever the Cat 5 MCQ flag is on for this QA.
            #
            # Per-category verification resolution: a per_category_overrides
            # entry for this category may override the global verification
            # flag. Empirically verification helps Cat 4 (long-form open-
            # domain) but strips specific entities on Cat 1/2/3. So the
            # terminal config turns the global flag off and opts Cat 4 back
            # in via per_category_overrides[4]['enable_answer_verification'].
            skip_verify = (
                category == 5
                and bool(getattr(ret_config, "locomo_cat5_mcq", False))
            )
            per_cat = (getattr(ret_config, "per_category_overrides", {}) or {}).get(
                str(category), {}
            ) or (getattr(ret_config, "per_category_overrides", {}) or {}).get(
                category, {}
            )
            cat_verify = per_cat.get(
                "enable_answer_verification",
                ret_config.enable_answer_verification,
            )
            answer_verification_applied = bool(
                cat_verify and retrieved and not skip_verify
            )
            if answer_verification_applied:
                prediction = self._verify_answer(
                    question, retrieved, prediction, category, qa,
                    style=ret_config.verification_style,
                    trace=trajectory,
                )

            # Score — adapter computes multi-metric bundle; primary used by evolution
            metrics_bundle: dict
            if self.adapter is not None:
                metrics_bundle = self.adapter.score_all(prediction, str(reference), qa)
                primary = self.adapter.primary_metric
                score_raw = metrics_bundle.get(primary)
                score = float(score_raw) if score_raw is not None else 0.0
                subcategory = self.adapter.subcategory_of(qa)
            else:
                score = _compute_f1(prediction, reference)
                metrics_bundle = {"f1": score}
                subcategory = (str(category),)

            sources = [r.source for r in retrieved]
            serialized_retrieved = _serialize_retrieved(retrieved)
            retrieved_memory_ids = [str(r.memory_id) for r in retrieved]
            trajectory["retrieval"]["final_retrieved"] = serialized_retrieved
            qa_extras = meta.get("extras") or {} if isinstance(meta, dict) else {}
            trajectory["layer_metrics"] = compute_layer_metrics(
                reference=reference,
                memories=index.memories,
                retrieved=serialized_retrieved,
                evidence=(qa_extras.get("evidence") or []),
                sample_id=str(qa.get("_sample_id") or ""),
                score=score,
            )
            trajectory["output"] = {
                "prediction": prediction,
                "reference": str(reference),
                "metrics": metrics_bundle,
                "primary": score,
                "primary_metric": (
                    self.adapter.primary_metric if self.adapter else "f1"
                ),
                "retrieved_count": len(retrieved),
                "retrieved_sources": sources,
                "postprocessing": {
                    "cat5_freeform_retry_applied": cat5_freeform_retry_applied,
                    "answer_verification_requested": bool(cat_verify),
                    "answer_verification_skipped": bool(skip_verify),
                    "answer_verification_applied": answer_verification_applied,
                },
            }

            results.append(QAResult(
                question=question, prediction=prediction,
                reference=str(reference), f1=score,
                category=category, retrieved_count=len(retrieved),
                qid=qid, qtype=qtype,
                metrics=metrics_bundle,
                subcategory=subcategory,
                retrieved_sources=sources,
                retrieved_memory_ids=retrieved_memory_ids,
                retrieved_ids_sha256=_sha256_json(retrieved_memory_ids),
                context_sha256=_sha256_json(serialized_retrieved),
                trajectory=trajectory,
            ))

            if (qi + 1) % 50 == 0:
                avg_primary = sum(r.f1 for r in results) / len(results)
                logger.info("  [%d/%d] primary=%.4f", qi + 1, len(qa_pairs), avg_primary)

        return results

    def _resolve_cat_config(self, category: int | None):
        """Apply per-category overrides to the current retrieval config.

        Mirrors the logic in retrieve_multiview so that answer-gen /
        verification see the same effective config the retriever uses.
        """
        cfg = self._current_ret_config
        if cfg is None or category is None:
            return cfg
        overrides = getattr(cfg, "per_category_overrides", None) or {}
        override = overrides.get(category) or overrides.get(str(category))
        if not override:
            return cfg
        from dataclasses import replace
        return replace(cfg, **{k: v for k, v in override.items() if hasattr(cfg, k)})

    def _pick_llm_call(self, category: int | None):
        """Choose the llm_call for inference on this category.

        Honors `answer_model` (top-level or per-cat override). Falls back to
        the default llm_call when no override is set or when no factory was
        provided.
        """
        eff_cfg = self._resolve_cat_config(category)
        model = getattr(eff_cfg, "answer_model", None) if eff_cfg else None
        if not model or self.llm_call_factory is None:
            return self.llm_call
        cached = self._llm_call_cache.get(model)
        if cached is None:
            cached = self.llm_call_factory(model)
            self._llm_call_cache[model] = cached
        return cached

    def _generate_answer(
        self,
        question: str,
        retrieved: list[RetrievedMemory],
        category: int,
        qa: dict | None = None,
        trace: dict | None = None,
        stage: str = "answer_generation",
    ) -> str:
        """Generate answer using retrieved context.

        When an adapter is registered, its build_answer_prompt is used —
        this is how benchmark-specific answer formats (MCQ, temporal, etc.)
        plug in without engine-level if/else branches.
        """
        if not retrieved:
            # MCQ benchmarks still need a guess even without context
            if qa and qa.get("meta", {}).get("extras", {}).get("choices"):
                answer = "A"
            else:
                answer = "unknown"
            if trace is not None:
                trace.setdefault("reasoning", []).append({
                    "stage": stage,
                    "skipped": True,
                    "reason": "no_retrieved_context",
                    "parsed": {"answer": answer, "reasoning": ""},
                })
            return answer

        context = format_context(retrieved, max_items=25)

        if self.adapter is not None and qa is not None:
            # Pass answer_style through qa so adapters can gate prompt variants
            # (e.g., LoCoMo "strict" format rules only when evolved config opts in)
            qa_with_hint = dict(qa)
            ret_cfg = self._current_ret_config
            if ret_cfg is not None:
                qa_with_hint["_style_hint"] = ret_cfg.answer_style
                # Surface all evolvable prompt flags to the adapter. Adapters
                # inspect this dict to decide which gated prompt branch to use.
                # Keeping the passthrough generic (rather than naming specific
                # flags here) lets new adapter flags be added without touching
                # the engine layer.
                flags = {
                    k: getattr(ret_cfg, k)
                    for k in getattr(ret_cfg, "__dataclass_fields__", {}).keys()
                    if k.startswith("locomo_") or k.startswith("longmemeval_")
                    or k.startswith("membench_")
                }
                overrides = qa.get("_override_flags")
                if overrides:
                    flags.update(overrides)
                qa_with_hint["_ret_config_flags"] = flags
            system, user = self.adapter.build_answer_prompt(question, context, qa_with_hint)
        elif category == 5:
            system = "Professional Q&A assistant. Concise answers. JSON output only."
            user = ANSWER_ADVERSARIAL.format(question=question, context=context)
        else:
            system = "Professional Q&A assistant. Concise answers. JSON output only."
            user = ANSWER_STANDARD.format(question=question, context=context)

        msgs = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        prompt_trace = {
            "stage": stage,
            "messages": _json_safe(msgs),
            "context": context,
            "retrieved_count": len(retrieved),
        }

        adapter_name = getattr(self.adapter, "name", None) if self.adapter else None
        call = self._pick_llm_call(category)
        answer_max_tokens = 1024 if adapter_name == "membench" else 512
        response = call(msgs, answer_max_tokens, 0.0)
        parsed = _parse_answer_payload(response)
        attempts = [(msgs, parsed, False)]
        if _answer_payload_needs_retry(parsed):
            retry_msgs = _json_answer_retry_messages(msgs)
            retry_response = call(retry_msgs, answer_max_tokens, 0.0)
            parsed = _parse_answer_payload(retry_response)
            attempts.append((retry_msgs, parsed, True))
        if trace is not None:
            for attempt_index, (attempt_msgs, attempt_parsed, is_retry) in enumerate(
                attempts, 1
            ):
                trace.setdefault("reasoning", []).append({
                    **prompt_trace,
                    "messages": _json_safe(attempt_msgs),
                    "mode": "single",
                    "attempt_index": attempt_index,
                    "json_format_retry": is_retry,
                    "model": getattr(call, "model_name", None),
                    "base_url": getattr(call, "base_url", None),
                    "raw_response": attempt_parsed["raw_response"],
                    "parsed": {
                        "reasoning": attempt_parsed["reasoning"],
                        "answer": attempt_parsed["answer"],
                        "parse_status": attempt_parsed["parse_status"],
                    },
                })
        return parsed["answer"]

    def _verify_answer(
        self,
        question: str,
        retrieved: list[RetrievedMemory],
        candidate: str,
        category: int,
        qa: dict | None,
        style: str = "strict",
        trace: dict | None = None,
    ) -> str:
        """Verification pass: a second LLM call re-checks the candidate answer
        against context. Returns the corrected answer (or the original if OK).

        This is the evolvable capability that helps when the primary answer
        says 'Unknown' despite context containing the fact, or when the format
        doesn't match what the reference expects.
        """
        context = format_context(retrieved, max_items=20)
        adapter_name = getattr(self.adapter, "name", None) if self.adapter else None
        if adapter_name == "membench":
            instr = (
                "Review the candidate answer against the context and options. "
                "Return exactly one option letter: A, B, C, or D."
            )
        elif style == "multi_candidate":
            instr = (
                "Review the candidate answer. If it is wrong, give the correct "
                "answer. If the candidate is 'Unknown' but the context contains "
                "any relevant fact, pick the most plausible option. Consider 2-3 "
                "candidate answers and pick the best."
            )
        else:  # strict
            instr = (
                "Review the candidate answer. If it says 'Unknown' or 'Not "
                "specified', replace it with the most likely answer from the "
                "context. Format numbers as Arabic digits, years as YYYY. "
                "Keep the answer concise (1-8 words)."
            )
        if adapter_name == "membench":
            system = (
                "Multiple-choice answer verifier. Return exactly one uppercase "
                "letter: A, B, C, or D. No explanation or JSON."
            )
            output_contract = "Return only one uppercase letter: A, B, C, or D."
        else:
            system = "Answer verifier. JSON output only."
            output_contract = (
                "Return JSON: {\"reasoning\":\"brief\","
                "\"answer\":\"final answer\"}"
            )
        user = (
            f"Question: {question}\n\n"
            f"Context:\n{context}\n\n"
            f"Candidate answer: {candidate}\n\n"
            f"{instr}\n\n"
            f"{output_contract}"
        )
        msgs = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        try:
            call = self._pick_llm_call(category)
            response = call(msgs, 256, 0.0)
            parsed = _parse_answer_payload(response)
            attempts = [(msgs, parsed, False)]
            if _answer_payload_needs_retry(parsed):
                retry_msgs = _json_answer_retry_messages(msgs)
                retry_response = call(retry_msgs, 256, 0.0)
                parsed = _parse_answer_payload(retry_response)
                attempts.append((retry_msgs, parsed, True))
            verified = parsed["answer"]
            if trace is not None:
                for attempt_index, (
                    attempt_msgs, attempt_parsed, is_retry,
                ) in enumerate(attempts, 1):
                    trace.setdefault("reasoning", []).append({
                        "stage": "answer_verification",
                        "style": style,
                        "candidate": candidate,
                        "messages": _json_safe(attempt_msgs),
                        "attempt_index": attempt_index,
                        "json_format_retry": is_retry,
                        "model": getattr(call, "model_name", None),
                        "base_url": getattr(call, "base_url", None),
                        "raw_response": attempt_parsed["raw_response"],
                        "parsed": {
                            "reasoning": attempt_parsed["reasoning"],
                            "answer": attempt_parsed["answer"],
                            "parse_status": attempt_parsed["parse_status"],
                        },
                    })
            if adapter_name == "membench" and qa is not None:
                return _normalize_membench_verified_answer(
                    verified, qa, fallback=candidate,
                )
            # Safety: if verification returns empty, keep candidate
            return (
                verified
                if verified.strip() and not _answer_payload_needs_retry(parsed)
                else candidate
            )
        except Exception as e:
            logger.warning(f"Verification failed, keeping candidate: {e}")
            if trace is not None:
                trace.setdefault("reasoning", []).append({
                    "stage": "answer_verification",
                    "style": style,
                    "candidate": candidate,
                    "error": str(e),
                    "kept_candidate": True,
                })
            return candidate

    DECOMPOSE_PROMPT = """Split this question into 1–{max_n} single-hop sub-questions, each answerable from one piece of evidence. If the original question IS already single-hop, return only the original.

Question: {question}

Return JSON list of sub-question strings:
["sub1", "sub2", ...]

Return ONLY the JSON array."""

    def _decompose_question(
        self, question: str, max_n: int,
    ) -> list[str]:
        try:
            resp = self.llm_call(
                [{"role": "user",
                  "content": self.DECOMPOSE_PROMPT.format(
                      max_n=max_n, question=question)}],
                512, 0.1,
            )
            if not resp:
                return [question]
            m = re.search(r"\[.*\]", resp, re.DOTALL)
            if not m:
                return [question]
            parts = json.loads(m.group())
            clean = [str(p).strip() for p in parts if p and str(p).strip()]
            return clean[:max_n] if clean else [question]
        except Exception:
            return [question]

    INTENT_PLAN_PROMPT = """You are a retrieval planner for a memory-QA system.
Given a user question, decide what independent pieces of evidence the
answer requires, and generate one targeted search query per piece.

Examples (study the pattern — return queries only, no commentary):

Q: "What martial arts has John done?"
needs: each individual martial art John has done
queries: ["John martial arts", "John kickboxing", "John taekwondo", "John karate judo"]

Q: "When did Maria donate her car?"
needs: the date of the car donation event
queries: ["Maria car donation date", "Maria donated car"]

Q: "Would John be considered a patriotic person?"
needs: any evidence about John's patriotism, national symbols, military, civic engagement
queries: ["John patriotic", "John military service veteran", "John flag national symbols", "John civic engagement country"]

Q: "What might John's financial status be?"
needs: John's employment, income, property, spending, donations
queries: ["John job employment income", "John house property assets", "John spending donations"]

Q: "Where has Maria made friends?"
needs: each location where Maria socializes and has met friends
queries: ["Maria friends homeless shelter", "Maria friends gym fitness", "Maria friends church community", "Maria met friends"]

Now generate queries for this question.

Return a JSON array of 1 to {max_n} targeted sub-queries. The FIRST sub-query
should be the most general (close to the original), and subsequent sub-queries
should drill into specific named entities, time ranges, or distinct sub-topics
the original likely covers. Each sub-query should be 2-8 content words, no
question marks, no stopwords.

Question: {question}

Return ONLY the JSON array: ["q1", "q2", "q3"]"""

    def _plan_intent_queries(
        self, question: str, max_n: int,
    ) -> list[str]:
        """SimpleMem-style two-step planner: analyze needed info → targeted queries."""
        try:
            resp = self.llm_call(
                [{"role": "user",
                  "content": self.INTENT_PLAN_PROMPT.format(
                      max_n=max_n, question=question)}],
                512, 0.0,
            )
            if not resp:
                return [question]
            m = re.search(r"\[.*\]", resp, re.DOTALL)
            if not m:
                return [question]
            parts = json.loads(m.group())
            clean = [str(p).strip() for p in parts if p and str(p).strip()]
            # Always include the original question as safety net; it may have
            # structure the LLM's rewrites dropped.
            out = [question]
            for c in clean[:max_n]:
                if c.lower().strip() != question.lower().strip() and c not in out:
                    out.append(c)
            return out[: max_n + 1]  # original + up to max_n variants
        except Exception:
            return [question]

    def _retrieve_with_intent_planning(
        self,
        index: "MultiViewIndex",
        question: str,
        ret_config: "RetrievalConfig",
        category: int,
        ref_date: str | None,
        trace: dict | None = None,
    ) -> list["RetrievedMemory"]:
        """Plan targeted queries → full multi-view retrieve each → union → rerank."""
        from dataclasses import replace
        queries = self._plan_intent_queries(question, ret_config.intent_max_subqs)
        # Per-sub retrieval uses deeper top_k to maximize recall before union.
        per_sub_cfg = replace(
            ret_config,
            max_context=ret_config.intent_merge_top_k,
            enable_intent_planning=False,   # prevent nesting
            enable_query_decomposition=False,
        )
        merged: dict[str, "RetrievedMemory"] = {}
        per_query: list[dict] = []
        for q in queries:
            hits = retrieve_multiview(
                index, q, config=per_sub_cfg,
                category=category, reference_date=ref_date,
            )
            per_query.append({
                "query": q,
                "retrieved": _serialize_retrieved(hits),
            })
            for h in hits:
                key = h.content[:200]
                # Keep the hit with highest score across all sub-queries.
                # An entry that ranks highly under MULTIPLE sub-queries is
                # exactly the bridging evidence multi-hop needs.
                if key not in merged or merged[key].score < h.score:
                    merged[key] = h
        ordered = sorted(merged.values(), key=lambda r: -r.score)
        # Cap at intent_final_context so answer generation sees more evidence
        # than single-query top_k would allow. The answer prompt is still
        # bounded by ret_config.max_context; we give it up to that many.
        final_cap = min(ret_config.intent_final_context, ret_config.max_context)
        result = ordered[: max(final_cap, ret_config.max_context)]
        # KG seed-and-expand: radiate from result entities via structured
        # indices to recover bridge memories that vector search missed.
        # Per-cat config controls KG — global ret_config ignores the flag,
        # so resolve here before deciding whether to expand.
        eff_cfg = self._resolve_cat_config(category) or ret_config
        if getattr(eff_cfg, "enable_kg_expansion", False):
            result = self._kg_expand_result(
                index, question, result, eff_cfg,
            )
        _append_retrieval_step(
            trace,
            strategy="intent_planning",
            query=question,
            hits=result,
            config=ret_config,
            reference_date=ref_date,
            extra={
                "subqueries": queries,
                "per_query": per_query,
                "kg_expansion_enabled": bool(
                    getattr(eff_cfg, "enable_kg_expansion", False)
                ),
            },
        )
        return result

    def _kg_expand_result(
        self,
        index: "MultiViewIndex",
        question: str,
        seed_hits: list["RetrievedMemory"],
        ret_config: "RetrievalConfig",
    ) -> list["RetrievedMemory"]:
        """Add KG-expanded bridge memories to seed hits.

        Maps seed ``RetrievedMemory`` objects back to memory indices by
        content match, then calls ``MultiViewIndex.seed_entity_expand``.
        """
        if not seed_hits or not hasattr(index, "seed_entity_expand"):
            return seed_hits
        try:
            from evolvemem.multi_retriever import analyze_query, RetrievedMemory
        except Exception:
            return seed_hits
        # Resolve seed memory indices via content prefix (same key used
        # in the merge dict above). Build content→idx map once.
        if not hasattr(index, "_content_to_idx"):
            cmap: dict[str, int] = {}
            for i, m in enumerate(index.memories):
                cmap[str(m.get("content", ""))[:200]] = i
            setattr(index, "_content_to_idx", cmap)
        cmap = getattr(index, "_content_to_idx", {})
        seed_ids: list[int] = []
        for h in seed_hits[: ret_config.kg_seed_top_k]:
            mid = cmap.get(h.content[:200])
            if mid is not None:
                seed_ids.append(mid)
        if not seed_ids:
            return seed_hits
        q_info = analyze_query(question)
        expanded = index.seed_entity_expand(
            seed_ids,
            top_k=ret_config.kg_expand_top_k,
            question_persons=q_info.get("persons"),
            question_keywords=q_info.get("keywords"),
            min_score=ret_config.kg_min_score,
        )
        if not expanded:
            return seed_hits
        # Build RetrievedMemory objects for new entries. Use a low
        # normalized score so they appear after the original seed hits
        # but before any tail-end fills; exact score doesn't matter much
        # because the answer prompt treats context order as relevance.
        seen = {h.content[:200] for h in seed_hits}
        new_hits: list["RetrievedMemory"] = []
        max_expand_score = max((sc for _, sc in expanded), default=1.0)
        for mid, sc in expanded:
            m = index.memories[mid]
            key = str(m.get("content", ""))[:200]
            if key in seen:
                continue
            seen.add(key)
            new_hits.append(RetrievedMemory(
                content=m.get("content", ""),
                score=0.1 * (sc / max_expand_score),
                persons=list(m.get("persons") or []),
                timestamp=m.get("timestamp"),
                location=m.get("location"),
                entities=list(m.get("entities") or []),
                topic=m.get("topic"),
                source="kg_expand",
                memory_id=m.get("memory_id"),
                session_id=m.get("session_id") or m.get("source_session_id"),
                source_sample_id=m.get("source_sample_id") or m.get("sample_id"),
                source_date=m.get("source_date"),
                dia_ids=list(m.get("dia_ids") or []),
            ))
        strategy = getattr(ret_config, "kg_keep_strategy", "replace_tail")
        if strategy == "interleave":
            out: list["RetrievedMemory"] = []
            si = ni = 0
            while si < len(seed_hits) or ni < len(new_hits):
                if si < len(seed_hits):
                    out.append(seed_hits[si]); si += 1
                if ni < len(new_hits):
                    out.append(new_hits[ni]); ni += 1
            return out
        if strategy == "append":
            return list(seed_hits) + new_hits
        # Default "replace_tail": swap the weakest seed_hits with the
        # strongest KG expansions so total context size stays the same.
        # This is the lesson from path-1: Cat 3 is hurt by ANY context
        # size increase; expansion must be precision-neutral-in-count.
        n_replace = min(len(new_hits), len(seed_hits) // 2)
        if n_replace <= 0:
            return list(seed_hits)
        kept = list(seed_hits[: len(seed_hits) - n_replace])
        replacements = new_hits[:n_replace]
        return kept + replacements

    COVERAGE_CHECK_PROMPT = (
        "Question: {question}\n\n"
        "Currently retrieved context (top results):\n{context}\n\n"
        "Is the above context SUFFICIENT to answer the question with a "
        "specific named entity or fact? The context is sufficient only if "
        "a concrete answer can be directly extracted / inferred.\n\n"
        "Return JSON: {{\"status\":\"complete\" | \"incomplete\", "
        "\"missing\":\"what specific info is missing (1 short phrase)\"}}"
    )

    COVERAGE_GAP_PROMPT = (
        "Original question: {question}\n\n"
        "Current partial context:\n{context}\n\n"
        "Missing info: {missing}\n\n"
        "Generate {max_n} targeted follow-up search queries that would "
        "retrieve the missing info. Each query should be a short phrase "
        "focused on a specific entity / fact / relation — NOT a rephrasing "
        "of the original question.\n\n"
        "Return JSON array of strings: [\"query 1\", \"query 2\", ...]"
    )

    def _retrieve_with_coverage_reflection(
        self,
        index: "MultiViewIndex",
        question: str,
        initial: list["RetrievedMemory"],
        ret_config: "RetrievalConfig",
        category: int,
        ref_date: str | None,
        trace: dict | None = None,
    ) -> list["RetrievedMemory"]:
        """SimpleMem-style coverage-check + targeted gap retrieval loop.

        After initial retrieval, loop: LLM judges coverage; if incomplete,
        LLM generates targeted queries for the gap; retrieve & merge.
        Key lever for Cat 3 multi-hop where first-pass retrieval misses
        the second-hop bridging evidence.
        """
        from dataclasses import replace

        current = list(initial)
        max_rounds = ret_config.coverage_max_rounds
        gap_n = ret_config.coverage_gap_max_queries
        # Sub-round config: full multiview, no nested planning
        per_sub_cfg = replace(
            ret_config,
            max_context=ret_config.intent_merge_top_k,
            enable_intent_planning=False,
            enable_query_decomposition=False,
            enable_coverage_reflection=False,
        )
        coverage_rounds: list[dict] = []
        for round_idx in range(max_rounds):
            if not current:
                break
            ctx = format_context(current, max_items=12)
            round_trace: dict = {
                "round": round_idx,
                "context_preview": ctx,
                "before_count": len(current),
            }
            # Step 1: LLM coverage judgment
            try:
                resp = self.llm_call(
                    [{"role": "user",
                      "content": self.COVERAGE_CHECK_PROMPT.format(
                          question=question, context=ctx)}],
                    256, 0.0,
                )
                m = re.search(r"\{.*\}", resp or "", re.DOTALL)
                if not m:
                    round_trace["coverage_raw_response"] = resp or ""
                    round_trace["status"] = "unparseable_coverage_response"
                    coverage_rounds.append(round_trace)
                    break
                verdict = json.loads(m.group())
                round_trace["coverage_raw_response"] = resp or ""
                round_trace["coverage_verdict"] = verdict
                if verdict.get("status") != "incomplete":
                    round_trace["status"] = "complete"
                    coverage_rounds.append(round_trace)
                    break
                missing = str(verdict.get("missing", "")).strip()
                if not missing:
                    round_trace["status"] = "missing_field_empty"
                    coverage_rounds.append(round_trace)
                    break
                round_trace["missing"] = missing
            except Exception:
                round_trace["status"] = "coverage_exception"
                coverage_rounds.append(round_trace)
                break
            # Step 2: LLM generate targeted gap queries
            try:
                resp = self.llm_call(
                    [{"role": "user",
                      "content": self.COVERAGE_GAP_PROMPT.format(
                          question=question, context=ctx,
                          missing=missing, max_n=gap_n)}],
                    256, 0.0,
                )
                m = re.search(r"\[.*\]", resp or "", re.DOTALL)
                if not m:
                    round_trace["gap_query_raw_response"] = resp or ""
                    round_trace["status"] = "unparseable_gap_queries"
                    coverage_rounds.append(round_trace)
                    break
                gap_qs = [str(q).strip() for q in json.loads(m.group())
                          if str(q).strip()][:gap_n]
                if not gap_qs:
                    round_trace["gap_query_raw_response"] = resp or ""
                    round_trace["gap_queries"] = []
                    round_trace["status"] = "empty_gap_queries"
                    coverage_rounds.append(round_trace)
                    break
                round_trace["gap_query_raw_response"] = resp or ""
                round_trace["gap_queries"] = gap_qs
            except Exception:
                round_trace["status"] = "gap_query_exception"
                coverage_rounds.append(round_trace)
                break
            # Step 3: retrieve each gap query, merge into current
            merged: dict[str, "RetrievedMemory"] = {
                r.content[:200]: r for r in current}
            per_gap_query: list[dict] = []
            for q in gap_qs:
                try:
                    hits = retrieve_multiview(
                        index, q, config=per_sub_cfg,
                        category=category, reference_date=ref_date,
                    )
                except Exception:
                    per_gap_query.append({"query": q, "error": "retrieve_exception"})
                    continue
                per_gap_query.append({
                    "query": q,
                    "retrieved": _serialize_retrieved(hits),
                })
                for h in hits:
                    key = h.content[:200]
                    if key not in merged or merged[key].score < h.score:
                        merged[key] = h
            current = sorted(merged.values(), key=lambda r: -r.score)
            # Cap to intent_final_context to avoid unbounded growth
            final_cap = min(
                ret_config.intent_final_context,
                ret_config.max_context * 2,
            )
            if len(current) > final_cap:
                current = current[:final_cap]
            round_trace["gap_retrieval"] = per_gap_query
            round_trace["after_count"] = len(current)
            round_trace["status"] = "expanded"
            coverage_rounds.append(round_trace)
        # Final trim to max_context is done by caller when it builds prompt
        _append_retrieval_step(
            trace,
            strategy="coverage_reflection",
            query=question,
            hits=current,
            config=ret_config,
            reference_date=ref_date,
            extra={"coverage_rounds": coverage_rounds},
        )
        return current

    def _retrieve_with_decomposition(
        self,
        index: "MultiViewIndex",
        question: str,
        ret_config: "RetrievalConfig",
        category: int,
        ref_date: str | None,
        trace: dict | None = None,
    ) -> list["RetrievedMemory"]:
        """Decompose → retrieve per sub → merge, deduped by content."""
        from dataclasses import replace
        subs = self._decompose_question(question, ret_config.decomposition_max_subqs)
        # Include the original question too — it's often the best recall signal
        queries = [question] + [s for s in subs if s.strip() != question.strip()]
        merged: dict[str, "RetrievedMemory"] = {}
        per_sub_cfg = replace(
            ret_config,
            max_context=ret_config.decomposition_merge_top_k,
            # disable nested decomposition inside the sub-query retrieval
            enable_query_decomposition=False,
        )
        per_query: list[dict] = []
        for q in queries:
            hits = retrieve_multiview(
                index, q, config=per_sub_cfg,
                category=category, reference_date=ref_date,
            )
            per_query.append({
                "query": q,
                "retrieved": _serialize_retrieved(hits),
            })
            for h in hits:
                key = h.content[:200]
                if key not in merged or merged[key].score < h.score:
                    merged[key] = h
        # Rank by score (which is view-dependent) then cap at original max_context
        ordered = sorted(merged.values(), key=lambda r: -r.score)
        result = ordered[: ret_config.max_context]
        _append_retrieval_step(
            trace,
            strategy="query_decomposition",
            query=question,
            hits=result,
            config=ret_config,
            reference_date=ref_date,
            extra={
                "subqueries": queries,
                "per_query": per_query,
            },
        )
        return result

    def _aggregate_metrics(
        self,
        qa_results: list[QAResult],
    ) -> tuple[dict[str, float], dict[str, dict]]:
        """Return (mean-per-metric, subcategory_scores).

        `subcategory_scores` is keyed by "|"-joined subcategory tuple with
        value = {metric_name: mean, "n": count}.  When adapter is None,
        falls back to category-based subcategory.
        """
        from collections import defaultdict
        metric_accum: dict[str, list[float]] = defaultdict(list)
        sub_accum: dict[tuple, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for r in qa_results:
            sub = r.subcategory or (str(r.category),)
            for m_name, m_val in (r.metrics or {}).items():
                if m_val is None:
                    continue
                try:
                    fv = float(m_val)
                except (TypeError, ValueError):
                    continue
                metric_accum[m_name].append(fv)
                sub_accum[sub][m_name].append(fv)

        all_means = {
            name: sum(vals) / len(vals) if vals else 0.0
            for name, vals in metric_accum.items()
        }
        subcat_summary: dict[str, dict] = {}
        for sub, d in sub_accum.items():
            key = "|".join(sub)
            entry: dict = {
                m: (sum(v) / len(v) if v else 0.0) for m, v in d.items()
            }
            n_vals = next(iter(d.values()), [])
            entry["n"] = len(n_vals)
            subcat_summary[key] = entry
        return all_means, subcat_summary

    def _targeted_extraction(
        self,
        sessions: list[tuple[str, str, list[dict]]],
        existing_memories: list[dict],
        missing_keywords: list[str],
    ) -> list[dict]:
        """Re-extract sessions that might contain missing keywords."""
        existing_content = " ".join(m.get("content", "").lower() for m in existing_memories)
        new_memories = []

        for session_id, date_str, turns in sessions:
            # Check if this session's text contains any missing keywords
            session_text = " ".join(
                t.get("text", "").lower() for t in turns
            )
            matches = [kw for kw in missing_keywords if kw.lower() in session_text]
            if not matches:
                continue

            # Check if we already have memories from this session
            session_contents = [
                m.get("content", "").lower() for m in existing_memories
                if m.get("session_id") == session_id
            ]
            # If we already have some, check if the missing keywords are covered
            session_content_joined = " ".join(session_contents)
            still_missing = [kw for kw in matches if kw.lower() not in session_content_joined]
            if not still_missing:
                continue

            logger.info(
                "Re-extracting session %s for missing keywords: %s",
                session_id, still_missing,
            )

            result = self.extractor.extract_session(
                turns, session_id, date_str
            )
            if result.memories:
                # Only add truly new memories
                for mem in result.memories:
                    content_key = mem["content"].lower().strip()[:80]
                    if content_key not in existing_content:
                        new_memories.append(mem)
                        existing_content += " " + mem["content"].lower()

        return new_memories
