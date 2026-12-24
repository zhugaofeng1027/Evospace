"""8-capability (2 + 6 symmetric) dataset-agnostic registry O, HarnessState, validation, and ablation arms.

Zero hardcoded dataset flags or handcrafted recipes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any


EXTRACTION_PROMPT_VERSION = "v3_atomic_w20_natdate"

E0_CAPABILITIES: tuple[str, ...] = ("R0", "P0")
ALL_CAPABILITIES: tuple[str, ...] = ("R0", "P0", "R1", "R2", "P1", "P2", "M1", "M2")
SCHEDULED_ORDER: tuple[str, ...] = ("R1", "P1", "M1", "M2", "R2", "P2")

# Hard ban on retrieval / system-architecture jargon inside P1 answering rules
P1_BANNED_JARGON_RE = re.compile(
    r"\b("
    r"dense\s+retrieval|sparse\s+retrieval|hybrid\s+retrieval|semantic\s+retrieval|"
    r"bm25|embedding|embeddings|top[\s_-]?k|vector|vectors|rrf|mmr|qdrant|"
    r"retriever|search\s+index|query\s+planning|source\s+lookup|multi[\s-]?view"
    r")\b",
    re.IGNORECASE,
)

# Hard ban on meta-instruction prefixes ("Add a rule to...", "Revise policy...") inside P1 rules
P1_META_INSTRUCTION_RE = re.compile(
    r"^\s*(add|revise|update|modify|create|remove|implement)\s+"
    r"(a\s+|an\s+|the\s+|new\s+)?(rule|instruction|policy|guideline)\b",
    re.IGNORECASE,
)

# Ban vacuous punctuation-only rules that distort answers without factual benefit
P1_VACUOUS_PUNCT_RE = re.compile(
    r"\b("
    r"dates?\s+(are|should\s+be|must\s+be)\s+(fully\s+)?comma[\s-]?separated|"
    r"always\s+end\s+(answers?\s+)?with\s+a\s+period|"
    r"put\s+commas?\s+between\s+every\s+word"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CapabilitySpec:
    cap_id: str
    component: str  # "R" | "P" | "M"
    name: str
    in_e0: bool
    summary: str
    params_schema: dict[str, str]


CAPABILITY_REGISTRY: dict[str, CapabilitySpec] = {
    "R0": CapabilitySpec(
        cap_id="R0",
        component="R",
        name="dense_budget",
        in_e0=True,
        summary="Dense semantic retrieval budget (semantic_top_k, max_context <= 30).",
        params_schema={
            "semantic_top_k": "int in {5, 10, 15, 20, 25, 30}",
            "max_context": "int in {6, 10, 15, 20, 25, 30}",
        },
    ),
    "P0": CapabilitySpec(
        cap_id="P0",
        component="P",
        name="base_style",
        in_e0=True,
        summary=(
            "Base answering style controlling output format & verbosity: "
            "'concise' (full concise sentence, typically 10-15 words), "
            "'extractive_span' (verbatim-leaning phrase extracted close to source context), "
            "'step_then_concise' (brief internal reasoning followed by a minimal exact answer phrase, "
            "typically 3-6 words, well-suited for exact facts, dates, and entities)."
        ),
        params_schema={
            "answer_style": (
                "str in {'concise', 'extractive_span', 'step_then_concise'} "
                "('concise': full concise sentence ~10-15 words; "
                "'extractive_span': close-to-source extracted phrase; "
                "'step_then_concise': internal reasoning then minimal exact answer phrase ~3-6 words for facts/dates/entities)"
            ),
        },
    ),
    "R1": CapabilitySpec(
        cap_id="R1",
        component="R",
        name="hybrid_multiview_rrf",
        in_e0=False,
        summary=(
            "Complete multi-view hybrid retrieval (dense + BM25 lexical + optional structured view) "
            "with dense-dominant RRF/weighted fusion and optional MMR diversity rerank "
            "(auto-syncs semantic_top_k>=20, max_context>=20, enable_lexical=True, keyword_top_k>=10, "
            "fusion_mode='rrf', weights 1.5/0.8/0.4; mmr_diversity_weight stays 0.0 unless explicitly edited)."
        ),
        params_schema={
            "enable_lexical": "bool (auto-set True when R1 is edited unless explicitly disabled)",
            "keyword_top_k": "int in {8, 10, 12, 16}",
            "enable_structured": "bool",
            "structured_top_k": "int in {0, 5}",
            "fusion_mode": "str in {'rrf', 'weighted_sum'}",
            "mmr_diversity_weight": "float in {0.0, 0.3, 0.5}",
        },
    ),
    "R2": CapabilitySpec(
        cap_id="R2",
        component="R",
        name="query_planning",
        in_e0=False,
        summary="Multi-hop query decomposition / intent planning retrieving per sub-query and merging.",
        params_schema={
            "enable_query_planning": "bool",
            "planning_mode": "str in {'decompose', 'intent'}",
            "max_subqs": "int in {2, 3, 4}",
            "subq_top_k": "int in {8, 12, 15}",
        },
    ),
    "P1": CapabilitySpec(
        cap_id="P1",
        component="P",
        name="reflective_prompt_rules",
        in_e0=False,
        summary=(
            "Up to 6 concise, dataset-agnostic answering reasoning/phrasing rules for the QA prompt "
            "(MUST NOT mention retrieval/system terms like dense retrieval, BM25, top-k, vector, RRF)."
        ),
        params_schema={
            "rule_op": "dict {'op': 'add_rule'|'revise_rule'|'remove_rule', 'rule': '<=25 words answering rule', 'index': int (for revise/remove)}",
        },
    ),
    "P2": CapabilitySpec(
        cap_id="P2",
        component="P",
        name="answer_verification",
        in_e0=False,
        summary="Second-pass self-verification checking draft answer against retrieved evidence.",
        params_schema={
            "enable_answer_verification": "bool",
            "verification_mode": "str in {'conservative', 'strict'}",
        },
    ),
    "M1": CapabilitySpec(
        cap_id="M1",
        component="M",
        name="memory_consolidation_linking",
        in_e0=False,
        summary=(
            "Deterministic zero-LLM post-write memory consolidation & A-MEM associative linking: "
            "within-session cosine dedup, 1-hop temporal + cross-session entity neighbor linking, "
            "and optional compact provenance prefix [<timestamp> | <persons>]."
        ),
        params_schema={
            "enable_memory_consolidation": "bool (auto-set True when editing M1; setting True with default knobs auto-enables dedup=0.92, hops=1, provenance=False)",
            "dedup_sim_threshold": "float in {1.0, 0.92, 0.88} (1.0=off; within-session BGE cosine merge only)",
            "include_rich_provenance": "bool (optional compact prefix [<timestamp> | <persons>] per memory; default False)",
            "neighbor_link_hops": "int in {0, 1} (A-MEM 1-hop same-session temporal + cross-session entity linking)",
        },
    ),
    "M2": CapabilitySpec(
        cap_id="M2",
        component="M",
        name="evidence_gated_source_lookup",
        in_e0=False,
        summary=(
            "Read-time gold-free evidence-gated source dialogue look-up: triggers on (max_sim < lookup_sim_threshold) "
            "OR L1 abstention OR conservative zero-evidence check to recover missed facts from raw session transcripts."
        ),
        params_schema={
            "enable_source_lookup": "bool",
            "lookup_strictness": (
                "str in {'conservative', 'balanced'} — cost profile: 'conservative' (recommended start, ~15%-35% lookup rate), "
                "'balanced' (higher cost, ~50%-70%, risks exceeding the <=40% validation escalation budget); "
                "'strict' (~85% cost) is disallowed"
            ),
            "lookup_sim_threshold": "float in {0.62, 0.66, 0.70}",
            "lookup_on_abstention": "bool",
            "lookup_top_sessions": "int in {1, 2}",
        },
    ),
}


ALLOWED_DOMAINS: dict[str, set[Any]] = {
    "semantic_top_k": {5, 10, 15, 20, 25, 30},
    "max_context": {6, 10, 15, 20, 25, 30},
    "answer_style": {"concise", "extractive_span", "step_then_concise"},
    "enable_lexical": {True, False},
    "keyword_top_k": {8, 10, 12, 16},
    "enable_structured": {True, False},
    "structured_top_k": {0, 5},
    "fusion_mode": {"rrf", "weighted_sum"},
    "mmr_diversity_weight": {0.0, 0.3, 0.5},
    "enable_query_planning": {True, False},
    "planning_mode": {"decompose", "intent"},
    "max_subqs": {2, 3, 4},
    "subq_top_k": {8, 12, 15},
    "enable_answer_verification": {True, False},
    "verification_mode": {"conservative", "strict"},
    "enable_memory_consolidation": {True, False},
    "dedup_sim_threshold": {1.0, 0.92, 0.88},
    "include_rich_provenance": {True, False},
    "neighbor_link_hops": {0, 1},
    "enable_source_lookup": {True, False},
    "lookup_strictness": {"conservative", "balanced"},
    "lookup_sim_threshold": {0.62, 0.66, 0.70},
    "lookup_on_abstention": {True, False},
    "lookup_top_sessions": {1, 2},
}

FLOAT_RANGE_DOMAINS: dict[str, tuple[float, float]] = {}

CAPABILITY_FIELDS: dict[str, set[str]] = {
    "R0": {"semantic_top_k", "max_context"},
    "P0": {"answer_style"},
    "R1": {
        "enable_lexical",
        "keyword_top_k",
        "enable_structured",
        "structured_top_k",
        "fusion_mode",
        "mmr_diversity_weight",
    },
    "R2": {"enable_query_planning", "planning_mode", "max_subqs", "subq_top_k"},
    "P1": {"rule_op", "reflective_rules"},
    "P2": {"enable_answer_verification", "verification_mode"},
    "M1": {
        "enable_memory_consolidation",
        "dedup_sim_threshold",
        "include_rich_provenance",
        "neighbor_link_hops",
    },
    "M2": {
        "enable_source_lookup",
        "lookup_strictness",
        "lookup_sim_threshold",
        "lookup_on_abstention",
        "lookup_top_sessions",
    },
}


@dataclass
class HarnessState:
    """Complete dataset-agnostic agent harness H = (M, R, P)."""

    # R0: dense_budget
    semantic_top_k: int = 10
    max_context: int = 10

    # P0: base_style
    answer_style: str = "concise"

    # R1: hybrid_multiview_rrf (lexical + structured + fusion + optional MMR)
    enable_lexical: bool = False
    keyword_top_k: int = 0
    enable_structured: bool = False
    structured_top_k: int = 0
    chronological_sort: bool = False
    time_decay_half_life_days: int | None = None
    fusion_mode: str = "semantic_only"
    weight_semantic: float = 1.0
    weight_keyword: float = 1.0
    weight_structured: float = 0.5
    mmr_diversity_weight: float = 0.0

    # R2: query_planning
    enable_query_planning: bool = False
    planning_mode: str = "decompose"
    max_subqs: int = 3
    subq_top_k: int = 12

    # P1: reflective_prompt_rules
    reflective_rules: list[str] = field(default_factory=list)

    # P2: answer_verification
    enable_answer_verification: bool = False
    verification_mode: str = "conservative"

    # M1: memory_consolidation_linking (deterministic zero-LLM consolidation & A-MEM linking)
    enable_memory_consolidation: bool = False
    dedup_sim_threshold: float = 1.0
    include_rich_provenance: bool = False
    neighbor_link_hops: int = 0

    # M2: evidence_gated_source_lookup (Hybrid Gold-Free Gate defaults calibrated to BGE-768)
    enable_source_lookup: bool = False
    lookup_strictness: str = "conservative"
    lookup_sim_threshold: float | None = 0.70
    lookup_on_abstention: bool = True
    lookup_top_sessions: int = 2
    lookup_max_turns_per_session: int = 40

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HarnessState":
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: copy.deepcopy(v) for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    def clone(self) -> "HarnessState":
        return copy.deepcopy(self)

    def extraction_policy_hash(self) -> str:
        # M0 atomic extraction is fixed and cached (rules=[] matches existing v3_atomic_w20_natdate cache hash)
        payload = json.dumps(
            {"version": EXTRACTION_PROMPT_VERSION, "rules": []},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def signature(self) -> str:
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]

    def effective_fusion_mode(self) -> str:
        """Ensure enabling lexical/structured views activates multi-view retrieval even before fusion_mode is set."""
        if not self.enable_lexical and not self.enable_structured:
            return "semantic_only"
        if self.fusion_mode in ("rrf", "weighted_sum", "first_found"):
            return self.fusion_mode
        return "first_found"


def default_h0() -> HarnessState:
    """Clean Standard Dense RAG baseline H_0 (Section 2.1)."""
    return HarnessState()


def gate1_static_harnesses() -> dict[str, HarnessState]:
    """6 deterministic static harnesses for Stage 0 Gate 1 capability-ceiling probe."""
    s0 = default_h0()

    s1 = s0.clone()
    s1.semantic_top_k = 20
    s1.max_context = 20
    s1.enable_lexical = True
    s1.keyword_top_k = 10
    s1.enable_structured = True
    s1.structured_top_k = 5
    s1.fusion_mode = "rrf"
    s1.weight_semantic = 1.5
    s1.weight_keyword = 0.8
    s1.weight_structured = 0.4
    s1.mmr_diversity_weight = 0.0

    # Concise YET semantically complete answering guidelines (step_then_concise, natural dates, zero false abstention)
    s2 = s1.clone()
    s2.answer_style = "step_then_concise"
    s2.reflective_rules = [
        "State the exact fact directly without verbose conversational filler, while keeping every essential detail so the answer stays semantically complete.",
        "Preserve exact named entities, titles, places, numbers, and wording from the context rather than paraphrasing them loosely.",
        "For temporal questions, write natural readable English dates (e.g., '21 December 2022', 'May 2023', '2022') anchored to memory timestamps; never use hyphenated ISO dates.",
        "When multiple items or reasons apply, list all supported items cleanly separated by commas without dropping any item.",
        "Combine clues across multiple retrieved memories for multi-hop or inferential questions and give the best-supported concise answer rather than refusing when clues exist.",
    ]

    # Deterministic M1 consolidation & A-MEM 1-hop linking (zero LLM extraction calls)
    s2b = s2.clone()
    s2b.enable_memory_consolidation = True
    s2b.dedup_sim_threshold = 0.92
    s2b.include_rich_provenance = True
    s2b.neighbor_link_hops = 1

    # Hybrid Gold-Free M2 Gate on top of S2b: (sim < 0.70) OR abstention OR conservative zero-evidence check
    s3 = s2b.clone()
    s3.enable_source_lookup = True
    s3.lookup_strictness = "conservative"
    s3.lookup_sim_threshold = 0.70
    s3.lookup_on_abstention = True
    s3.lookup_top_sessions = 2
    s3.lookup_max_turns_per_session = 40

    # Blindly turning on everything simultaneously (checks 7B cross-component interference)
    s4 = s3.clone()
    s4.enable_answer_verification = True
    s4.verification_mode = "strict"
    s4.enable_query_planning = True
    s4.planning_mode = "decompose"
    s4.max_subqs = 3
    s4.subq_top_k = 12
    s4.lookup_strictness = "strict"
    s4.chronological_sort = True

    return {
        "S0_H0": s0,
        "S1_Hybrid": s1,
        "S2_CleanPrompt": s2,
        "S2b_M1Consolidation": s2b,
        "S3_M2Lookup": s3,
        "S4_AllOn": s4,
    }


def _clean_rule_text(text: Any) -> str:
    s = " ".join(str(text or "").strip().split())
    words = s.split()
    if len(words) > 25:
        s = " ".join(words[:25])
    return s


def _validate_p1_rule_semantics(rule_text: str) -> str | None:
    m = P1_BANNED_JARGON_RE.search(rule_text)
    if m:
        return (
            f"P1 rule contains prohibited retrieval/system term '{m.group(0)}'. "
            "P1 rules must ONLY guide answering reasoning, completeness, faithfulness, and phrasing "
            "(never mention retrieval mechanisms like dense retrieval, BM25, top-k, vector, or RRF)."
        )
    m_meta = P1_META_INSTRUCTION_RE.search(rule_text)
    if m_meta:
        return (
            f"P1 rule starts with a meta-instruction prefix ('{m_meta.group(0)}'). "
            "Write a direct imperative answering guideline for the QA model (<=25 words), "
            "not a meta-command about adding/revising rules."
        )
    m_punct = P1_VACUOUS_PUNCT_RE.search(rule_text)
    if m_punct:
        return (
            f"P1 rule is a vacuous/distorting punctuation directive ('{m_punct.group(0)}'). "
            "Write a concrete answering reasoning, faithfulness, or completeness rule instead."
        )
    return None


def _apply_rule_op(
    rules: list[str],
    op_payload: dict[str, Any],
    label: str,
    *,
    is_p1: bool = False,
) -> tuple[list[str], str | None]:
    if not isinstance(op_payload, dict):
        return rules, f"{label} rule_op must be a dict"
    op = str(op_payload.get("op") or "").strip().lower()
    new_rules = list(rules)
    if op == "add_rule":
        txt = _clean_rule_text(op_payload.get("rule"))
        if not txt or len(txt.split()) < 3:
            return rules, f"{label} add_rule requires a non-empty rule (>=3 words)"
        if is_p1:
            jargon_err = _validate_p1_rule_semantics(txt)
            if jargon_err:
                return rules, jargon_err
        if len(new_rules) >= 6:
            return rules, f"{label} already has max 6 rules; use revise_rule or remove_rule"
        if txt.lower() in {r.lower() for r in new_rules}:
            return rules, f"{label} already contains an identical rule"
        new_rules.append(txt)
        return new_rules, None
    if op == "revise_rule":
        idx = op_payload.get("index")
        txt = _clean_rule_text(op_payload.get("rule"))
        if not isinstance(idx, int) or idx < 0 or idx >= len(new_rules):
            return rules, f"{label} revise_rule index {idx} out of range (len={len(new_rules)})"
        if not txt or len(txt.split()) < 3:
            return rules, f"{label} revise_rule requires a non-empty rule (>=3 words)"
        if is_p1:
            jargon_err = _validate_p1_rule_semantics(txt)
            if jargon_err:
                return rules, jargon_err
        new_rules[idx] = txt
        return new_rules, None
    if op == "remove_rule":
        idx = op_payload.get("index")
        if not isinstance(idx, int) or idx < 0 or idx >= len(new_rules):
            return rules, f"{label} remove_rule index {idx} out of range (len={len(new_rules)})"
        new_rules.pop(idx)
        return new_rules, None
    return rules, f"{label} invalid op '{op}' (must be add_rule, revise_rule, or remove_rule)"


def _coerce_domain_value(key: str, val: Any) -> tuple[bool, Any, str]:
    if key in FLOAT_RANGE_DOMAINS:
        lo, hi = FLOAT_RANGE_DOMAINS[key]
        try:
            fv = round(float(val), 3)
        except (TypeError, ValueError):
            return False, val, f"{key} must be a float in [{lo}, {hi}]"
        if lo <= fv <= hi:
            return True, fv, ""
        return False, val, f"{key}={fv} out of allowed range [{lo}, {hi}]"

    allowed = ALLOWED_DOMAINS.get(key)
    if allowed is None:
        return False, val, f"Unknown parameter '{key}'"

    if isinstance(val, str) and val.strip().lower() in ("none", "null", ""):
        val = None

    if val not in allowed:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            for candidate in allowed:
                if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
                    if abs(float(candidate) - float(val)) < 1e-6:
                        return True, candidate, ""
        if isinstance(val, str):
            low = val.strip().lower()
            if low == "true" and True in allowed:
                return True, True, ""
            if low == "false" and False in allowed:
                return True, False, ""
            try:
                num = float(low)
                for candidate in allowed:
                    if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
                        if abs(float(candidate) - num) < 1e-6:
                            return True, candidate, ""
            except ValueError:
                pass
        return False, val, f"{key}={val!r} not in allowed domain {sorted(allowed, key=lambda x: str(x))}"
    return True, val, ""


def validate_and_apply_patch(
    harness: HarnessState,
    active_caps: set[str] | list[str] | tuple[str, ...],
    patch: dict[str, Any],
    *,
    max_edits: int = 1,
) -> tuple[bool, HarnessState, str]:
    """Strictly validate an EDIT JSON proposal against active_caps and domain A_e."""
    active = set(active_caps)
    if not isinstance(patch, dict):
        return False, harness, "Patch must be a JSON object with an 'edits' list"
    edits = patch.get("edits")
    if not isinstance(edits, list) or len(edits) == 0:
        return False, harness, "'edits' must be a non-empty list of 1..max_edits items"
    if len(edits) > max_edits:
        return False, harness, f"Too many edits ({len(edits)} > max_edits={max_edits})"

    cand = harness.clone()
    seen_caps: set[str] = set()

    for idx, edit in enumerate(edits):
        if not isinstance(edit, dict):
            return False, harness, f"Edit #{idx} must be a JSON object"
        cap_id = str(edit.get("capability") or "").strip()
        if cap_id not in CAPABILITY_REGISTRY:
            return False, harness, f"Edit #{idx} unknown capability '{cap_id}'"
        if cap_id not in active:
            return False, harness, f"Edit #{idx} capability '{cap_id}' is NOT unlocked in E_t={sorted(active)}"
        if cap_id in seen_caps:
            return False, harness, f"Duplicate edit targeting capability '{cap_id}' in one round"
        seen_caps.add(cap_id)

        changes = edit.get("changes")
        if not isinstance(changes, dict) or not changes:
            return False, harness, f"Edit #{idx} ('{cap_id}') requires a non-empty 'changes' object"

        allowed_fields = CAPABILITY_FIELDS[cap_id]
        for k, v in changes.items():
            if k not in allowed_fields:
                return (
                    False,
                    harness,
                    f"Parameter '{k}' does not belong to capability '{cap_id}' (allowed: {sorted(allowed_fields)})",
                )

            if cap_id == "P1":
                if k == "rule_op":
                    new_rules, err = _apply_rule_op(cand.reflective_rules, v, "P1", is_p1=True)
                    if err:
                        return False, harness, err
                    cand.reflective_rules = new_rules
                elif k == "reflective_rules":
                    if not isinstance(v, list) or len(v) > 6:
                        return False, harness, "reflective_rules must be a list of <= 6 strings"
                    cleaned = [_clean_rule_text(r) for r in v if _clean_rule_text(r)]
                    for r in cleaned:
                        jargon_err = _validate_p1_rule_semantics(r)
                        if jargon_err:
                            return False, harness, jargon_err
                    cand.reflective_rules = cleaned
                continue

            ok, coerced, err = _coerce_domain_value(k, v)
            if not ok:
                return False, harness, err
            setattr(cand, k, coerced)

        # Auto-linkage: prevent silent no-ops when editing sub-params of toggle capabilities or R0 budget
        if cap_id == "R0":
            if (
                cand.effective_fusion_mode() == "semantic_only"
                and "semantic_top_k" in changes
                and "max_context" not in changes
                and cand.max_context < cand.semantic_top_k
            ):
                cand.max_context = min(cand.semantic_top_k, 25)
        elif cap_id == "R1":
            if (
                "structured_top_k" in changes
                and cand.structured_top_k > 0
                and "enable_structured" not in changes
            ):
                cand.enable_structured = True
            explicit_lex_off = ("enable_lexical" in changes and cand.enable_lexical is False)
            if not explicit_lex_off:
                cand.enable_lexical = True
                if "keyword_top_k" not in changes:
                    cand.keyword_top_k = max(cand.keyword_top_k, 10)
                elif cand.keyword_top_k <= 0:
                    cand.keyword_top_k = 10
                if "fusion_mode" not in changes and cand.fusion_mode not in ALLOWED_DOMAINS["fusion_mode"]:
                    cand.fusion_mode = "rrf"
                cand.semantic_top_k = max(cand.semantic_top_k, 20)
                cand.max_context = max(cand.max_context, 20)
                if "weight_semantic" not in changes:
                    cand.weight_semantic = 1.5
                if "weight_keyword" not in changes:
                    cand.weight_keyword = 0.8
                if "weight_structured" not in changes:
                    cand.weight_structured = 0.4
            else:
                cand.keyword_top_k = 0
                if not cand.enable_structured:
                    cand.structured_top_k = 0
                    cand.fusion_mode = "semantic_only"
                else:
                    if "fusion_mode" not in changes and cand.fusion_mode not in ALLOWED_DOMAINS["fusion_mode"]:
                        cand.fusion_mode = "rrf"
                    cand.semantic_top_k = max(cand.semantic_top_k, 20)
                    cand.max_context = max(cand.max_context, 20)
                    if "weight_semantic" not in changes:
                        cand.weight_semantic = 1.5
                    if "weight_keyword" not in changes:
                        cand.weight_keyword = 0.8
                    if "weight_structured" not in changes:
                        cand.weight_structured = 0.4
            if cand.enable_structured and cand.structured_top_k == 0:
                cand.structured_top_k = 5
            elif not cand.enable_structured:
                cand.structured_top_k = 0
        elif cap_id == "R2":
            if not ("enable_query_planning" in changes and cand.enable_query_planning is False):
                cand.enable_query_planning = True
        elif cap_id == "P2":
            if not ("enable_answer_verification" in changes and cand.enable_answer_verification is False):
                cand.enable_answer_verification = True
        elif cap_id == "M1":
            explicit_m1_off = (
                "enable_memory_consolidation" in changes
                and cand.enable_memory_consolidation is False
            )
            if not explicit_m1_off:
                cand.enable_memory_consolidation = True
                if (
                    cand.dedup_sim_threshold >= 1.0
                    and not cand.include_rich_provenance
                    and cand.neighbor_link_hops == 0
                ):
                    cand.dedup_sim_threshold = 0.92
                    cand.include_rich_provenance = False
                    cand.neighbor_link_hops = 1
            else:
                cand.dedup_sim_threshold = 1.0
                cand.include_rich_provenance = False
                cand.neighbor_link_hops = 0
        elif cap_id == "M2":
            if not ("enable_source_lookup" in changes and cand.enable_source_lookup is False):
                cand.enable_source_lookup = True

    if cand.max_context > 30:
        return False, harness, "max_context must be <= 30"

    if cand.signature() == harness.signature():
        return False, harness, "Patch is a no-op (produces identical HarnessState)"

    return True, cand, ""


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    mode: str
    initial_caps: tuple[str, ...]
    registry_pool: tuple[str, ...]
    use_priority_hint: bool
    description: str


def _pool_excluding(*excluded: str) -> tuple[str, ...]:
    ex = set(excluded)
    return tuple(c for c in ALL_CAPABILITIES if c not in ex)


ARM_SPECS: dict[str, ArmSpec] = {
    "dynamic_hint": ArmSpec(
        arm_id="dynamic_hint",
        mode="dynamic_hint",
        initial_caps=E0_CAPABILITIES,
        registry_pool=ALL_CAPABILITIES,
        use_priority_hint=True,
        description="Full EvoSpace: Exploit-Before-Expand diagnostic admission + priority_hint.",
    ),
    "dynamic_no_hint": ArmSpec(
        arm_id="dynamic_no_hint",
        mode="dynamic_no_hint",
        initial_caps=E0_CAPABILITIES,
        registry_pool=ALL_CAPABILITIES,
        use_priority_hint=False,
        description="Exploit-Before-Expand diagnostic admission with priority_hint=None.",
    ),
    "scheduled_no_hint": ArmSpec(
        arm_id="scheduled_no_hint",
        mode="scheduled_no_hint",
        initial_caps=E0_CAPABILITIES,
        registry_pool=ALL_CAPABILITIES,
        use_priority_hint=False,
        description="Fixed schedule R1->P1->M1->M2->R2->P2 (R7 keep) with priority_hint=None.",
    ),
    "scheduled_hint": ArmSpec(
        arm_id="scheduled_hint",
        mode="scheduled_hint",
        initial_caps=E0_CAPABILITIES,
        registry_pool=ALL_CAPABILITIES,
        use_priority_hint=True,
        description="Fixed schedule R1->P1->M1->M2->R2->P2 (R7 keep) with priority_hint=e_new.",
    ),
    "random": ArmSpec(
        arm_id="random",
        mode="random",
        initial_caps=E0_CAPABILITIES,
        registry_pool=ALL_CAPABILITIES,
        use_priority_hint=False,
        description="Budget-matched seeded random admission without diagnosis.",
    ),
    "full": ArmSpec(
        arm_id="full",
        mode="full",
        initial_caps=ALL_CAPABILITIES,
        registry_pool=ALL_CAPABILITIES,
        use_priority_hint=False,
        description="All 8 capabilities (2+6) active from R1 (tests search-space paradox).",
    ),
    "limited": ArmSpec(
        arm_id="limited",
        mode="limited",
        initial_caps=E0_CAPABILITIES,
        registry_pool=E0_CAPABILITIES,
        use_priority_hint=False,
        description="Permanently locked to E_0 = {R0, P0} (Fixed-Space control).",
    ),
    "gepa_prompt_only": ArmSpec(
        arm_id="gepa_prompt_only",
        mode="gepa_prompt_only",
        initial_caps=("P0", "P1"),
        registry_pool=("P0", "P1"),
        use_priority_hint=False,
        description="Reflective prompt evolution baseline (M=M0, R=R0 fixed, P0+P1 evolved).",
    ),
    "all_on": ArmSpec(
        arm_id="all_on",
        mode="all_on",
        initial_caps=ALL_CAPABILITIES,
        registry_pool=ALL_CAPABILITIES,
        use_priority_hint=False,
        description="Static all-capabilities-enabled control (zero evolution).",
    ),
    "wo_mlookup": ArmSpec(
        arm_id="wo_mlookup",
        mode="dynamic_hint",
        initial_caps=E0_CAPABILITIES,
        registry_pool=_pool_excluding("M2"),
        use_priority_hint=True,
        description="Component ablation: EvoSpace without M2 (evidence_gated_source_lookup).",
    ),
    "wo_memory": ArmSpec(
        arm_id="wo_memory",
        mode="dynamic_hint",
        initial_caps=E0_CAPABILITIES,
        registry_pool=_pool_excluding("M1", "M2"),
        use_priority_hint=True,
        description="Component ablation: EvoSpace without M1 and M2 (pure R + P).",
    ),
    "wo_prompt": ArmSpec(
        arm_id="wo_prompt",
        mode="dynamic_hint",
        initial_caps=E0_CAPABILITIES,
        registry_pool=_pool_excluding("P1", "P2"),
        use_priority_hint=True,
        description="Component ablation: EvoSpace without P1 and P2.",
    ),
    "wo_retrieval": ArmSpec(
        arm_id="wo_retrieval",
        mode="dynamic_hint",
        initial_caps=E0_CAPABILITIES,
        registry_pool=_pool_excluding("R1", "R2"),
        use_priority_hint=True,
        description="Component ablation: EvoSpace without R1 and R2.",
    ),
}


def format_capability_menu(cap_ids: list[str] | set[str] | tuple[str, ...]) -> str:
    """Compact schema summary for 7B/8B meta-prompts."""
    lines = []
    for cid in sorted(cap_ids, key=lambda x: ALL_CAPABILITIES.index(x) if x in ALL_CAPABILITIES else 99):
        spec = CAPABILITY_REGISTRY[cid]
        params = ", ".join(f"{k}: {v}" for k, v in spec.params_schema.items())
        lines.append(f"- {cid} [{spec.component}] {spec.name}: {spec.summary} Params: {{{params}}}")
    return "\n".join(lines)
