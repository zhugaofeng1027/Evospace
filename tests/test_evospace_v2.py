"""Fast offline unit & zero-leakage tests for EvoSpace v2 (ACL 2027).

Asserts all Stage 0, Section 7, and Round-2..Round-5 invariants:
1. Zero prohibited legacy hacks, generic M0 window=20, exact v3 cache hash parity (59f60e68eaeb),
   natural English dates, zero false-abstention nudge, 6-probe Gate 1 (incl. S2b_M1Consolidation).
2. Symmetric 2+6 capability registry O, deterministic M1 consolidation auto-linkage, R1/R2/P2/M2 auto-linkage,
   R0 semantic_top_k -> max_context sync, P1 jargon/meta-instruction/vacuous-punctuation validators.
3. Unit Test A: M1 within-session cosine dedup (NEVER merges across sessions), rich provenance header
   (no duplicate timestamp), A-MEM 1-hop temporal + cross-session entity neighbor linking without evicting primary hits.
4. Unit Test B: Noise-resistant Val acceptance gate (dVal=+0.48 reject, +0.85 accept, +0.55 & dTrain=+0.60 accept,
   M2 val_escalation <= 0.40) + P1 meta-instruction regex block.
5. Unit Test C: Capability-level saturation in META-EVOLVE (M1 rollback does NOT skip unopened M2 when dom=M;
   redirect triggers only on true component exhaustion or 2 consecutive same-component expands).
6. Exact Memory-R1 token F1 & BLEU-1 parity.
7. Strict per-conversation isolation + gold-free hybrid M2 + strict single/pair-memory attribution.
8. R1 lexical view activates cleanly even when fusion_mode='semantic_only' and semantic_top_k == max_context.
9. Global seen_harness_signatures blocks reverting to R0 + hard priority_hint enforcement in dynamic_hint.
10. Strict ZERO test leakage + Exploit-Before-Expand R1 forced keep + zero LLM re-extraction on M1.
"""

from __future__ import annotations

import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from evospace.evospace_v2.capabilities import (
    ALL_CAPABILITIES,
    ARM_SPECS,
    CAPABILITY_REGISTRY,
    E0_CAPABILITIES,
    EXTRACTION_PROMPT_VERSION,
    SCHEDULED_ORDER,
    HarnessState,
    default_h0,
    gate1_static_harnesses,
    validate_and_apply_patch,
)
from evospace.evospace_v2.data_splits import (
    ConversationRecord,
    InferenceQuery,
    QAItem,
    SessionRecord,
    SplitBundle,
)
from evospace.evospace_v2.evolver import (
    _evaluate_acceptance_gate,
    _meta_evolve_step,
    _propose_edit_step,
    evaluate_frozen_harness,
    evolve_arm,
)
from evospace.evospace_v2.harness_runner import (
    ConversationMemoryStore,
    GENERIC_EXTRACTION_PROMPT,
    QueryEvalResult,
    SplitEvalSummary,
    _build_answer_messages,
    _expand_amem_neighbors,
    _format_reader_context,
    _segment_turns,
    consolidate_within_session_memories,
    evaluate_split,
    retrieve_for_query,
    run_gold_free_source_lookup,
)
from evospace.evospace_v2.llm_client import LLMClient, UsageLedger
from evospace.evospace_v2.scoring import mr1_bleu1, mr1_token_f1
from evospace.evospace_v2.trace_miner import (
    RollbackRecord,
    _max_memory_coverage,
    compute_bottleneck_attribution,
)
from evospace.multi_retriever import MultiViewIndex


class FakeEmbedder:
    """Deterministic bag-of-word-hash 768-dim normalized embedder for offline tests."""

    dim = 768

    def encode(self, texts: list[str], show_progress_bar: bool = False, normalize_embeddings: bool = True, **kwargs):
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", str(t).lower()):
                h = hash(tok) % self.dim
                vecs[i, h] += 1.0
            norm = float(np.linalg.norm(vecs[i]))
            if norm > 0 and normalize_embeddings:
                vecs[i] /= norm
        return vecs


def _make_synthetic_splits() -> tuple[SplitBundle, SplitBundle, SplitBundle]:
    def _conv(cid: str, city: str, pet: str, date_str: str) -> tuple[ConversationRecord, list[QAItem]]:
        s1 = SessionRecord(
            session_id=f"{cid}::session_1",
            conv_id=cid,
            session_key="session_1",
            date_str=date_str,
            turns=(
                {"dia_id": "D1:1", "speaker": "Alice", "text": f"I moved to {city} on {date_str}."},
                {"dia_id": "D1:2", "speaker": "Bob", "text": f"Nice! Does your dog {pet} like {city}?"},
            ),
        )
        s2 = SessionRecord(
            session_id=f"{cid}::session_2",
            conv_id=cid,
            session_key="session_2",
            date_str="10 June, 2023",
            turns=(
                {"dia_id": "D2:1", "speaker": "Alice", "text": f"{pet} loves the park in {city}."},
            ),
        )
        rec = ConversationRecord(conv_id=cid, speaker_a="Alice", speaker_b="Bob", sessions=(s1, s2))
        qas = [
            QAItem(qid=f"{cid}-0", conv_id=cid, question="Where did Alice move?", answer=city, category=4),
            QAItem(qid=f"{cid}-1", conv_id=cid, question="What is Alice's dog's name?", answer=pet, category=1),
        ]
        return rec, qas

    c_tr, q_tr = _conv("conv-26", "Kyoto", "Mochi", "5 May 2023")
    c_va, q_va = _conv("conv-30", "Osaka", "Kuma", "7 May 2023")
    c_te, q_te = _conv("conv-41", "Sapporo", "Yuki", "9 May 2023")

    return (
        SplitBundle(name="train", conversations={"conv-26": c_tr}, qas=q_tr),
        SplitBundle(name="val", conversations={"conv-30": c_va}, qas=q_va),
        SplitBundle(name="test", conversations={"conv-41": c_te}, qas=q_te),
    )


def _mock_transport_factory(recorded_payloads: list[dict[str, Any]]):
    edit_turn = {"n": 0}

    def _transport(payload: dict[str, Any]) -> dict[str, Any]:
        recorded_payloads.append(payload)
        msgs = payload["messages"]
        sys_txt = msgs[0]["content"]
        user_txt = msgs[-1]["content"]

        if "memory extractor" in sys_txt.lower():
            mems = []
            for line in user_txt.splitlines():
                if line.startswith("[D"):
                    text = line.split("]: ", 1)[-1] if "]: " in line else line
                    mems.append(
                        {
                            "content": text,
                            "keywords": ["moved", "dog", "park"],
                            "timestamp": "5 May 2023",
                            "location": None,
                            "persons": ["Alice", "Bob"],
                            "entities": [],
                            "topic": "life",
                        }
                    )
            content = json.dumps({"memories": mems})
        elif "direct evidence for a question" in sys_txt.lower():
            if "dog" in user_txt.lower():
                content = json.dumps({"evidence_found": False, "verdict": "INSUFFICIENT", "missing_info": "dog name"})
            else:
                content = json.dumps({"evidence_found": True, "verdict": "SUFFICIENT", "missing_info": ""})
        elif "route questions to conversation sessions" in sys_txt.lower():
            m = re.search(r'"session_id":\s*"([^"]+)"', user_txt)
            sid = m.group(1) if m else "conv-26::session_1"
            content = json.dumps([{"session_id": sid, "confidence": 0.9, "rationale": "direct match"}])
        elif "verbatim evidence from dialogue" in sys_txt.lower():
            m = re.search(r"your dog (\w+)", user_txt)
            pet = m.group(1) if m else "Mochi"
            content = json.dumps({"facts": [{"content": f"Alice's dog is named {pet}.", "timestamp": "5 May 2023"}]})
        elif "memory-grounded qa assistant" in sys_txt.lower():
            ans = "Unknown"
            if "where did alice move" in user_txt.lower():
                for city in ("Kyoto", "Osaka", "Sapporo"):
                    if city in user_txt:
                        ans = city
                        break
            elif "dog" in user_txt.lower():
                for pet in ("Mochi", "Kuma", "Yuki"):
                    if pet in user_txt:
                        ans = pet
                        break
            content = json.dumps({"answer": ans})
        elif "verify draft answers" in sys_txt.lower():
            m = re.search(r"Draft Answer:\s*(.+)", user_txt)
            draft = m.group(1).strip() if m else "Unknown"
            content = json.dumps({"revised": False, "answer": draft})
        elif "targeted retrieval sub-queries" in sys_txt.lower():
            content = json.dumps({"sub_queries": ["Alice moved city", "Alice dog name"]})
        elif "diagnose agent memory" in sys_txt.lower():
            content = json.dumps(
                {
                    "dominant_component": "R",
                    "mined_failure_patterns": ["Missing specific keyword matches"],
                    "evidence_summary": "Retrieval gap dominates failures.",
                    "confidence": 0.85,
                }
            )
        elif "progressive capability admission" in sys_txt.lower():
            m = re.findall(r'"id":\s*"([RPM][0-4])"', user_txt)
            if m:
                content = json.dumps({"decision": "expand", "admitted_capability": m[0], "rationale": "Admit next aligned capability"})
            else:
                content = json.dumps({"decision": "keep", "admitted_capability": None, "rationale": "All unlocked"})
        elif "structured harness edits" in sys_txt.lower():
            edit_turn["n"] += 1
            n = edit_turn["n"]
            full_prompt = "\n".join(m["content"] for m in msgs)
            hm = re.search(r"MANDATORY PRIORITY HINT:.*target capability '([RPM][0-4])'", full_prompt)
            hint_cap = hm.group(1) if hm else None
            if hint_cap == "R1":
                patch = {"edits": [{"capability": "R1", "changes": {"enable_lexical": True, "keyword_top_k": 12, "fusion_mode": "rrf"}}], "rationale": "Obey hint R1"}
            elif hint_cap == "R2":
                patch = {"edits": [{"capability": "R2", "changes": {"enable_query_planning": True, "planning_mode": "decompose"}}], "rationale": "Obey hint R2"}
            elif hint_cap == "P1":
                patch = {"edits": [{"capability": "P1", "changes": {"rule_op": {"op": "add_rule", "rule": f"Keep exact wording concise number {n}."}}}], "rationale": "Obey hint P1"}
            elif hint_cap == "P2":
                patch = {"edits": [{"capability": "P2", "changes": {"enable_answer_verification": True, "verification_mode": "conservative"}}], "rationale": "Obey hint P2"}
            elif hint_cap == "M1":
                patch = {"edits": [{"capability": "M1", "changes": {"enable_memory_consolidation": True}}], "rationale": "Obey hint M1"}
            elif hint_cap == "M2":
                patch = {"edits": [{"capability": "M2", "changes": {"enable_source_lookup": True, "lookup_sim_threshold": 0.70}}], "rationale": "Obey hint M2"}
            else:
                vals = [15, 20, 25, 30, 5]
                k = vals[n % len(vals)]
                patch = {"edits": [{"capability": "R0", "changes": {"semantic_top_k": k, "max_context": k}}], "rationale": f"Adjust dense budget to {k}"}
            content = json.dumps(patch)
        elif "CORRECT" in user_txt and "WRONG" in user_txt:
            content = json.dumps({"label": "CORRECT"})
        else:
            content = json.dumps({"ok": True})

        return {
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
        }

    return _transport


def test_no_prohibited_legacy_hacks_natural_dates_and_no_abstention_nudge():
    """Hard ban check + natural date enforcement + zero false-abstention nudge."""
    pkg_dir = Path(__file__).resolve().parent.parent / "evospace" / "evospace_v2"
    banned_patterns = [
        r"\bevolution_cookbook\b",
        r"\bmaturation_round\b",
        r"\bevolved_config\b",
        r"\blocomo_cat[1-5]_",
        r"_force_scoped_target_context",
        r"query_scoped_targeting\s*=\s*True",
    ]
    for py_file in pkg_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        for pat in banned_patterns:
            assert not re.search(pat, text), f"Banned legacy pattern {pat!r} found in {py_file.name}"
    assert "evospace.evolution_cookbook" not in sys.modules
    assert EXTRACTION_PROMPT_VERSION == "v3_atomic_w20_natdate"
    # Verify exact cache hash parity with existing v3_atomic_w20_natdate disk cache on Reitaku2!
    assert default_h0().extraction_policy_hash()[:12] == "59f60e68eaeb"
    assert "YYYY-MM-DD" not in GENERIC_EXTRACTION_PROMPT
    for banned_word in ("locomo", "joanna", "nate", "tilly", "caroline", "melanie"):
        assert not re.search(rf"\b{banned_word}\b", GENERIC_EXTRACTION_PROMPT, re.IGNORECASE)

    # Verify P0 and S2 never tell 7B to reply 'Not mentioned' and step_then_concise guides open-ended answers
    iq = InferenceQuery(qid="q1", conv_id="c1", question="When did Alice move?")
    for style in ("concise", "extractive_span", "step_then_concise"):
        h = default_h0()
        h.answer_style = style
        msgs = _build_answer_messages(iq, "[Context 1] Alice moved in May 2023.", h)
        assert "not mentioned" not in msgs[1]["content"].lower()
        if style == "step_then_concise":
            assert "open-ended or inferential questions" in msgs[1]["content"].lower()
    g1 = gate1_static_harnesses()
    assert list(g1.keys()) == [
        "S0_H0",
        "S1_Hybrid",
        "S2_CleanPrompt",
        "S2b_M1Consolidation",
        "S3_M2Lookup",
        "S4_AllOn",
    ]
    assert g1["S0_H0"].answer_style == "concise"
    assert g1["S1_Hybrid"].answer_style == "concise"
    for probe in ("S2_CleanPrompt", "S2b_M1Consolidation", "S3_M2Lookup", "S4_AllOn"):
        assert g1[probe].answer_style == "step_then_concise"
    assert g1["S2b_M1Consolidation"].enable_memory_consolidation is True
    assert g1["S2b_M1Consolidation"].dedup_sim_threshold == 0.92
    assert g1["S2b_M1Consolidation"].include_rich_provenance is True
    assert g1["S2b_M1Consolidation"].neighbor_link_hops == 1
    assert g1["S3_M2Lookup"].enable_memory_consolidation is True
    assert g1["S3_M2Lookup"].enable_source_lookup is True
    assert all("not mentioned" not in r.lower() for r in g1["S2_CleanPrompt"].reflective_rules)

    turns_45 = tuple({"text": f"t{i}"} for i in range(45))
    wins = _segment_turns(turns_45)
    assert len(wins) == 3 and len(wins[0]) == 20 and len(wins[1]) == 20


def test_capability_registry_2plus6_auto_linkage_and_r0_sync():
    # Symmetric 2 + 6 registry check
    assert len(CAPABILITY_REGISTRY) == 8
    assert set(E0_CAPABILITIES) == {"R0", "P0"}
    pool_caps = [c for c in ALL_CAPABILITIES if c not in E0_CAPABILITIES]
    assert len(pool_caps) == 6
    assert sorted(CAPABILITY_REGISTRY[c].component for c in pool_caps) == ["M", "M", "P", "P", "R", "R"]
    assert SCHEDULED_ORDER == ("R1", "P1", "M1", "M2", "R2", "P2")

    h0 = default_h0()
    assert h0.lookup_sim_threshold == 0.70
    assert h0.lookup_strictness == "conservative"

    # Fix 2A + Round 6 Patch #2: Toggle-capability sub-parameter edits auto-enable main switch (zero silent no-ops!)
    ok, cand_r1, err = validate_and_apply_patch(
        h0, ["R0", "P0", "R1"],
        {"edits": [{"capability": "R1", "changes": {"mmr_diversity_weight": 0.3}}]},
        max_edits=1,
    )
    assert ok, err
    assert cand_r1.enable_lexical is True
    assert cand_r1.keyword_top_k == 10
    assert cand_r1.semantic_top_k == 20
    assert cand_r1.max_context == 20
    assert cand_r1.fusion_mode == "rrf"
    assert cand_r1.weight_semantic == 1.5
    assert cand_r1.weight_keyword == 0.8
    assert cand_r1.weight_structured == 0.4
    assert cand_r1.mmr_diversity_weight == 0.3

    ok, cand_r2, err = validate_and_apply_patch(
        h0, ["R0", "P0", "R2"],
        {"edits": [{"capability": "R2", "changes": {"subq_top_k": 15}}]},
        max_edits=1,
    )
    assert ok, err
    assert cand_r2.enable_query_planning is True and cand_r2.subq_top_k == 15

    ok, cand_p2, err = validate_and_apply_patch(
        h0, ["R0", "P0", "P2"],
        {"edits": [{"capability": "P2", "changes": {"verification_mode": "strict"}}]},
        max_edits=1,
    )
    assert ok, err
    assert cand_p2.enable_answer_verification is True and cand_p2.verification_mode == "strict"

    ok, cand_m1_default, err = validate_and_apply_patch(
        h0, ["R0", "P0", "M1"],
        {"edits": [{"capability": "M1", "changes": {"enable_memory_consolidation": True}}]},
        max_edits=1,
    )
    assert ok, err
    assert cand_m1_default.enable_memory_consolidation is True
    assert cand_m1_default.dedup_sim_threshold == 0.92
    assert cand_m1_default.include_rich_provenance is False
    assert cand_m1_default.neighbor_link_hops == 1

    ok, cand_m1_sub, err = validate_and_apply_patch(
        h0, ["R0", "P0", "M1"],
        {"edits": [{"capability": "M1", "changes": {"dedup_sim_threshold": 0.88}}]},
        max_edits=1,
    )
    assert ok, err
    assert cand_m1_sub.enable_memory_consolidation is True
    assert cand_m1_sub.dedup_sim_threshold == 0.88
    assert cand_m1_sub.include_rich_provenance is False
    assert cand_m1_sub.neighbor_link_hops == 0

    ok, cand_m2, err = validate_and_apply_patch(
        h0, ["R0", "P0", "M2"],
        {"edits": [{"capability": "M2", "changes": {"lookup_sim_threshold": 0.66}}]},
        max_edits=1,
    )
    assert ok, err
    assert cand_m2.enable_source_lookup is True and cand_m2.lookup_sim_threshold == 0.66

    # Disallowed M2 threshold / strictness rejected
    ok, _, _ = validate_and_apply_patch(
        h0, ["R0", "P0", "M2"],
        {"edits": [{"capability": "M2", "changes": {"enable_source_lookup": True, "lookup_sim_threshold": 0.55}}]},
        max_edits=1,
    )
    assert not ok
    ok, _, _ = validate_and_apply_patch(
        h0, ["R0", "P0", "M2"],
        {"edits": [{"capability": "M2", "changes": {"enable_source_lookup": True, "lookup_strictness": "strict"}}]},
        max_edits=1,
    )
    assert not ok

    # Fix 2B: R0 semantic_top_k auto-syncs max_context in semantic_only mode
    ok, cand_r0_15, err = validate_and_apply_patch(
        h0, ["R0", "P0"],
        {"edits": [{"capability": "R0", "changes": {"semantic_top_k": 15}}]},
        max_edits=1,
    )
    assert ok, err
    assert cand_r0_15.semantic_top_k == 15 and cand_r0_15.max_context == 15

    ok, cand_r0_30, err = validate_and_apply_patch(
        h0, ["R0", "P0"],
        {"edits": [{"capability": "R0", "changes": {"semantic_top_k": 30}}]},
        max_edits=1,
    )
    assert ok, err
    assert cand_r0_30.semantic_top_k == 30 and cand_r0_30.max_context == 25

    # Explicit max_context in R0 is respected
    ok, cand_r0_exp, err = validate_and_apply_patch(
        h0, ["R0", "P0"],
        {"edits": [{"capability": "R0", "changes": {"semantic_top_k": 20, "max_context": 15}}]},
        max_edits=1,
    )
    assert ok, err
    assert cand_r0_exp.semantic_top_k == 20 and cand_r0_exp.max_context == 15

    # Reject > max_edits=1
    ok, _, err = validate_and_apply_patch(
        h0,
        ["R0", "P0"],
        {
            "edits": [
                {"capability": "R0", "changes": {"semantic_top_k": 20}},
                {"capability": "P0", "changes": {"answer_style": "extractive_span"}},
            ]
        },
        max_edits=1,
    )
    assert not ok and "max_edits=1" in err

    # Regex-ban retrieval/system jargon inside P1 rules
    for bad_rule in (
        "Use dense retrieval results for critical information.",
        "Apply BM25 top-k keywords before answering.",
        "Use RRF and vector embeddings for multi-hop.",
    ):
        ok, _, err = validate_and_apply_patch(
            h0,
            ["R0", "P0", "P1"],
            {"edits": [{"capability": "P1", "changes": {"rule_op": {"op": "add_rule", "rule": bad_rule}}}]},
            max_edits=1,
        )
        assert not ok and "prohibited retrieval/system term" in err


def _materialize_mem_from_dict(m: dict[str, Any], score: float = 1.0):
    from evospace.multi_retriever import RetrievedMemory
    return RetrievedMemory(
        content=m.get("content", ""),
        score=score,
        persons=list(m.get("persons") or []),
        timestamp=m.get("timestamp"),
        location=m.get("location"),
        entities=list(m.get("entities") or []),
        topic=m.get("topic"),
        source="semantic",
        session_id=m.get("session_id"),
    )


def test_unit_a_m1_within_session_dedup_provenance_and_amem_linking():
    """Unit Test A: M1 within-session cosine dedup (ZERO cross-session merge), rich provenance, A-MEM linking."""
    mems = [
        # Session 1: two near-duplicate memories -> MUST merge, keeping longer content + union metadata
        {
            "content": "Alice visited Kyoto.",
            "session_id": "c1::s1",
            "timestamp": "5 May 2023",
            "persons": ["Alice"],
            "entities": ["Kyoto"],
            "keywords": ["visited"],
            "topic": "travel",
        },
        {
            "content": "Alice visited Kyoto with her friend Bob in spring.",
            "session_id": "c1::s1",
            "timestamp": "5 May 2023",
            "persons": ["Alice", "Bob"],
            "entities": ["Kyoto"],
            "keywords": ["spring", "trip"],
            "topic": "travel",
        },
        # Session 1: distinct temporal neighbor right after (idx=1 after dedup)
        {
            "content": "Alice bought a green ceramic teapot at a temple market.",
            "session_id": "c1::s1",
            "timestamp": "5 May 2023",
            "persons": ["Alice"],
            "entities": ["ceramic teapot"],
            "keywords": ["market"],
            "topic": "shopping",
        },
        # Session 2: IDENTICAL embedding/content to Session 1 -> MUST NOT merge across sessions!
        {
            "content": "Alice visited Kyoto with her friend Bob in spring.",
            "session_id": "c1::s2",
            "timestamp": "12 June 2023",
            "persons": ["Alice", "Bob"],
            "entities": ["Kyoto"],
            "keywords": ["return"],
            "topic": "travel",
        },
        # Session 3: Cross-session entity link sharing "Kyoto" with high query sim (>= 0.55)
        {
            "content": "Bob recommended a quiet ramen shop in Kyoto.",
            "session_id": "c1::s3",
            "timestamp": "20 July 2023",
            "persons": ["Bob"],
            "entities": ["Kyoto", "ramen shop"],
            "keywords": ["ramen"],
            "topic": "food",
        },
    ]
    embs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.99, 0.141067, 0.0, 0.0],  # cosine with mem0 = 0.99 >= 0.92 (SAME session c1::s1 -> MERGE!)
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],        # cosine with mem0 = 1.00, DIFFERENT session c1::s2 -> NEVER MERGE!
            [0.8, 0.6, 0.0, 0.0],        # cosine with query [1,0,0,0] = 0.80 >= 0.55 (cross-session link!)
        ],
        dtype=np.float32,
    )
    deduped = consolidate_within_session_memories(mems, embs, dedup_sim_threshold=0.92)
    assert len(deduped) == 4, f"Expected 4 memories (merged only within c1::s1), got {len(deduped)}"
    assert deduped[0]["session_id"] == "c1::s1"
    assert "with her friend Bob in spring" in deduped[0]["content"]
    assert set(deduped[0]["persons"]) == {"Alice", "Bob"}
    assert {"visited", "spring", "trip"} <= set(deduped[0]["keywords"])
    # Cross-session s2 entry MUST survive intact!
    assert deduped[2]["session_id"] == "c1::s2"

    h_m1 = default_h0()
    h_m1.enable_memory_consolidation = True
    h_m1.include_rich_provenance = True
    h_m1.neighbor_link_hops = 1
    h_m1.max_context = 1  # only 1 primary hit -> A-MEM linking must append neighbors WITHOUT evicting primary hit!

    class ControlledEmbedder:
        dim = 4
        def encode(self, texts: list[str], **kwargs):
            out = np.zeros((len(texts), 4), dtype=np.float32)
            for i, t in enumerate(texts):
                tl = t.lower()
                if "ramen" in tl:
                    out[i] = [0.8, 0.6, 0.0, 0.0]
                elif "teapot" in tl:
                    out[i] = [0.0, 1.0, 0.0, 0.0]
                else:
                    out[i] = [1.0, 0.0, 0.0, 0.0]
            return out

    idx = MultiViewIndex(deduped, embedder=ControlledEmbedder())
    iq = InferenceQuery(qid="q1", conv_id="c1", question="Where did Alice visit Kyoto?")
    primary_only = [_materialize_mem_from_dict(deduped[0], score=1.0)]
    expanded = _expand_amem_neighbors(iq.question, primary_only, idx, h_m1)
    assert expanded[0].content == deduped[0]["content"] and expanded[0].session_id == "c1::s1"
    assert len(expanded) >= 3
    neighbor_contents = [h.content for h in expanded[1:]]
    assert any("ceramic teapot" in c for c in neighbor_contents)
    assert any(h.session_id in ("c1::s2", "c1::s3") for h in expanded[1:])

    ctx_str = _format_reader_context(expanded, h_m1)
    assert "[5 May 2023 | Alice, Bob]" in ctx_str
    assert "Session " not in ctx_str and "Entities:" not in ctx_str and "Topic:" not in ctx_str
    dup_ts_mem = _materialize_mem_from_dict(
        {
            "content": "Alice visited Kyoto on 5 May 2023.",
            "session_id": "c1::s1",
            "timestamp": "5 May 2023",
            "persons": ["Alice"],
            "topic": "travel",
        },
        score=1.0,
    )
    ctx_nodup = _format_reader_context([dup_ts_mem], h_m1)
    assert ctx_nodup.count("5 May 2023") == 1
    assert "[Alice]" in ctx_nodup
    no_persons_mem = _materialize_mem_from_dict(
        {
            "content": "A lantern festival took place downtown.",
            "session_id": "c1::s1",
            "timestamp": "10 June 2023",
            "persons": [],
            "topic": "event",
        },
        score=1.0,
    )
    ctx_ts_only = _format_reader_context([no_persons_mem], h_m1)
    assert "[10 June 2023]" in ctx_ts_only and "|" not in ctx_ts_only


def test_unit_b_noise_resistant_val_gate_and_p1_meta_blocker():
    """Unit Test B: Noise-resistant Val acceptance gate + P1 meta-instruction regex interception."""
    ok, reasons, acc_reason, ddev = _evaluate_acceptance_gate(
        cur_train_f1=0.3500, cand_train_f1=0.3520,
        cur_val_f1=0.4400, cand_val_f1=0.4448,
        train_regression_tol=0.02, m2_enabled=False, cand_val_escalation=0.0,
    )
    assert not ok and acc_reason == "" and ddev < 0.80 and any("val_gain_below_noise_floor" in r for r in reasons)

    ok, reasons, acc_reason, ddev = _evaluate_acceptance_gate(
        cur_train_f1=0.3500, cand_train_f1=0.3480,
        cur_val_f1=0.4400, cand_val_f1=0.4485,
        train_regression_tol=0.02, m2_enabled=False, cand_val_escalation=0.0,
    )
    assert ok and reasons == [] and acc_reason == "val_gain" and ddev >= 0.0

    ok, reasons, acc_reason, _ = _evaluate_acceptance_gate(
        cur_train_f1=0.3500, cand_train_f1=0.3560,
        cur_val_f1=0.4400, cand_val_f1=0.4455,
        train_regression_tol=0.02, m2_enabled=False, cand_val_escalation=0.0,
    )
    assert ok and reasons == [] and acc_reason == "dual_gain"

    ok, _, acc_reason, _ = _evaluate_acceptance_gate(
        cur_train_f1=0.3500, cand_train_f1=0.3510,
        cur_val_f1=0.4400, cand_val_f1=0.4455,
        train_regression_tol=0.02, m2_enabled=False, cand_val_escalation=0.0,
    )
    assert not ok and acc_reason == ""

    ok_38, _, acc_38, _ = _evaluate_acceptance_gate(
        cur_train_f1=0.35, cand_train_f1=0.36,
        cur_val_f1=0.44, cand_val_f1=0.45,
        train_regression_tol=0.02, m2_enabled=True, cand_val_escalation=0.38,
    )
    ok_42, reasons_42, acc_42, _ = _evaluate_acceptance_gate(
        cur_train_f1=0.35, cand_train_f1=0.36,
        cur_val_f1=0.44, cand_val_f1=0.45,
        train_regression_tol=0.02, m2_enabled=True, cand_val_escalation=0.42,
    )
    assert ok_38 and acc_38 == "val_gain" and (not ok_42) and acc_42 == "" and any("val_escalation_exceeded" in r for r in reasons_42)

    h0 = default_h0()
    for bad_meta in (
        "Add a rule to extract all relevant entities from context.",
        "Revise instruction for concise answers with dates.",
        "Modify policy to avoid repeating details.",
        "Ensure dates are fully comma-separated in answers.",
    ):
        ok_p1, _, err_p1 = validate_and_apply_patch(
            h0,
            ["R0", "P0", "P1"],
            {"edits": [{"capability": "P1", "changes": {"rule_op": {"op": "add_rule", "rule": bad_meta}}}]},
            max_edits=1,
        )
        assert not ok_p1, f"Expected P1 validator to reject: {bad_meta!r}"
        assert err_p1


def test_round6_patch1_weighted_dev_acceptance_gate():
    """Round 6 Unit Test 1 (Patch #1): Sample-weighted 233-QA DevF1 anti-noise acceptance gate."""
    # Case 1: dTrain=+2.87, dVal=+0.15 -> dDev=(152*2.87+81*0.15)/233=+1.92pp >= +0.80pp, dVal>=0 -> ACCEPT
    ok1, reasons1, acc1, ddev1 = _evaluate_acceptance_gate(
        cur_train_f1=0.3742, cand_train_f1=0.4029,
        cur_val_f1=0.4593, cand_val_f1=0.4608,
        train_regression_tol=0.02, m2_enabled=True, cand_val_escalation=0.272,
        n_train=152, n_val=81,
    )
    assert ok1, reasons1
    assert acc1 == "weighted_dev_gain"
    assert ddev1 == pytest.approx(1.9244, abs=0.02)

    # Case 2: dTrain=+2.05, dVal=-0.15 -> rejected because dVal < 0.0 despite large dDev
    ok2, reasons2, acc2, ddev2 = _evaluate_acceptance_gate(
        cur_train_f1=0.3622, cand_train_f1=0.3827,
        cur_val_f1=0.4577, cand_val_f1=0.4562,
        train_regression_tol=0.02, m2_enabled=True, cand_val_escalation=0.21,
        n_train=152, n_val=81,
    )
    assert not ok2 and acc2 == "" and ddev2 > 0.80
    assert any("val_gain_below_noise_floor" in r for r in reasons2)

    # Case 3: dTrain=+0.22, dVal=+0.02 -> small noise rejected (dDev ~ +0.15pp < 0.80)
    ok3, reasons3, acc3, ddev3 = _evaluate_acceptance_gate(
        cur_train_f1=0.3700, cand_train_f1=0.3722,
        cur_val_f1=0.4500, cand_val_f1=0.4502,
        train_regression_tol=0.02, m2_enabled=False, cand_val_escalation=0.0,
        n_train=152, n_val=81,
    )
    assert not ok3 and acc3 == "" and ddev3 < 0.80
    assert any("val_gain_below_noise_floor" in r for r in reasons3)

    # Case 4: dTrain=-2.04, dVal=+2.59 -> rejected by train_regressed guardrail (-2.0pp)
    ok4, reasons4, acc4, _ = _evaluate_acceptance_gate(
        cur_train_f1=0.3742, cand_train_f1=0.3538,
        cur_val_f1=0.4593, cand_val_f1=0.4852,
        train_regression_tol=0.02, m2_enabled=False, cand_val_escalation=0.0,
        n_train=152, n_val=81,
    )
    assert not ok4 and acc4 == ""
    assert any("train_regressed" in r for r in reasons4)


def test_round6_patch2_r1_auto_linkage_and_gate1_alignment():
    """Round 6 Unit Test 2 (Patch #2): R1 sub-param edit syncs sem_k>=20, ctx>=20, dense weights, mmr=0.0."""
    h0 = default_h0()
    assert h0.semantic_top_k == 10 and h0.max_context == 10 and h0.mmr_diversity_weight == 0.0

    ok, cand, err = validate_and_apply_patch(
        h0, ["R0", "P0", "R1"],
        {"edits": [{"capability": "R1", "changes": {"enable_structured": True}}]},
        max_edits=1,
    )
    assert ok, err
    assert cand.enable_structured is True
    assert cand.structured_top_k == 5
    assert cand.enable_lexical is True
    assert cand.keyword_top_k >= 10
    assert cand.fusion_mode == "rrf"
    assert cand.semantic_top_k >= 20
    assert cand.max_context >= 20
    assert cand.weight_semantic == 1.5
    assert cand.weight_keyword == 0.8
    assert cand.weight_structured == 0.4
    assert cand.mmr_diversity_weight == 0.0

    # Gate 1 S1..S4 probes must be 100% aligned with R1 defaults
    g1 = gate1_static_harnesses()
    assert g1["S0_H0"].to_dict() == default_h0().to_dict()
    for probe in ("S1_Hybrid", "S2_CleanPrompt", "S2b_M1Consolidation", "S3_M2Lookup", "S4_AllOn"):
        hp = g1[probe]
        assert hp.semantic_top_k == 20
        assert hp.max_context == 20
        assert hp.keyword_top_k == 10
        assert hp.fusion_mode == "rrf"
        assert hp.weight_semantic == 1.5
        assert hp.weight_keyword == 0.8
        assert hp.weight_structured == 0.4
        assert hp.mmr_diversity_weight == 0.0


def test_round6_patch3_anti_revert_guardrail_for_just_accepted_capability():
    """Round 6 Unit Test 3 (Patch #3): Blocking M1 revert (dedup=1.0 or enable=False) right after accepting M1."""
    h_after_m1 = default_h0()
    h_after_m1.answer_style = "step_then_concise"
    h_after_m1.enable_memory_consolidation = True
    h_after_m1.dedup_sim_threshold = 0.92
    h_after_m1.include_rich_provenance = True
    h_after_m1.neighbor_link_hops = 1
    seen = {default_h0().signature(), h_after_m1.signature()}

    dummy_diag = {
        "dominant_component": "M",
        "mined_failure_patterns": ["missing details"],
        "evidence_summary": "memory consolidation helped",
        "attribution": {"bottleneck_vector": {"p_M": 0.63, "p_R": 0.13, "p_P": 0.24}, "error_stats": {}},
    }

    # Subcase A: Attempt 1 resets dedup_sim_threshold=1.0 -> intercepted -> Attempt 2 tunes R0
    seen_feedback_a: list[str] = []
    calls_a = {"n": 0}

    def _transport_dedup_revert(payload: dict[str, Any]) -> dict[str, Any]:
        calls_a["n"] += 1
        if calls_a["n"] > 1:
            seen_feedback_a.append(payload["messages"][-1]["content"])
        if calls_a["n"] == 1:
            patch = {"edits": [{"capability": "M1", "changes": {"dedup_sim_threshold": 1.0}}], "rationale": "Turn off dedup"}
        else:
            patch = {"edits": [{"capability": "R0", "changes": {"semantic_top_k": 20}}], "rationale": "Tune complementary R0"}
        return {"choices": [{"message": {"content": json.dumps(patch)}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}

    llm_a = LLMClient(base_url="http://mock", model="Qwen/Qwen2.5-7B-Instruct", transport=_transport_dedup_revert)
    ok_a, cand_a, meta_a = _propose_edit_step(
        round_idx=3,
        harness=h_after_m1,
        active_caps=["R0", "P0", "M1"],
        diagnosis=dummy_diag,
        priority_hint=None,
        rollback_history=[],
        seen_signatures=seen,
        consecutive_p1_rejects=0,
        prev_accepted_caps=["M1"],
        llm=llm_a,
        max_edits=1,
        seed=42,
    )
    assert ok_a and cand_a.semantic_top_k == 20 and meta_a["retries_used"] == 1
    assert any("revert_just_accepted_capability" in fb for fb in seen_feedback_a)

    # Subcase B: Attempt 1 sets enable_memory_consolidation=False -> intercepted -> Attempt 2 refines dedup=0.88
    seen_feedback_b: list[str] = []
    calls_b = {"n": 0}

    def _transport_disable_m1(payload: dict[str, Any]) -> dict[str, Any]:
        calls_b["n"] += 1
        if calls_b["n"] > 1:
            seen_feedback_b.append(payload["messages"][-1]["content"])
        if calls_b["n"] == 1:
            patch = {"edits": [{"capability": "M1", "changes": {"enable_memory_consolidation": False}}], "rationale": "Disable M1"}
        else:
            patch = {"edits": [{"capability": "M1", "changes": {"dedup_sim_threshold": 0.88}}], "rationale": "Refine M1 dedup"}
        return {"choices": [{"message": {"content": json.dumps(patch)}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}

    llm_b = LLMClient(base_url="http://mock", model="Qwen/Qwen2.5-7B-Instruct", transport=_transport_disable_m1)
    ok_b, cand_b, meta_b = _propose_edit_step(
        round_idx=3,
        harness=h_after_m1,
        active_caps=["R0", "P0", "M1"],
        diagnosis=dummy_diag,
        priority_hint=None,
        rollback_history=[],
        seen_signatures=seen,
        consecutive_p1_rejects=0,
        prev_accepted_caps=["M1"],
        llm=llm_b,
        max_edits=1,
        seed=42,
    )
    assert ok_b and cand_b.enable_memory_consolidation is True and cand_b.dedup_sim_threshold == 0.88 and meta_b["retries_used"] == 1
    assert any("revert_just_accepted_capability" in fb for fb in seen_feedback_b)


def test_round7_unit_a_exploit_e0_basis_closure_and_unbiased_r1_prompt():
    """Round 7 Unit Test A: R1 R0 rollback with accepted_rounds=0 -> R2 forces keep (exploit_e0_basis);
    R1 prompt contains NO named R0 bias example and NO productive-edit keep guidance."""
    import random as _random

    diag_m = {
        "dominant_component": "M",
        "mined_failure_patterns": ["Extraction gaps and verbose answers"],
        "evidence_summary": "M dominates",
        "attribution": {
            "bottleneck_vector": {"p_M": 0.58, "p_R": 0.16, "p_P": 0.26},
            "error_stats": {"avg_pred_words": 12.6, "avg_ref_words": 4.95},
        },
    }
    rb_r0 = RollbackRecord(
        round_idx=1, capabilities_edited=["R0"], patch_summary="sem_k=15",
        patch_signature="r0sig", delta_train=-0.01, delta_val=-0.017,
        reason="val_gain_below_noise_floor", regressed_count_train=3,
    )
    llm_dummy = LLMClient(base_url="http://mock", model="Qwen/Qwen2.5-7B-Instruct", transport=_mock_transport_factory([]))

    # For both dynamic_hint and dynamic_no_hint: R1 tried R0 and rolled back (accepted_rounds=0, P0 untried)
    for arm_id in ("dynamic_hint", "dynamic_no_hint"):
        meta_r2 = _meta_evolve_step(
            arm=ARM_SPECS[arm_id],
            round_idx=2,
            diagnosis=diag_m,
            active_caps=["R0", "P0"],
            rollback_history=[rb_r0],
            prev_accepted=False,
            prev_delta_val_pp=0.0,
            consecutive_rollbacks_by_comp={"R": 1, "P": 0, "M": 0},
            saturated_caps={"R0"},
            admitted_comp_history=[],
            accepted_rounds=0,
            tried_e0_caps={"R0"},
            llm=llm_dummy,
            rng=_random.Random(42),
            seed=42,
        )
        assert meta_r2["decision"] == "keep"
        assert meta_r2["admitted_capability"] is None
        assert meta_r2["gate_trigger"] == "exploit_e0_basis"

    # Once R1 succeeded (accepted_rounds=1) or round >= 3, normal expansion proceeds
    meta_r2_acc = _meta_evolve_step(
        arm=ARM_SPECS["dynamic_hint"],
        round_idx=2,
        diagnosis=diag_m,
        active_caps=["R0", "P0"],
        rollback_history=[],
        prev_accepted=True,
        prev_delta_val_pp=11.0,
        consecutive_rollbacks_by_comp={"R": 0, "P": 0, "M": 0},
        saturated_caps=set(),
        admitted_comp_history=[],
        accepted_rounds=1,
        tried_e0_caps={"P0"},
        llm=llm_dummy,
        rng=_random.Random(42),
        seed=42,
    )
    assert meta_r2_acc["decision"] == "expand"
    assert meta_r2_acc["gate_trigger"] == "uncovered_dominant_component"

    # Verify R1 EDIT prompt has ZERO named R0 example, ZERO productive-edit keep sentence,
    # and includes clear P0 answer_style descriptions.
    captured_prompts: list[str] = []

    def _capture_transport(payload: dict[str, Any]) -> dict[str, Any]:
        captured_prompts.append(payload["messages"][-1]["content"])
        patch = {"edits": [{"capability": "P0", "changes": {"answer_style": "step_then_concise"}}], "rationale": "Use concise phrase"}
        return {"choices": [{"message": {"content": json.dumps(patch)}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}

    llm_cap = LLMClient(base_url="http://mock", model="Qwen/Qwen2.5-7B-Instruct", transport=_capture_transport)
    ok_r1, cand_r1, _ = _propose_edit_step(
        round_idx=1,
        harness=default_h0(),
        active_caps=["R0", "P0"],
        diagnosis=diag_m,
        priority_hint=None,
        rollback_history=[],
        seen_signatures={default_h0().signature()},
        consecutive_p1_rejects=0,
        prev_accepted_caps=[],
        prev_round_accepted=False,
        llm=llm_cap,
        max_edits=1,
        seed=42,
    )
    assert ok_r1 and cand_r1.answer_style == "step_then_concise"
    r1_prompt = captured_prompts[0]
    assert "such as R0 retrieval budget" not in r1_prompt
    assert "On a 'keep' round after a productive edit" not in r1_prompt
    assert "10-15 words" in r1_prompt and "3-6 words" in r1_prompt

    # When prev_round_accepted=True, neutral productive-edit guidance IS injected (still no R0 example)
    ok_r2, _, _ = _propose_edit_step(
        round_idx=2,
        harness=cand_r1,
        active_caps=["R0", "P0"],
        diagnosis=diag_m,
        priority_hint=None,
        rollback_history=[],
        seen_signatures={default_h0().signature(), cand_r1.signature()},
        consecutive_p1_rejects=0,
        prev_accepted_caps=["P0"],
        prev_round_accepted=True,
        llm=LLMClient(
            base_url="http://mock",
            model="Qwen/Qwen2.5-7B-Instruct",
            transport=lambda payload: (
                captured_prompts.append(payload["messages"][-1]["content"]) or {
                    "choices": [{"message": {"content": json.dumps({"edits": [{"capability": "R0", "changes": {"semantic_top_k": 20}}], "rationale": "Expand R0"})}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                }
            ),
        ),
        max_edits=1,
        seed=42,
    )
    assert ok_r2
    r2_prompt = captured_prompts[1]
    assert "such as R0 retrieval budget" not in r2_prompt
    assert "another untried active capability" in r2_prompt


def test_round7_unit_b_m2_threshold_m1_compact_provenance_and_val_gain_dev_guard():
    """Round 7 Unit Test B: M2 rejects 0.74 & accepts {0.62, 0.66, 0.70}; M1 compact provenance & default linkage;
    val_gain rejects dVal=+1.01 with dDev=-0.46."""
    h0 = default_h0()
    # M2 threshold domain: reject 0.74, accept 0.62 / 0.66 / 0.70
    ok_74, _, err_74 = validate_and_apply_patch(
        h0, ["R0", "P0", "M2"],
        {"edits": [{"capability": "M2", "changes": {"enable_source_lookup": True, "lookup_sim_threshold": 0.74}}]},
        max_edits=1,
    )
    assert not ok_74 and err_74
    for thr in (0.62, 0.66, 0.70):
        ok_t, cand_t, err_t = validate_and_apply_patch(
            h0, ["R0", "P0", "M2"],
            {"edits": [{"capability": "M2", "changes": {"enable_source_lookup": True, "lookup_sim_threshold": thr}}]},
            max_edits=1,
        )
        assert ok_t, err_t
        assert cand_t.enable_source_lookup is True and cand_t.lookup_sim_threshold == thr

    # M1 default auto-linkage: dedup=0.92, hops=1, provenance=False
    ok_m1, cand_m1, err_m1 = validate_and_apply_patch(
        h0, ["R0", "P0", "M1"],
        {"edits": [{"capability": "M1", "changes": {"enable_memory_consolidation": True}}]},
        max_edits=1,
    )
    assert ok_m1, err_m1
    assert cand_m1.dedup_sim_threshold == 0.92
    assert cand_m1.neighbor_link_hops == 1
    assert cand_m1.include_rich_provenance is False

    # Compact provenance rendering
    cand_m1.include_rich_provenance = True
    m_both = _materialize_mem_from_dict(
        {"content": "Alice bought a bike.", "session_id": "c1::s1", "timestamp": "5 May 2023", "persons": ["Alice"], "entities": ["bike"], "topic": "shopping"}
    )
    m_ts = _materialize_mem_from_dict(
        {"content": "It rained heavily.", "session_id": "c1::s1", "timestamp": "6 May 2023", "persons": [], "topic": "weather"}
    )
    rendered = _format_reader_context([m_both, m_ts], cand_m1)
    assert "[Context 1] [5 May 2023 | Alice] Alice bought a bike." in rendered
    assert "[Context 2] [6 May 2023] It rained heavily." in rendered
    assert "Session " not in rendered and "Entities:" not in rendered and "Topic:" not in rendered

    # val_gain guard: dTrain=-1.24, dVal=+1.01 -> dDev=-0.46 < 0 -> MUST REJECT
    ok_rej, reasons_rej, acc_rej, ddev_rej = _evaluate_acceptance_gate(
        cur_train_f1=0.2829, cand_train_f1=0.2705,
        cur_val_f1=0.3287, cand_val_f1=0.3388,
        train_regression_tol=0.02, m2_enabled=False, cand_val_escalation=0.0,
        n_train=152, n_val=81,
    )
    assert not ok_rej and acc_rej == "" and ddev_rej < 0.0
    assert any("val_gain_below_noise_floor" in r for r in reasons_rej)

    # Positive dVal >= +0.80 with dDev >= 0.0 -> ACCEPT as val_gain
    ok_acc, reasons_acc, acc_acc, ddev_acc = _evaluate_acceptance_gate(
        cur_train_f1=0.2829, cand_train_f1=0.2810,
        cur_val_f1=0.3287, cand_val_f1=0.3388,
        train_regression_tol=0.02, m2_enabled=False, cand_val_escalation=0.0,
        n_train=152, n_val=81,
    )
    assert ok_acc and reasons_acc == [] and acc_acc == "val_gain" and ddev_acc >= 0.0


def test_round7_unit_c_all_stage1to3_arms_registry_audit_and_gate1_rule():
    """Round 7 Unit Test C: Audit all 13 Stage 1-3 arms against 2+6 registry, zero R3/R4/extraction_rules residue,
    verify scheduled 7-round order, and verify Gate 1 hard_pass_2 rule."""
    import random as _random
    from scripts.run_evospace_acl import _assess_smoke_gates

    expected_arms = {
        "limited", "full", "random", "scheduled_no_hint", "scheduled_hint",
        "dynamic_no_hint", "dynamic_hint", "all_on", "gepa_prompt_only",
        "wo_mlookup", "wo_memory", "wo_prompt", "wo_retrieval",
    }
    assert set(ARM_SPECS.keys()) == expected_arms
    valid_caps = set(CAPABILITY_REGISTRY.keys())
    assert valid_caps == {"R0", "P0", "R1", "R2", "P1", "P2", "M1", "M2"}

    for arm_id in sorted(expected_arms):
        spec = ARM_SPECS[arm_id]
        assert set(spec.initial_caps) <= valid_caps, f"{arm_id} has invalid initial_caps: {spec.initial_caps}"
        assert set(spec.registry_pool) <= valid_caps, f"{arm_id} has invalid registry_pool: {spec.registry_pool}"
        assert set(spec.initial_caps) <= set(spec.registry_pool), f"{arm_id} initial_caps not subset of registry_pool"

    assert set(ARM_SPECS["wo_mlookup"].registry_pool) == valid_caps - {"M2"}
    assert set(ARM_SPECS["wo_memory"].registry_pool) == valid_caps - {"M1", "M2"}
    assert set(ARM_SPECS["wo_prompt"].registry_pool) == valid_caps - {"P1", "P2"}
    assert set(ARM_SPECS["wo_retrieval"].registry_pool) == valid_caps - {"R1", "R2"}
    assert set(ARM_SPECS["gepa_prompt_only"].initial_caps) == {"P0", "P1"}
    assert set(ARM_SPECS["gepa_prompt_only"].registry_pool) == {"P0", "P1"}

    # Verify scheduled_hint admits R1 -> P1 -> M1 -> M2 -> R2 -> P2 over R1..R6 and keeps on R7
    active = list(ARM_SPECS["scheduled_hint"].initial_caps)
    admitted_seq: list[str | None] = []
    diag_stub = {
        "dominant_component": "M",
        "mined_failure_patterns": [],
        "evidence_summary": "",
        "attribution": {"bottleneck_vector": {"p_M": 0.6, "p_R": 0.2, "p_P": 0.2}, "error_stats": {}},
    }
    llm_dummy = LLMClient(base_url="http://mock", model="Qwen/Qwen2.5-7B-Instruct", transport=_mock_transport_factory([]))
    for r in range(1, 8):
        m = _meta_evolve_step(
            arm=ARM_SPECS["scheduled_hint"],
            round_idx=r,
            diagnosis=diag_stub,
            active_caps=active,
            rollback_history=[],
            prev_accepted=True,
            prev_delta_val_pp=1.0,
            consecutive_rollbacks_by_comp={"R": 0, "P": 0, "M": 0},
            saturated_caps=set(),
            admitted_comp_history=[],
            llm=llm_dummy,
            rng=_random.Random(42),
            seed=42,
        )
        admitted_seq.append(m["admitted_capability"])
        if m["admitted_capability"]:
            active.append(m["admitted_capability"])
    assert admitted_seq == ["R1", "P1", "M1", "M2", "R2", "P2", None]

    # Zero legacy R3 / R4 / extraction_rules residue across evospace_v2 and run_evospace_acl.py
    repo_root = Path(__file__).resolve().parent.parent
    scan_files = list((repo_root / "evospace" / "evospace_v2").glob("*.py")) + [
        repo_root / "scripts" / "run_evospace_acl.py"
    ]
    for fpath in scan_files:
        txt = fpath.read_text(encoding="utf-8")
        assert not re.search(r"\bextraction_rules\b", txt), f"Legacy extraction_rules found in {fpath.name}"
        assert not re.search(r"\bR3\b|\bR4\b", txt), f"Legacy R3/R4 found in {fpath.name}"

    # Verify updated Gate 1 hard_pass_2 rule accepts high-S2 regime (S3=44.41, S2=42.94, S2b=42.31, dJ=+5.41, esc=0.285)
    def _mk_probe(f1: float, j: float, esc: float = 0.0) -> dict[str, Any]:
        return {"scores": {"overall": {"f1": f1, "llm_judge": j}}, "telemetry": {"escalation_rate": esc}}

    def _mk_arm(f1: float, j: float, best_val: float = 45.0, r0_val: float = 32.8, rb: float = 0.28, esc: float = 0.25) -> dict[str, Any]:
        return {
            "evolution": {
                "best_val_f1": best_val, "r0_val_f1": r0_val, "rollback_rate": rb,
                "n_distinct_admitted": 3, "admitted_components": ["M", "P", "R"], "meta_json_valid_rate": 1.0,
            },
            "best_harness": {"enable_source_lookup": esc > 0},
            "test": {"scores": {"overall": {"f1": f1, "llm_judge": j}}, "telemetry": {"escalation_rate": esc}},
        }

    g1_mock = {
        "S0_H0": _mk_probe(28.01, 66.67),
        "S1_Hybrid": _mk_probe(30.58, 72.36),
        "S2_CleanPrompt": _mk_probe(42.94, 63.82),
        "S2b_M1Consolidation": _mk_probe(42.31, 66.10),
        "S3_M2Lookup": _mk_probe(44.41, 69.23, esc=0.2849),
        "S4_AllOn": _mk_probe(46.67, 72.93, esc=0.9174),
    }
    g2_mock = {
        "limited": _mk_arm(39.0, 62.0, esc=0.0),
        "full": _mk_arm(30.5, 70.0, rb=0.71, esc=0.0),
        "dynamic_no_hint": _mk_arm(42.5, 65.0, esc=0.22),
        "dynamic_hint": _mk_arm(44.5, 67.0, esc=0.25),
    }
    ass = _assess_smoke_gates(g1_mock, g2_mock)
    assert ass["gate1"]["hard_pass_1_firepower"] is True
    assert ass["gate1"]["hard_pass_2_m2_efficacy"] is True
    assert ass["gate1"]["verdict"] == "GREEN"


def test_unit_c_capability_level_saturation_and_strict_attribution():
    """Unit Test C: Strict single/pair-memory attribution + capability-level saturation keeps M2 eligible after M1 rollback."""
    scattered = [
        "Alice likes the color red in paintings.",
        "Bob bought a wooden guitar yesterday.",
        "They attended an outdoor concert last summer.",
    ]
    assert _max_memory_coverage("red guitar concert", scattered) < 0.75
    assert _max_memory_coverage("red guitar concert", scattered + ["Alice played at the red guitar concert."]) == 1.0

    pair_mems = [
        "Alice enjoys pottery and kayaking on weekends.",
        "Alice also practices sunrise photography and gardening.",
    ]
    assert _max_memory_coverage("pottery, kayaking, photography, gardening", pair_mems) == 1.0
    four_mems = ["Alice likes pottery.", "Alice likes kayaking.", "Alice likes photography.", "Alice likes gardening."]
    assert _max_memory_coverage("pottery, kayaking, photography, gardening", four_mems) == 0.5

    rows = [
        QueryEvalResult(
            qid="q_m", conv_id="c1", question="What event?", answer="red guitar concert",
            response="unknown", category=1, f1=0.0, bleu1=0.0,
            retrieved_contents=scattered,
        ),
        QueryEvalResult(
            qid="q_r", conv_id="c1", question="Where did Bob travel?", answer="Kyoto Japan",
            response="Tokyo", category=4, f1=0.0, bleu1=0.0,
            retrieved_contents=["Bob works in software."],
        ),
        QueryEvalResult(
            qid="q_p", conv_id="c1", question="When was the party?", answer="21 December 2022",
            response="December", category=2, f1=0.2, bleu1=0.2,
            retrieved_contents=["[21 December 2022] Alice hosted a winter party."],
        ),
    ]
    summary = SplitEvalSummary(
        split_name="train", n_qas=3, mean_f1=0.067, mean_bleu1=0.067,
        escalation_rate=0.0, abstention_rate=0.33, avg_pred_words=1.0,
        per_category_f1={}, rows=rows, token_usage={},
    )
    full_mems = {
        "c1": [
            {"content": "Alice likes the color red in paintings."},
            {"content": "Bob bought a wooden guitar yesterday."},
            {"content": "They attended an outdoor concert last summer."},
            {"content": "Bob traveled to Kyoto Japan in autumn.", "timestamp": "October 2023"},
            {"content": "Alice hosted a winter party.", "timestamp": "21 December 2022"},
        ]
    }
    attr = compute_bottleneck_attribution(summary, full_mems)
    assert attr["bottleneck_counts"] == {
        "extraction_gap_M": 1,
        "retrieval_gap_R": 1,
        "utilization_gap_P": 1,
    }

    # Capability-level saturation: M1 rolled back when dom=M and M2 is STILL unopened ->
    # saturation_redirect_comps MUST be [] and M2 MUST remain eligible!
    import random as _random
    seen_prompt: dict[str, str] = {}

    def _pick_m2_transport(payload: dict[str, Any]) -> dict[str, Any]:
        seen_prompt["user"] = payload["messages"][-1]["content"]
        ans = {"decision": "expand", "admitted_capability": "M2", "rationale": "M1 saturated; admit orthogonal M2"}
        return {"choices": [{"message": {"content": json.dumps(ans)}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}

    llm = LLMClient(base_url="http://mock", model="Qwen/Qwen2.5-7B-Instruct", transport=_pick_m2_transport)
    diag_m = {
        "dominant_component": "M",
        "mined_failure_patterns": ["Missing evidence from raw dialogue"],
        "evidence_summary": "Extraction gap dominates",
        "attribution": {
            "bottleneck_vector": {"p_M": 0.64, "p_R": 0.20, "p_P": 0.16},
            "error_stats": {},
        },
    }
    rb_m1 = RollbackRecord(
        round_idx=3, capabilities_edited=["M1"], patch_summary="m1 edit",
        patch_signature="abc", delta_train=-0.01, delta_val=-0.01,
        reason="val_gain_below_noise_floor", regressed_count_train=2,
    )
    meta = _meta_evolve_step(
        arm=ARM_SPECS["dynamic_hint"],
        round_idx=4,
        diagnosis=diag_m,
        active_caps=["R0", "P0", "M1"],
        rollback_history=[rb_m1],
        prev_accepted=False,
        prev_delta_val_pp=0.0,
        consecutive_rollbacks_by_comp={"R": 0, "P": 0, "M": 1},
        saturated_caps={"M1"},
        admitted_comp_history=["M"],
        llm=llm,
        rng=_random.Random(42),
        seed=42,
    )
    assert meta["saturation_redirect_comps"] == []
    assert meta["decision"] == "expand"
    assert meta["admitted_capability"] == "M2"
    assert meta["priority_hint"] == "M2"
    assert '"id": "M2"' in seen_prompt["user"]

    # Once BOTH M1 and M2 are unlocked (true component exhaustion), redirect to underserved ['R', 'P']
    def _pick_r1_transport(payload: dict[str, Any]) -> dict[str, Any]:
        ans = {"decision": "expand", "admitted_capability": "R1", "rationale": "M exhausted; expand R1"}
        return {"choices": [{"message": {"content": json.dumps(ans)}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}

    llm2 = LLMClient(base_url="http://mock", model="Qwen/Qwen2.5-7B-Instruct", transport=_pick_r1_transport)
    meta2 = _meta_evolve_step(
        arm=ARM_SPECS["dynamic_hint"],
        round_idx=5,
        diagnosis=diag_m,
        active_caps=["R0", "P0", "M1", "M2"],
        rollback_history=[rb_m1],
        prev_accepted=False,
        prev_delta_val_pp=0.0,
        consecutive_rollbacks_by_comp={"R": 0, "P": 0, "M": 1},
        saturated_caps={"M1", "M2"},
        admitted_comp_history=["M", "M"],
        llm=llm2,
        rng=_random.Random(42),
        seed=42,
    )
    assert meta2["saturation_redirect_comps"] == ["R", "P"]
    assert meta2["admitted_capability"] == "R1"


def test_scoring_exact_mr1_parity():
    assert mr1_token_f1("Kyoto.", "kyoto") == 1.0
    assert mr1_token_f1("kyoto kyoto", "kyoto") == 1.0
    assert mr1_token_f1("New York", "New York City") == pytest.approx(2 * (2 / 2) * (2 / 3) / (1 + 2 / 3))
    assert mr1_bleu1("Kyoto.", "kyoto") == pytest.approx(1.0)
    assert mr1_token_f1("", "kyoto") == 0.0


def test_r1_overrides_semantic_only_even_when_semantic_k_fills_max_context():
    """Enabling R1 before R3 must surface lexical hits inside top-max_context (not silently starved!)."""
    # Create 12 memories: 10 semantically similar filler docs + 1 exact lexical-only match doc
    mems = [
        {"content": f"alpha beta gamma topic note {i}", "session_id": "c1::s1"}
        for i in range(10)
    ]
    mems.append({"content": "Rare zymurgy telescope artifact discovered.", "session_id": "c1::s2"})

    class BiasedEmbedder:
        dim = 4
        def encode(self, texts: list[str], **kwargs):
            out = np.zeros((len(texts), 4), dtype=np.float32)
            for i, t in enumerate(texts):
                if "zymurgy" in t.lower() and "alpha" not in t.lower():
                    out[i] = [0.0, 1.0, 0.0, 0.0]  # orthogonal to query semantic vector
                else:
                    out[i] = [1.0, 0.0, 0.0, 0.0]
            return out

    idx = MultiViewIndex(mems, embedder=BiasedEmbedder())
    # If rank_bm25 is absent locally on Mac, inject a tiny stub BM25 matching "zymurgy"
    if idx.bm25 is None:
        class _StubBM25:
            def get_scores(self, tokens):
                return np.array([10.0 if "zymurgy" in c else 0.0 for c in idx.bm25_corpus])
        idx.bm25 = _StubBM25()

    llm = LLMClient(base_url="http://mock", model="Qwen/Qwen2.5-7B-Instruct", transport=_mock_transport_factory([]))
    iq = InferenceQuery(qid="q1", conv_id="c1", question="alpha zymurgy artifact")

    # H0 (semantic_only, k=10, max_context=10): misses the lexical-only doc
    h0 = default_h0()
    hits0, _ = retrieve_for_query(iq, idx, h0, llm, phase_prefix="test")
    assert len(hits0) == 10
    assert not any("zymurgy" in h.content.lower() for h in hits0)

    # Unlock R1 ONLY (fusion_mode STILL "semantic_only", semantic_top_k=10, max_context=10!)
    h1 = h0.clone()
    h1.enable_lexical = True
    h1.keyword_top_k = 5
    assert h1.fusion_mode == "semantic_only"
    assert h1.effective_fusion_mode() == "first_found"
    hits1, _ = retrieve_for_query(iq, idx, h1, llm, phase_prefix="test")
    assert len(hits1) == 10
    assert any("zymurgy" in h.content.lower() for h in hits1), "R1 lexical hit was silently starved!"


def test_seen_signatures_blocks_r0_revert_and_priority_hint_enforced():
    """Global seen_harness_signatures blocks reverting to R0; priority_hint enforces target capability."""
    h0 = default_h0()
    h1 = h0.clone()
    h1.answer_style = "step_then_concise"
    seen = {h0.signature(), h1.signature()}

    calls = {"n": 0}
    def _revert_then_fix_transport(payload: dict[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            # First attempt tries to revert back to R0 (concise) -> MUST be blocked by seen_signatures!
            patch = {"edits": [{"capability": "P0", "changes": {"answer_style": "concise"}}], "rationale": "Revert to R0"}
        else:
            # Retry picks genuinely new style
            patch = {"edits": [{"capability": "P0", "changes": {"answer_style": "extractive_span"}}], "rationale": "Try extractive_span"}
        return {"choices": [{"message": {"content": json.dumps(patch)}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}

    llm = LLMClient(base_url="http://mock", model="Qwen/Qwen2.5-7B-Instruct", transport=_revert_then_fix_transport)
    dummy_diag = {
        "dominant_component": "P",
        "mined_failure_patterns": ["verbose"],
        "evidence_summary": "verbose",
        "attribution": {"bottleneck_vector": {"p_M": 0.2, "p_R": 0.3, "p_P": 0.5}, "error_stats": {}},
    }
    ok, cand, meta = _propose_edit_step(
        round_idx=2,
        harness=h1,
        active_caps=["R0", "P0"],
        diagnosis=dummy_diag,
        priority_hint=None,
        rollback_history=[],
        seen_signatures=seen,
        consecutive_p1_rejects=0,
        llm=llm,
        max_edits=1,
        seed=42,
    )
    assert ok and cand.answer_style == "extractive_span" and meta["retries_used"] == 1

    # Hard priority_hint enforcement: ignoring hint='R1' triggers retry until R1 is edited
    h_calls = {"n": 0}
    def _ignore_hint_then_obey(payload: dict[str, Any]) -> dict[str, Any]:
        h_calls["n"] += 1
        if h_calls["n"] == 1:
            patch = {"edits": [{"capability": "P1", "changes": {"rule_op": {"op": "add_rule", "rule": "Be concise and direct always."}}}], "rationale": "Ignore hint"}
        else:
            patch = {"edits": [{"capability": "R1", "changes": {"enable_lexical": True, "keyword_top_k": 12}}], "rationale": "Obey hint"}
        return {"choices": [{"message": {"content": json.dumps(patch)}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}

    llm2 = LLMClient(base_url="http://mock", model="Qwen/Qwen2.5-7B-Instruct", transport=_ignore_hint_then_obey)
    ok2, cand2, meta2 = _propose_edit_step(
        round_idx=3,
        harness=h1,
        active_caps=["R0", "P0", "P1", "R1"],
        diagnosis=dummy_diag,
        priority_hint="R1",
        rollback_history=[],
        seen_signatures=seen,
        consecutive_p1_rejects=0,
        llm=llm2,
        max_edits=1,
        seed=42,
    )
    assert ok2 and cand2.enable_lexical is True and meta2["retries_used"] == 1


def test_conversation_isolation_hybrid_m2_and_trace_stats(tmp_path: Path):
    train_b, val_b, test_b = _make_synthetic_splits()
    recorded: list[dict[str, Any]] = []
    llm = LLMClient(base_url="http://mock", model="Qwen/Qwen2.5-7B-Instruct", transport=_mock_transport_factory(recorded))
    store = ConversationMemoryStore(
        cache_dir=tmp_path / "cache",
        backbone_model="Qwen/Qwen2.5-7B-Instruct",
        embedder=FakeEmbedder(),
        llm=llm,
        concurrency=1,
    )
    h = gate1_static_harnesses()["S3_M2Lookup"]
    assert h.lookup_strictness == "conservative" and h.lookup_sim_threshold == 0.70

    m_tr, idx_tr = store.get_index(train_b.conversations["conv-26"], h)
    m_te, idx_te = store.get_index(test_b.conversations["conv-41"], h)
    assert all(m["session_id"].startswith("conv-26::") for m in idx_tr.memories)
    assert all(m["session_id"].startswith("conv-41::") for m in idx_te.memories)
    assert not any("Sapporo" in m["content"] for m in idx_tr.memories)

    tr_eval = evaluate_split(bundle=train_b, harness=default_h0(), store=store, llm=llm, concurrency=1)
    attr = compute_bottleneck_attribution(tr_eval, {"conv-26": m_tr})
    for key in ("avg_pred_words", "avg_ref_words", "overlong_rate", "abstention_rate"):
        assert key in attr["error_stats"], f"Missing trace_miner stat {key}"

    sig_params = set(inspect.signature(run_gold_free_source_lookup).parameters.keys())
    assert not (sig_params & {"answer", "gold", "reference", "f1", "category", "qa"})
    iq = test_b.qas[1].to_inference_query()
    ephemeral, selected_sids = run_gold_free_source_lookup(
        query=iq,
        conv=test_b.conversations["conv-41"],
        conv_memories=m_te,
        hits=[],
        missing_info="dog name",
        harness=h,
        llm=llm,
        phase="test_m2_lookup",
    )
    assert all(sid.startswith("conv-41::") for sid in selected_sids)
    assert any("Yuki" in e.content for e in ephemeral)


def test_zero_test_leakage_and_exploit_before_expand(tmp_path: Path):
    train_b, val_b, test_b = _make_synthetic_splits()
    assert "test_bundle" not in inspect.signature(evolve_arm).parameters

    for arm_id in ("limited", "full", "dynamic_no_hint", "dynamic_hint"):
        arm_recorded: list[dict[str, Any]] = []
        arm_llm = LLMClient(
            base_url="http://mock",
            model="Qwen/Qwen2.5-7B-Instruct",
            transport=_mock_transport_factory(arm_recorded),
            ledger=UsageLedger(),
        )
        store = ConversationMemoryStore(
            cache_dir=tmp_path / "cache",
            backbone_model="Qwen/Qwen2.5-7B-Instruct",
            embedder=FakeEmbedder(),
            llm=arm_llm,
            concurrency=1,
        )
        arm_dir = tmp_path / "arms" / arm_id
        evo = evolve_arm(
            arm_id=arm_id,
            train_bundle=train_b,
            val_bundle=val_b,
            store=store,
            llm=arm_llm,
            output_dir=arm_dir,
            rounds=3,
            max_edits=1,
            seed=42,
            concurrency=1,
        )
        if arm_id in ("dynamic_hint", "dynamic_no_hint"):
            r1 = evo["timeline"][0]
            assert r1["meta_decision"] == "keep" and r1["admitted"] is None
            assert r1["gate_trigger"] == "exploit_r1_e0"

        for p in (arm_dir / "rounds").rglob("*.json"):
            txt = p.read_text(encoding="utf-8")
            assert "conv-41" not in txt and "Sapporo" not in txt and "Yuki" not in txt
        for req in arm_recorded:
            blob = json.dumps(req)
            assert "conv-41" not in blob and "Sapporo" not in blob and "Yuki" not in blob

    judge_llm = LLMClient(base_url="http://mock", model="gpt-4o-mini", transport=_mock_transport_factory([]))
    res = evaluate_frozen_harness(
        harness=evo["best_harness"],
        test_bundle=test_b,
        store=store,
        llm=arm_llm,
        output_dir=tmp_path / "arms" / "dynamic_hint" / "test",
        concurrency=1,
        judge_client=judge_llm,
        judge_concurrency=1,
    )
    assert res["scores"]["overall"]["f1"] == 100.0
    assert res["scores"]["overall"]["llm_judge"] == 100.0
