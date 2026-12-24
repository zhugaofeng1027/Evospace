#!/usr/bin/env python3
"""Unified CLI for EvoSpace v2 (ACL 2027): preflight | smoke-gate | evolve | eval-frozen | transfer."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evospace.evospace_v2.capabilities import (
    ARM_SPECS,
    EXTRACTION_PROMPT_VERSION,
    HarnessState,
    default_h0,
    gate1_static_harnesses,
)
from evospace.evospace_v2.data_splits import (
    load_locomo_split118,
    load_longmemeval_oracle,
)
from evospace.evospace_v2.evolver import evaluate_frozen_harness, evolve_arm
from evospace.evospace_v2.harness_runner import ConversationMemoryStore, ThreadSafeEmbedder
from evospace.evospace_v2.llm_client import LLMClient, UsageLedger

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_evospace_acl")


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _make_judge_client(args: argparse.Namespace) -> LLMClient | None:
    if getattr(args, "no_judge", False):
        return None
    judge_url = getattr(args, "judge_url", None) or os.environ.get("LLM_JUDGE_BASE_URL")
    judge_model = getattr(args, "judge_model", None) or os.environ.get("LLM_JUDGE_MODEL")
    judge_key = getattr(args, "judge_api_key", None) or os.environ.get("LLM_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not judge_model:
        return None
    if not judge_url and not judge_key:
        return None
    return LLMClient(
        base_url=judge_url or "https://api.openai.com/v1",
        model=judge_model,
        api_key=judge_key or "EMPTY",
        seed=getattr(args, "seed", 42),
        ledger=UsageLedger(),
    )


def _compute_gain_gap(
    *,
    best_val_f1: float,
    r0_val_f1: float,
    smoke_test_f1: float,
    r0_smoke_test_f1: float,
) -> float:
    """Overfitting metric accounting for Val vs Test baseline difficulty offset:
    gain_gap = (best_val_f1 - r0_val_f1) - (smoke_test_f1 - r0_smoke_test_f1).
    """
    return round((best_val_f1 - r0_val_f1) - (smoke_test_f1 - r0_smoke_test_f1), 2)


def _assess_smoke_gates(
    gate1: dict[str, Any],
    gate2: dict[str, Any],
) -> dict[str, Any]:
    """Automatic GREEN / YELLOW / RED evaluation matching Section 5 + Fix 5 gain_gap."""
    s0_f1 = gate1["S0_H0"]["scores"]["overall"]["f1"]
    s2_f1 = gate1["S2_CleanPrompt"]["scores"]["overall"]["f1"]
    s2_j = gate1["S2_CleanPrompt"]["scores"]["overall"]["llm_judge"]
    s2b_entry = gate1.get("S2b_M1Consolidation")
    s2b_f1 = s2b_entry["scores"]["overall"]["f1"] if s2b_entry else s2_f1
    s2b_j = s2b_entry["scores"]["overall"]["llm_judge"] if s2b_entry else s2_j
    s3_f1 = gate1["S3_M2Lookup"]["scores"]["overall"]["f1"]
    s3_j = gate1["S3_M2Lookup"]["scores"]["overall"]["llm_judge"]
    s3_esc = gate1["S3_M2Lookup"]["telemetry"]["escalation_rate"]
    s4_f1 = gate1["S4_AllOn"]["scores"]["overall"]["f1"]

    g1_hard1 = (s3_f1 >= 42.0) and ((s3_f1 - s0_f1) >= 10.0)
    s3_minus_s2_f1 = round(s3_f1 - s2_f1, 2)
    s3_minus_s2b_f1 = round(s3_f1 - s2b_f1, 2)
    s3_minus_s2_j = round(s3_j - s2_j, 2) if (s3_j is not None and s2_j is not None) else None
    s3_minus_s2b_j = round(s3_j - s2b_j, 2) if (s3_j is not None and s2b_j is not None) else None
    g1_hard2 = (0.15 <= s3_esc <= 0.35) and (
        (s3_minus_s2_f1 >= 2.50)
        or (
            s3_minus_s2b_f1 >= 1.50
            and s3_minus_s2_f1 >= 1.40
            and (s3_minus_s2_j is not None and s3_minus_s2_j >= 2.50)
        )
    )
    g1_bonus = s4_f1 < s3_f1

    if g1_hard1 and g1_hard2:
        g1_verdict = "GREEN"
    elif s3_f1 >= 39.5 and (s3_f1 - s0_f1) >= 7.0:
        g1_verdict = "YELLOW"
    else:
        g1_verdict = "RED"

    dyn_h = gate2["dynamic_hint"]
    dyn_nh = gate2["dynamic_no_hint"]
    lim = gate2["limited"]
    full = gate2["full"]

    def _arm_gaps(arm_d: dict[str, Any]) -> tuple[float, float]:
        ev = arm_d["evolution"]
        tf1 = arm_d["test"]["scores"]["overall"]["f1"]
        val_minus_test = round(ev["best_val_f1"] - tf1, 2)
        gain_gap = _compute_gain_gap(
            best_val_f1=ev["best_val_f1"],
            r0_val_f1=ev["r0_val_f1"],
            smoke_test_f1=tf1,
            r0_smoke_test_f1=s0_f1,
        )
        return val_minus_test, gain_gap

    dh_f1 = dyn_h["test"]["scores"]["overall"]["f1"]
    dh_j = dyn_h["test"]["scores"]["overall"]["llm_judge"]
    dh_vmt, dh_gg = _arm_gaps(dyn_h)
    dh_rb = dyn_h["evolution"]["rollback_rate"]
    dh_esc = dyn_h["test"]["telemetry"]["escalation_rate"]
    dh_admit_n = dyn_h["evolution"]["n_distinct_admitted"]
    dh_admit_comps = dyn_h["evolution"]["admitted_components"]
    dh_json_rate = dyn_h["evolution"]["meta_json_valid_rate"]

    dnh_f1 = dyn_nh["test"]["scores"]["overall"]["f1"]
    dnh_j = dyn_nh["test"]["scores"]["overall"]["llm_judge"]
    lim_f1 = lim["test"]["scores"]["overall"]["f1"]
    lim_j = lim["test"]["scores"]["overall"]["llm_judge"]
    full_f1 = full["test"]["scores"]["overall"]["f1"]
    full_vmt, full_gg = _arm_gaps(full)
    full_rb = full["evolution"]["rollback_rate"]

    if dh_f1 >= 44.0 and (dh_j is None or dh_j >= 62.0):
        c1 = "GREEN"
    elif dh_f1 >= 40.5:
        c1 = "YELLOW"
    else:
        c1 = "RED"

    gain_h = round(dh_f1 - lim_f1, 2)
    gain_nh = round(dnh_f1 - lim_f1, 2)
    gain_h_j = round(dh_j - lim_j, 2) if (dh_j is not None and lim_j is not None) else None
    gain_nh_j = round(dnh_j - lim_j, 2) if (dnh_j is not None and lim_j is not None) else None
    if gain_h >= 5.0 and gain_nh >= 3.0:
        c2 = "GREEN"
    elif gain_h >= 2.5:
        c2 = "YELLOW"
    else:
        c2 = "RED"

    gain_vs_full = round(dh_f1 - full_f1, 2)
    rb_lower_pp = round((full_rb - dh_rb) * 100.0, 2)
    # Primary overfitting comparison uses gain_gap (smaller absolute/positive gain_gap = less overfitting)
    gain_gap_reduction_pp = round(full_gg - dh_gg, 2)
    if gain_vs_full >= 2.5 and (rb_lower_pp >= 15.0 or gain_gap_reduction_pp >= 2.0):
        c3 = "GREEN"
    elif gain_vs_full >= 1.0 and (rb_lower_pp > 0 or gain_gap_reduction_pp > 0):
        c3 = "YELLOW"
    else:
        c3 = "RED"

    m2_enabled = bool(dyn_h["best_harness"].get("enable_source_lookup"))
    esc_ok = (0.15 <= dh_esc <= 0.35) if m2_enabled else True
    if dh_admit_n >= 3 and len(dh_admit_comps) >= 2 and dh_json_rate >= 0.95 and esc_ok:
        c4 = "GREEN"
    elif dh_admit_n >= 2 and dh_json_rate >= 0.85:
        c4 = "YELLOW"
    else:
        c4 = "RED"

    g2_criteria = {
        "c1_absolute_strength": {
            "verdict": c1,
            "dynamic_hint_f1": dh_f1,
            "dynamic_hint_j": dh_j,
            "delta_over_s0_h0_pp": round(dh_f1 - s0_f1, 2),
        },
        "c2_expansion_value": {
            "verdict": c2,
            "dynamic_hint_minus_limited_pp": gain_h,
            "dynamic_hint_minus_limited_j_pp": gain_h_j,
            "dynamic_no_hint_minus_limited_pp": gain_nh,
            "dynamic_no_hint_minus_limited_j_pp": gain_nh_j,
        },
        "c3_search_space_paradox": {
            "verdict": c3,
            "dynamic_hint_minus_full_pp": gain_vs_full,
            "rollback_rate_dynamic_hint": dh_rb,
            "rollback_rate_full": full_rb,
            "rollback_reduction_pp": rb_lower_pp,
            "gain_gap_dynamic_hint": dh_gg,
            "gain_gap_full": full_gg,
            "gain_gap_reduction_pp": gain_gap_reduction_pp,
            "val_minus_test_gap_dynamic_hint": dh_vmt,
            "val_minus_test_gap_full": full_vmt,
        },
        "c4_admission_and_stability": {
            "verdict": c4,
            "n_distinct_admitted": dh_admit_n,
            "admitted_components": dh_admit_comps,
            "meta_json_valid_rate": dh_json_rate,
            "m2_enabled": m2_enabled,
            "m2_escalation_rate": dh_esc,
        },
    }

    verdicts = [g1_verdict, c1, c2, c3, c4]
    if "RED" in verdicts:
        overall = "RED"
    elif "YELLOW" in verdicts:
        overall = "YELLOW"
    else:
        overall = "GREEN"

    return {
        "overall_verdict": overall,
        "gate1": {
            "verdict": g1_verdict,
            "hard_pass_1_firepower": g1_hard1,
            "hard_pass_2_m2_efficacy": g1_hard2,
            "diagnostic_bonus_s4_lt_s3": g1_bonus,
            "S0_H0_f1": s0_f1,
            "S1_Hybrid_f1": gate1["S1_Hybrid"]["scores"]["overall"]["f1"],
            "S2_CleanPrompt_f1": s2_f1,
            "S2_CleanPrompt_j": s2_j,
            "S2b_M1Consolidation_f1": s2b_f1,
            "S2b_M1Consolidation_j": s2b_j,
            "S2b_minus_S2_pp": round(s2b_f1 - s2_f1, 2),
            "S3_M2Lookup_f1": s3_f1,
            "S3_M2Lookup_j": s3_j,
            "S3_minus_S0_pp": round(s3_f1 - s0_f1, 2),
            "S3_minus_S2_pp": s3_minus_s2_f1,
            "S3_minus_S2b_pp": s3_minus_s2b_f1,
            "S3_minus_S2_j_pp": s3_minus_s2_j,
            "S3_minus_S2b_j_pp": s3_minus_s2b_j,
            "S3_escalation_rate": s3_esc,
            "S4_AllOn_f1": s4_f1,
            "S4_escalation_rate": gate1["S4_AllOn"]["telemetry"]["escalation_rate"],
        },
        "gate2": g2_criteria,
    }


def cmd_preflight(args: argparse.Namespace) -> None:
    train_b, val_b, test_b = load_locomo_split118(
        args.locomo_data,
        test_json_path=args.test_json,
    )
    assert len(train_b.qas) == 152, f"Expected 152 train QA, got {len(train_b.qas)}"
    assert len(val_b.qas) == 81, f"Expected 81 val QA, got {len(val_b.qas)}"
    assert len(test_b.qas) == 1307, f"Expected 1307 test QA, got {len(test_b.qas)}"
    for b in (train_b, val_b, test_b):
        assert all(q.category != 5 for q in b.qas), f"Cat 5 leaked in {b.name}"

    embedder = ThreadSafeEmbedder(args.embed_model, device=args.embed_device)
    assert embedder.dim == 768, f"Expected 768-dim BGE embedder, got {embedder.dim}"

    llm = LLMClient(base_url=args.backbone_url, model=args.backbone_model, seed=42)
    res = llm.chat(
        [{"role": "user", "content": 'Reply with JSON: {"status": "ok"}'}],
        max_tokens=32,
        temperature=0.0,
        json_mode=True,
        phase="preflight",
    )
    assert res.json_valid, f"Backbone JSON smoke failed: {res.content!r}"
    print(
        json.dumps(
            {
                "preflight": "OK",
                "extraction_version": EXTRACTION_PROMPT_VERSION,
                "train_qa": len(train_b.qas),
                "val_qa": len(val_b.qas),
                "test_qa": len(test_b.qas),
                "embed_dim": embedder.dim,
                "backbone_model": args.backbone_model,
                "backbone_reply": res.parsed,
            },
            indent=2,
        )
    )


def cmd_smoke_gate(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    smoke_convs = [c.strip() for c in str(args.smoke_convs).split(",") if c.strip()]
    train_b, val_b, smoke_test_b = load_locomo_split118(
        args.locomo_data,
        test_json_path=args.test_json,
        smoke_convs=smoke_convs,
    )
    logger.info(
        "Loaded split118 smoke (%s): train=%d (%s), val=%d (%s), smoke_test=%d (%s)",
        EXTRACTION_PROMPT_VERSION,
        len(train_b.qas), train_b.conv_ids,
        len(val_b.qas), val_b.conv_ids,
        len(smoke_test_b.qas), smoke_test_b.conv_ids,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "cache")

    embedder = ThreadSafeEmbedder(args.embed_model, device=args.embed_device)
    assert embedder.dim == 768, f"Expected 768-dim BGE embedder, got {embedder.dim}"

    base_llm = LLMClient(base_url=args.backbone_url, model=args.backbone_model, seed=args.seed)
    store = ConversationMemoryStore(
        cache_dir=cache_dir,
        backbone_model=args.backbone_model,
        embedder=embedder,
        llm=base_llm,
        concurrency=args.concurrency,
    )
    judge_client = _make_judge_client(args)

    # ── Gate 1: Capability Ceiling Probe ──
    logger.info("=== STAGE 0 GATE 1: Capability Ceiling Probe (S0..S4 on %d smoke_test QA) ===", len(smoke_test_b.qas))
    reuse_map: dict[str, Any] = {}
    reuse_probes = {
        p.strip() for p in str(getattr(args, "reuse_gate1_probes", "") or "").split(",") if p.strip()
    }
    reuse_from = getattr(args, "reuse_gate1_from", None)
    if reuse_from and reuse_probes:
        prev_report = json.loads(Path(reuse_from).read_text(encoding="utf-8"))
        prev_g1 = prev_report.get("gate1") or {}
        for pname in reuse_probes:
            if pname in prev_g1:
                reuse_map[pname] = prev_g1[pname]

    gate1_results: dict[str, Any] = {}
    for name, h in gate1_static_harnesses().items():
        if name in reuse_map and reuse_map[name].get("harness") == h.to_dict():
            entry = dict(reuse_map[name])
            entry["reused_from"] = str(reuse_from)
            gate1_results[name] = entry
            logger.info(
                "Gate 1 [%s]: REUSED (exact harness match) F1=%.2f B1=%.2f J=%s",
                name,
                entry["scores"]["overall"]["f1"],
                entry["scores"]["overall"]["bleu1"],
                entry["scores"]["overall"]["llm_judge"],
            )
            continue
        logger.info("--- Gate 1 probe: %s ---", name)
        probe_llm = LLMClient(base_url=args.backbone_url, model=args.backbone_model, seed=args.seed)
        store.llm = probe_llm
        res = evaluate_frozen_harness(
            harness=h,
            test_bundle=smoke_test_b,
            store=store,
            llm=probe_llm,
            output_dir=out_dir / "gate1" / name,
            concurrency=args.concurrency,
            judge_client=judge_client,
            judge_concurrency=args.judge_concurrency,
        )
        gate1_results[name] = {
            "harness": h.to_dict(),
            "scores": res["scores"],
            "telemetry": res["telemetry"],
        }
        logger.info(
            "Gate 1 [%s]: F1=%.2f B1=%.2f J=%s words=%.1f esc=%.1f%% (%s) avg_tok=%.0f",
            name,
            res["scores"]["overall"]["f1"],
            res["scores"]["overall"]["bleu1"],
            res["scores"]["overall"]["llm_judge"],
            res["telemetry"]["avg_pred_words"],
            res["telemetry"]["escalation_rate"] * 100.0,
            res["telemetry"]["escalation_reasons"],
            res["telemetry"]["avg_infer_tokens"],
        )

    r0_smoke_f1 = gate1_results["S0_H0"]["scores"]["overall"]["f1"]

    # ── Gate 2: Pure 7B/8B Self-Evolution (4 Arms, atomic max_edits=1, Exploit-Before-Expand) ──
    gate2_arms = ["limited", "full", "dynamic_no_hint", "dynamic_hint"]
    logger.info("=== STAGE 0 GATE 2: 7-Round Pure Self-Evolution (%s, max_edits=%d) ===", ", ".join(gate2_arms), args.max_edits)
    gate2_results: dict[str, Any] = {}
    for arm_id in gate2_arms:
        logger.info("--- Gate 2 arm: %s (seed=%d, rounds=%d, max_edits=%d) ---", arm_id, args.seed, args.rounds, args.max_edits)
        arm_llm = LLMClient(base_url=args.backbone_url, model=args.backbone_model, seed=args.seed)
        store.llm = arm_llm
        arm_dir = out_dir / "gate2" / arm_id / f"seed_{args.seed}"
        evo = evolve_arm(
            arm_id=arm_id,
            train_bundle=train_b,
            val_bundle=val_b,
            store=store,
            llm=arm_llm,
            output_dir=arm_dir,
            rounds=args.rounds,
            max_edits=args.max_edits,
            train_regression_tol=0.02,
            seed=args.seed,
            concurrency=args.concurrency,
        )
        test_res = evaluate_frozen_harness(
            harness=evo["best_harness"],
            test_bundle=smoke_test_b,
            store=store,
            llm=arm_llm,
            output_dir=arm_dir / "test",
            concurrency=args.concurrency,
            judge_client=judge_client,
            judge_concurrency=args.judge_concurrency,
        )
        tf1 = test_res["scores"]["overall"]["f1"]
        gain_gap = _compute_gain_gap(
            best_val_f1=evo["summary"]["best_val_f1"],
            r0_val_f1=evo["summary"]["r0_val_f1"],
            smoke_test_f1=tf1,
            r0_smoke_test_f1=r0_smoke_f1,
        )
        evo["summary"]["gain_gap"] = gain_gap
        evo["summary"]["smoke_test_gain_pp"] = round(tf1 - r0_smoke_f1, 2)
        evo["summary"]["val_minus_test_gap"] = round(evo["summary"]["best_val_f1"] - tf1, 2)

        snap = arm_llm.ledger.snapshot()
        non_judge_models = sorted(
            {m for p, ms in snap["models_by_phase"].items() if p != "judge" for m in ms}
        )
        manifest = {
            "git_sha": _git_sha(),
            "extraction_version": EXTRACTION_PROMPT_VERSION,
            "arm_id": arm_id,
            "seed": args.seed,
            "max_edits": args.max_edits,
            "backbone_model": args.backbone_model,
            "optimizer_model": args.backbone_model,
            "pure_self_evolution_verified": non_judge_models == [args.backbone_model],
            "non_judge_models_observed": non_judge_models,
            "embed_model": args.embed_model,
            "embed_dim": embedder.dim,
            "judge_model": judge_client.model if judge_client else None,
            "train_convs": train_b.conv_ids,
            "val_convs": val_b.conv_ids,
            "test_convs": smoke_test_b.conv_ids,
            "locomo_sha256": train_b.source_sha256,
        }
        (arm_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        gate2_results[arm_id] = {
            "manifest": manifest,
            "evolution": evo["summary"],
            "best_harness": evo["best_harness"].to_dict(),
            "timeline": evo["timeline"],
            "test": {
                "scores": test_res["scores"],
                "telemetry": test_res["telemetry"],
            },
        }
        logger.info(
            "Gate 2 [%s]: Val=%.2f(d=%+.2f) -> Test F1=%.2f(d=%+.2f) B1=%.2f J=%s gain_gap=%+.2f rb=%.1f%% admit=%s esc=%.1f%%",
            arm_id,
            evo["summary"]["best_val_f1"],
            evo["summary"]["val_gain_pp"],
            tf1,
            tf1 - r0_smoke_f1,
            test_res["scores"]["overall"]["bleu1"],
            test_res["scores"]["overall"]["llm_judge"],
            gain_gap,
            evo["summary"]["rollback_rate"] * 100.0,
            [a["capability"] for a in evo["summary"]["admitted_capabilities"]],
            test_res["telemetry"]["escalation_rate"] * 100.0,
        )

    # Record M0 raw & M1 consolidated (dedup=0.92) memory counts for all 4 conversations
    h0 = default_h0()
    h_m1 = h0.clone()
    h_m1.enable_memory_consolidation = True
    h_m1.dedup_sim_threshold = 0.92
    m0_counts: dict[str, int] = {}
    m1_dedup92_counts: dict[str, int] = {}
    for b in (train_b, val_b, smoke_test_b):
        for cid, conv in b.conversations.items():
            m0_counts[cid] = len(store.get_memories(conv, h0, phase="evolution_extract"))
            m1_dedup92_counts[cid] = len(store.get_index(conv, h_m1, phase="evolution_extract")[0])

    assessment = _assess_smoke_gates(gate1_results, gate2_results)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "extraction_version": EXTRACTION_PROMPT_VERSION,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "backbone_model": args.backbone_model,
        "embed_model": args.embed_model,
        "judge_model": judge_client.model if judge_client else None,
        "seed": args.seed,
        "rounds": args.rounds,
        "max_edits": args.max_edits,
        "m0_memory_counts": m0_counts,
        "m1_dedup92_memory_counts": m1_dedup92_counts,
        "splits": {
            "train": {"convs": train_b.conv_ids, "n_qa": len(train_b.qas)},
            "val": {"convs": val_b.conv_ids, "n_qa": len(val_b.qas)},
            "smoke_test": {"convs": smoke_test_b.conv_ids, "n_qa": len(smoke_test_b.qas)},
        },
        "assessment": assessment,
        "gate1": gate1_results,
        "gate2": gate2_results,
    }
    report_name = str(getattr(args, "report_name", None) or "smoke_gate_report.json")
    report_path = out_dir / report_name
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if report_name != "smoke_gate_report.json":
        (out_dir / "smoke_gate_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Smoke gate complete: OVERALL=%s | m0_counts=%s | report=%s", assessment["overall_verdict"], m0_counts, report_path)
    print(json.dumps(assessment, ensure_ascii=False, indent=2))


def cmd_evolve(args: argparse.Namespace) -> None:
    smoke_convs = [c.strip() for c in str(args.smoke_convs).split(",") if c.strip()] if args.smoke_convs else None
    train_b, val_b, test_b = load_locomo_split118(
        args.locomo_data,
        test_json_path=args.test_json,
        smoke_convs=smoke_convs,
    )
    out_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir.parent / "cache")

    embedder = ThreadSafeEmbedder(args.embed_model, device=args.embed_device)
    llm = LLMClient(base_url=args.backbone_url, model=args.backbone_model, seed=args.seed)
    store = ConversationMemoryStore(
        cache_dir=cache_dir,
        backbone_model=args.backbone_model,
        embedder=embedder,
        llm=llm,
        concurrency=args.concurrency,
    )
    judge_client = _make_judge_client(args)

    evo = evolve_arm(
        arm_id=args.arm,
        train_bundle=train_b,
        val_bundle=val_b,
        store=store,
        llm=llm,
        output_dir=out_dir,
        rounds=args.rounds,
        max_edits=args.max_edits,
        train_regression_tol=0.02,
        seed=args.seed,
        concurrency=args.concurrency,
    )
    test_res = evaluate_frozen_harness(
        harness=evo["best_harness"],
        test_bundle=test_b,
        store=store,
        llm=llm,
        output_dir=out_dir / "test",
        concurrency=args.concurrency,
        judge_client=judge_client,
        judge_concurrency=args.judge_concurrency,
    )
    snap = llm.ledger.snapshot()
    non_judge_models = sorted({m for p, ms in snap["models_by_phase"].items() if p != "judge" for m in ms})
    manifest = {
        "git_sha": _git_sha(),
        "extraction_version": EXTRACTION_PROMPT_VERSION,
        "arm_id": args.arm,
        "seed": args.seed,
        "max_edits": args.max_edits,
        "backbone_model": args.backbone_model,
        "optimizer_model": args.backbone_model,
        "pure_self_evolution_verified": non_judge_models == [args.backbone_model],
        "embed_model": args.embed_model,
        "judge_model": judge_client.model if judge_client else None,
        "n_test": len(test_b.qas),
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"evolution": evo["summary"], "test_scores": test_res["scores"]}, indent=2))


def cmd_eval_frozen(args: argparse.Namespace) -> None:
    smoke_convs = [c.strip() for c in str(args.smoke_convs).split(",") if c.strip()] if args.smoke_convs else None
    _, _, test_b = load_locomo_split118(
        args.locomo_data,
        test_json_path=args.test_json,
        smoke_convs=smoke_convs,
    )
    harness = HarnessState.from_dict(json.loads(Path(args.harness_from).read_text(encoding="utf-8")))
    out_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir.parent / "cache")

    embedder = ThreadSafeEmbedder(args.embed_model, device=args.embed_device)
    llm = LLMClient(base_url=args.backbone_url, model=args.backbone_model, seed=args.seed)
    store = ConversationMemoryStore(
        cache_dir=cache_dir,
        backbone_model=args.backbone_model,
        embedder=embedder,
        llm=llm,
        concurrency=args.concurrency,
    )
    judge_client = _make_judge_client(args)
    res = evaluate_frozen_harness(
        harness=harness,
        test_bundle=test_b,
        store=store,
        llm=llm,
        output_dir=out_dir,
        concurrency=args.concurrency,
        judge_client=judge_client,
        judge_concurrency=args.judge_concurrency,
    )
    print(json.dumps(res["scores"], indent=2))


def cmd_transfer(args: argparse.Namespace) -> None:
    harness = HarnessState.from_dict(json.loads(Path(args.harness_from).read_text(encoding="utf-8")))
    if args.target_dataset == "longmemeval_oracle":
        target_b = load_longmemeval_oracle(args.target_data)
    elif args.target_dataset == "locomo_test":
        _, _, target_b = load_locomo_split118(args.target_data, test_json_path=args.test_json)
    else:
        raise ValueError(f"Unsupported target_dataset: {args.target_dataset}")

    out_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir.parent / "cache")
    embedder = ThreadSafeEmbedder(args.embed_model, device=args.embed_device)
    llm = LLMClient(base_url=args.backbone_url, model=args.backbone_model, seed=args.seed)
    store = ConversationMemoryStore(
        cache_dir=cache_dir,
        backbone_model=args.backbone_model,
        embedder=embedder,
        llm=llm,
        concurrency=args.concurrency,
    )
    judge_client = _make_judge_client(args)
    res = evaluate_frozen_harness(
        harness=harness,
        test_bundle=target_b,
        store=store,
        llm=llm,
        output_dir=out_dir,
        concurrency=args.concurrency,
        judge_client=judge_client,
        judge_concurrency=args.judge_concurrency,
    )
    print(json.dumps(res["scores"], indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EvoSpace v2 (ACL 2027) Unified Runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--embed-model", default="BAAI/bge-base-en-v1.5")
        sp.add_argument("--embed-device", default="cpu")
        sp.add_argument("--backbone-model", required=True)
        sp.add_argument("--backbone-url", required=True, help="Comma-separated vLLM OpenAI base URL(s)")
        sp.add_argument("--judge-url", default=None)
        sp.add_argument("--judge-model", default=None)
        sp.add_argument("--judge-api-key", default=None)
        sp.add_argument("--no-judge", action="store_true")
        sp.add_argument("--judge-concurrency", type=int, default=16)
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--concurrency", type=int, default=32)
        sp.add_argument("--cache-dir", default=None)

    sp_pre = sub.add_parser("preflight")
    sp_pre.add_argument("--locomo-data", required=True)
    sp_pre.add_argument("--test-json", default=None)
    _add_common(sp_pre)
    sp_pre.set_defaults(func=cmd_preflight)

    sp_sg = sub.add_parser("smoke-gate")
    sp_sg.add_argument("--locomo-data", required=True)
    sp_sg.add_argument("--test-json", default=None)
    sp_sg.add_argument("--smoke-convs", default="conv-41,conv-42")
    sp_sg.add_argument("--rounds", type=int, default=7)
    sp_sg.add_argument("--max-edits", type=int, default=1)
    sp_sg.add_argument("--output-dir", required=True)
    sp_sg.add_argument("--reuse-gate1-from", default=None, help="Optional previous smoke_gate_report.json to reuse exact-match Gate 1 probes")
    sp_sg.add_argument("--reuse-gate1-probes", default="", help="Comma-separated Gate 1 probe names eligible for reuse (e.g. S0_H0)")
    sp_sg.add_argument("--report-name", default="smoke_gate_report.json", help="Output report filename inside --output-dir")
    _add_common(sp_sg)
    sp_sg.set_defaults(func=cmd_smoke_gate)

    sp_ev = sub.add_parser("evolve")
    sp_ev.add_argument("--arm", choices=sorted(ARM_SPECS.keys()), required=True)
    sp_ev.add_argument("--locomo-data", required=True)
    sp_ev.add_argument("--test-json", default=None)
    sp_ev.add_argument("--smoke-convs", default=None)
    sp_ev.add_argument("--rounds", type=int, default=7)
    sp_ev.add_argument("--max-edits", type=int, default=1)
    sp_ev.add_argument("--output-dir", required=True)
    _add_common(sp_ev)
    sp_ev.set_defaults(func=cmd_evolve)

    sp_ef = sub.add_parser("eval-frozen")
    sp_ef.add_argument("--harness-from", required=True)
    sp_ef.add_argument("--locomo-data", required=True)
    sp_ef.add_argument("--test-json", default=None)
    sp_ef.add_argument("--smoke-convs", default=None)
    sp_ef.add_argument("--output-dir", required=True)
    _add_common(sp_ef)
    sp_ef.set_defaults(func=cmd_eval_frozen)

    sp_tr = sub.add_parser("transfer")
    sp_tr.add_argument("--harness-from", required=True)
    sp_tr.add_argument("--target-dataset", choices=["longmemeval_oracle", "locomo_test"], required=True)
    sp_tr.add_argument("--target-data", required=True)
    sp_tr.add_argument("--test-json", default=None)
    sp_tr.add_argument("--output-dir", required=True)
    _add_common(sp_tr)
    sp_tr.set_defaults(func=cmd_transfer)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
