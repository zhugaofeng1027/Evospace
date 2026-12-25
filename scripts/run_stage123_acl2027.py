#!/usr/bin/env python3
"""Resumable Stage 1-3 ACL 2027 Orchestrator for EvoSpace v2 (FROZEN Round 7 code).

Strictly enforces:
- ZERO modifications to evospace/evospace_v2/* (verified via SHA-256 fingerprint).
- Exact Memory-R1 split118 zero-leakage split: Train=conv-26 (152), Val=conv-30 (81), Test=conv-41..50 (1,307, Cat 5=0).
- 100% pure self-evolution per backbone (Qwen2.5-7B-Instruct / Llama-3.1-8B-Instruct) with isolated M0 caches.
- Unified local BGE-base-en-v1.5 embeddings (768-dim, CPU, 0 OpenAI calls).
- LLM-as-a-Judge skipped during Stage 1-3 (saved as Memory-R1 predictions.json for batch Gemini 3.8 Flash judging).
- Full resume-from-checkpoint at (backbone, arm, seed) granularity + automatic CSV/manifest refresh after every stage.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import statistics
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
    EXTRACTION_PROMPT_VERSION,
    HarnessState,
    default_h0,
)
from evospace.evospace_v2.data_splits import (
    SplitBundle,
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
logger = logging.getLogger("run_stage123_acl2027")

BACKBONE_CONFIGS: dict[str, dict[str, str]] = {
    "qwen25_7b": {
        "model_name": "Qwen/Qwen2.5-7B-Instruct",
        "slug": "qwen25_7b",
    },
    "llama31_8b": {
        "model_name": "meta-llama/Llama-3.1-8B-Instruct",
        "slug": "llama31_8b",
    },
}

SEEDS: tuple[int, ...] = (42, 43, 44)
STAGE1_STATIC_ARMS: tuple[str, ...] = ("H_0", "all_on")
STAGE1_EVO_ARMS: tuple[str, ...] = ("dynamic_hint", "limited", "full", "gepa_prompt_only")
STAGE2A_QWEN_ARMS: tuple[str, ...] = ("dynamic_no_hint", "scheduled_no_hint", "scheduled_hint", "random")
STAGE2A_LLAMA_CORE_ARMS: tuple[str, ...] = ("dynamic_no_hint",)
STAGE2A_LLAMA_EXTRA_ARMS: tuple[str, ...] = ("scheduled_no_hint", "scheduled_hint", "random")
STAGE2B_QWEN_ARMS: tuple[str, ...] = ("wo_mlookup", "wo_memory", "wo_prompt", "wo_retrieval")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _evospace_v2_fingerprint() -> dict[str, str]:
    pkg = REPO_ROOT / "evospace" / "evospace_v2"
    per_file: dict[str, str] = {}
    h_all = hashlib.sha256()
    for p in sorted(pkg.glob("*.py")):
        b = p.read_bytes()
        digest = hashlib.sha256(b).hexdigest()[:16]
        per_file[p.name] = digest
        h_all.update(p.name.encode("utf-8"))
        h_all.update(b)
    return {"combined_sha256": h_all.hexdigest(), "files": per_file}


def _is_test_complete(run_dir: Path, expected_n: int) -> bool:
    pred_p = run_dir / "test" / "predictions.json"
    score_p = run_dir / "test" / "scores.json"
    tel_p = run_dir / "test" / "telemetry.json"
    if not (pred_p.exists() and score_p.exists() and tel_p.exists()):
        return False
    try:
        scores = _read_json(score_p)
        if int(scores.get("n_total", -1)) != expected_n:
            return False
        preds = _read_json(pred_p)
        total_preds = sum(len(v) for v in preds.values()) if isinstance(preds, dict) else 0
        if total_preds != expected_n:
            return False
        return True
    except Exception:
        return False


def _is_evo_complete(run_dir: Path) -> bool:
    return (run_dir / "best_harness.json").exists() and (run_dir / "evolution_summary.json").exists()


def _load_harness(run_dir: Path) -> HarnessState:
    return HarnessState.from_dict(_read_json(run_dir / "best_harness.json"))


def _preextract_m0(
    *,
    bundles: list[SplitBundle],
    store: ConversationMemoryStore,
    backbone_url: str,
    backbone_model: str,
    seed: int = 42,
    concurrency: int = 32,
) -> dict[str, int]:
    """Pre-extract M0 memories ONCE per conversation so all experimental arms have 0 extraction calls."""
    import concurrent.futures

    h0 = default_h0()
    pre_llm = LLMClient(
        base_url=backbone_url,
        model=backbone_model,
        seed=seed,
        timeout_s=600.0,
        ledger=UsageLedger(),
    )
    unique_convs = {}
    for b in bundles:
        for cid, conv in b.conversations.items():
            unique_convs.setdefault(cid, conv)

    counts: dict[str, int] = {}
    t0 = time.perf_counter()
    if len(unique_convs) > 12 and concurrency > 1:
        # Many small conversations (e.g., LongMemEval-Oracle 500 haystacks): parallelize across conversations
        # Cap concurrency to avoid overloading vLLM decode throughput and hitting per-request timeouts.
        outer_workers = min(int(concurrency), 24, len(unique_convs))

        def _do_one(item):
            cid, conv = item
            mems = store.get_memories(conv, h0, phase="m0_preextract", llm=pre_llm)
            return cid, len(mems)

        done_cnt = 0
        total_cnt = len(unique_convs)
        with concurrent.futures.ThreadPoolExecutor(max_workers=outer_workers) as ex:
            futs = [ex.submit(_do_one, it) for it in unique_convs.items()]
            for fut in concurrent.futures.as_completed(futs):
                cid, n_m = fut.result()
                counts[cid] = n_m
                done_cnt += 1
                if done_cnt % 50 == 0 or done_cnt == total_cnt:
                    logger.info(
                        "[M0 pre-extract progress %s] %d/%d ready (mems=%d, elapsed=%.1fs)",
                        backbone_model,
                        done_cnt,
                        total_cnt,
                        sum(counts.values()),
                        time.perf_counter() - t0,
                    )
    else:
        for cid, conv in unique_convs.items():
            mems = store.get_memories(conv, h0, phase="m0_preextract", llm=pre_llm)
            counts[cid] = len(mems)

    snap = pre_llm.ledger.snapshot()
    calls = snap["totals"]["calls"]
    logger.info(
        "[M0 pre-extract %s] %d conversations ready (total_mems=%d, new_llm_calls=%d, elapsed=%.1fs)",
        backbone_model,
        len(counts),
        sum(counts.values()),
        calls,
        time.perf_counter() - t0,
    )
    return counts


def _record_manifest(
    *,
    run_dir: Path,
    backbone_key: str,
    backbone_model: str,
    arm_id: str,
    seed: int,
    rounds: int,
    max_edits: int,
    embed_model: str,
    embed_dim: int,
    train_b: SplitBundle | None,
    val_b: SplitBundle | None,
    test_b: SplitBundle,
    llm: LLMClient,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    snap = llm.ledger.snapshot()
    by_phase = snap.get("by_phase", {})
    non_judge_models = sorted(
        {m for p, ms in snap.get("models_by_phase", {}).items() if p != "judge" for m in ms}
    )
    pure_ok = (len(non_judge_models) == 0) or (non_judge_models == [backbone_model])
    evo_extract_calls = int(by_phase.get("evolution_extract", {}).get("calls", 0))
    test_ingest_calls = int(by_phase.get("test_ingestion", {}).get("calls", 0))

    manifest = {
        "git_sha": _git_sha(),
        "evospace_v2_sha256": _evospace_v2_fingerprint()["combined_sha256"],
        "extraction_version": EXTRACTION_PROMPT_VERSION,
        "backbone_key": backbone_key,
        "backbone_model": backbone_model,
        "optimizer_model": backbone_model,
        "arm_id": arm_id,
        "seed": seed,
        "rounds": rounds,
        "max_edits": max_edits,
        "pure_self_evolution_verified": pure_ok,
        "non_judge_models_observed": non_judge_models,
        "evolution_extract_calls": evo_extract_calls,
        "test_ingestion_calls": test_ingest_calls,
        "embed_model": embed_model,
        "embed_dim": embed_dim,
        "judge_model": None,
        "train_convs": train_b.conv_ids if train_b else [],
        "val_convs": val_b.conv_ids if val_b else [],
        "test_convs": test_b.conv_ids,
        "n_test": len(test_b.qas),
        "source_sha256": test_b.source_sha256,
        "completed_at": _utc_now(),
    }
    if extra:
        manifest.update(extra)
    _write_json(run_dir / "run_manifest.json", manifest)
    if not pure_ok:
        raise AssertionError(f"Pure self-evolution VIOLATED on {run_dir}: {non_judge_models} != [{backbone_model}]")
    if evo_extract_calls != 0 or test_ingest_calls != 0:
        raise AssertionError(
            f"Expected 0 extraction calls after M0 cache pre-build on {run_dir}, "
            f"got evolution_extract={evo_extract_calls}, test_ingestion={test_ingest_calls}"
        )
    return manifest


def _run_static_h0(
    *,
    run_dir: Path,
    backbone_key: str,
    backbone_model: str,
    backbone_url: str,
    train_b: SplitBundle,
    val_b: SplitBundle,
    test_b: SplitBundle,
    store: ConversationMemoryStore,
    embed_model: str,
    embed_dim: int,
    concurrency: int,
    seed: int = 42,
) -> None:
    if _is_test_complete(run_dir, len(test_b.qas)):
        logger.info("[SKIP] %s/H_0/seed_%d already complete (n=%d)", backbone_key, seed, len(test_b.qas))
        return
    logger.info("[RUN] %s / H_0 / seed=%d (static baseline on %d QA)...", backbone_key, seed, len(test_b.qas))
    run_dir.mkdir(parents=True, exist_ok=True)
    h0 = default_h0()
    _write_json(run_dir / "best_harness.json", h0.to_dict())
    llm = LLMClient(base_url=backbone_url, model=backbone_model, seed=seed, ledger=UsageLedger())
    store.llm = llm
    res = evaluate_frozen_harness(
        harness=h0,
        test_bundle=test_b,
        store=store,
        llm=llm,
        output_dir=run_dir / "test",
        concurrency=concurrency,
        judge_client=None,
    )
    _record_manifest(
        run_dir=run_dir,
        backbone_key=backbone_key,
        backbone_model=backbone_model,
        arm_id="H_0",
        seed=seed,
        rounds=0,
        max_edits=0,
        embed_model=embed_model,
        embed_dim=embed_dim,
        train_b=train_b,
        val_b=val_b,
        test_b=test_b,
        llm=llm,
    )
    logger.info(
        "[DONE] %s / H_0: F1=%.2f B1=%.2f avg_tok=%.0f elapsed=%.1fs",
        backbone_key,
        res["scores"]["overall"]["f1"],
        res["scores"]["overall"]["bleu1"],
        res["telemetry"]["avg_infer_tokens"],
        res["telemetry"]["elapsed_s"],
    )


def _run_arm_seed(
    *,
    run_dir: Path,
    backbone_key: str,
    backbone_model: str,
    backbone_url: str,
    arm_id: str,
    seed: int,
    rounds: int,
    max_edits: int,
    train_b: SplitBundle,
    val_b: SplitBundle,
    test_b: SplitBundle,
    store: ConversationMemoryStore,
    embed_model: str,
    embed_dim: int,
    concurrency: int,
    evo_only: bool = False,
) -> dict[str, Any]:
    if not evo_only and _is_test_complete(run_dir, len(test_b.qas)):
        logger.info("[SKIP] %s/%s/seed_%d already complete (n=%d)", backbone_key, arm_id, seed, len(test_b.qas))
        return _read_json(run_dir / "evolution_summary.json") if (run_dir / "evolution_summary.json").exists() else {}

    run_dir.mkdir(parents=True, exist_ok=True)
    llm = LLMClient(base_url=backbone_url, model=backbone_model, seed=seed, ledger=UsageLedger())
    store.llm = llm

    if _is_evo_complete(run_dir):
        logger.info("[RESUME] %s/%s/seed_%d reusing finished evolution -> running frozen test...", backbone_key, arm_id, seed)
        best_harness = _load_harness(run_dir)
        evo_summary = _read_json(run_dir / "evolution_summary.json")
    else:
        logger.info("[RUN EVO] %s / %s / seed=%d (rounds=%d, max_edits=%d)...", backbone_key, arm_id, seed, rounds, max_edits)
        evo = evolve_arm(
            arm_id=arm_id,
            train_bundle=train_b,
            val_bundle=val_b,
            store=store,
            llm=llm,
            output_dir=run_dir,
            rounds=rounds,
            max_edits=max_edits,
            train_regression_tol=0.02,
            seed=seed,
            concurrency=concurrency,
        )
        best_harness = evo["best_harness"]
        evo_summary = evo["summary"]
        logger.info(
            "[DONE EVO] %s / %s / seed=%d: R0_Val=%.2f -> Best_Val=%.2f@R%d rb=%.1f%% json=%.1f%% admit=%s",
            backbone_key,
            arm_id,
            seed,
            evo_summary.get("r0_val_f1", 0.0),
            evo_summary.get("best_val_f1", 0.0),
            evo_summary.get("best_round", 0),
            evo_summary.get("rollback_rate", 0.0) * 100.0,
            evo_summary.get("meta_json_valid_rate", 1.0) * 100.0,
            [a["capability"] for a in evo_summary.get("admitted_capabilities", [])],
        )

    if evo_only:
        return evo_summary

    logger.info("[RUN TEST] %s / %s / seed=%d on %d QA (zero judge)...", backbone_key, arm_id, seed, len(test_b.qas))
    res = evaluate_frozen_harness(
        harness=best_harness,
        test_bundle=test_b,
        store=store,
        llm=llm,
        output_dir=run_dir / "test",
        concurrency=concurrency,
        judge_client=None,
    )
    _record_manifest(
        run_dir=run_dir,
        backbone_key=backbone_key,
        backbone_model=backbone_model,
        arm_id=arm_id,
        seed=seed,
        rounds=0 if arm_id == "all_on" else rounds,
        max_edits=0 if arm_id == "all_on" else max_edits,
        embed_model=embed_model,
        embed_dim=embed_dim,
        train_b=train_b,
        val_b=val_b,
        test_b=test_b,
        llm=llm,
    )
    logger.info(
        "[DONE TEST] %s / %s / seed=%d: F1=%.2f B1=%.2f esc=%.1f%% avg_tok=%.0f elapsed=%.1fs",
        backbone_key,
        arm_id,
        seed,
        res["scores"]["overall"]["f1"],
        res["scores"]["overall"]["bleu1"],
        res["telemetry"]["escalation_rate"] * 100.0,
        res["telemetry"]["avg_infer_tokens"],
        res["telemetry"]["elapsed_s"],
    )
    return evo_summary


def _run_llama_precheck(
    *,
    out_root: Path,
    backbone_url: str,
    train_b: SplitBundle,
    val_b: SplitBundle,
    test_b: SplitBundle,
    store: ConversationMemoryStore,
    embed_model: str,
    embed_dim: int,
    concurrency: int,
    rounds: int,
    max_edits: int,
) -> dict[str, Any]:
    """Mandatory 5-minute Llama-3.1-8B precheck on dynamic_hint seed=42 (conv-26/30)."""
    precheck_path = out_root / "llama31_8b" / "precheck.json"
    if precheck_path.exists():
        prev = _read_json(precheck_path)
        if prev.get("passed"):
            logger.info("[PRECHECK] Reusing PASSED Llama-3.1-8B precheck: %s", prev)
            return prev

    # Pre-extract ONLY conv-26 and conv-30 before precheck so it finishes fast (~5 min)
    _preextract_m0(
        bundles=[train_b, val_b],
        store=store,
        backbone_url=backbone_url,
        backbone_model=BACKBONE_CONFIGS["llama31_8b"]["model_name"],
        seed=42,
    )
    run_dir = out_root / "llama31_8b" / "dynamic_hint" / "seed_42"
    evo_summary = _run_arm_seed(
        run_dir=run_dir,
        backbone_key="llama31_8b",
        backbone_model=BACKBONE_CONFIGS["llama31_8b"]["model_name"],
        backbone_url=backbone_url,
        arm_id="dynamic_hint",
        seed=42,
        rounds=rounds,
        max_edits=max_edits,
        train_b=train_b,
        val_b=val_b,
        test_b=test_b,
        store=store,
        embed_model=embed_model,
        embed_dim=embed_dim,
        concurrency=concurrency,
        evo_only=True,
    )
    json_rate = float(evo_summary.get("meta_json_valid_rate", 0.0))
    r0_val = float(evo_summary.get("r0_val_f1", 0.0))
    best_val = float(evo_summary.get("best_val_f1", 0.0))
    val_gain = round(best_val - r0_val, 2)
    passed = (json_rate >= 0.95 - 1e-9) and (best_val > r0_val + 5.0)
    verdict = {
        "checked_at": _utc_now(),
        "backbone_model": BACKBONE_CONFIGS["llama31_8b"]["model_name"],
        "meta_json_valid_rate": json_rate,
        "r0_val_f1": r0_val,
        "best_val_f1": best_val,
        "val_gain_pp": val_gain,
        "admitted_capabilities": [a["capability"] for a in evo_summary.get("admitted_capabilities", [])],
        "rollback_rate": evo_summary.get("rollback_rate"),
        "passed": passed,
        "criteria": "meta_json_valid_rate >= 0.95 AND best_val_f1 > r0_val_f1 + 5.0",
    }
    _write_json(precheck_path, verdict)
    logger.info("[LLAMA PRECHECK] passed=%s | json=%.3f | R0_Val=%.2f -> Best_Val=%.2f (d=%+.2f)", passed, json_rate, r0_val, best_val, val_gain)
    return verdict


def _run_frozen_eval_job(
    *,
    run_dir: Path,
    harness: HarnessState,
    harness_source: str,
    backbone_key: str,
    backbone_model: str,
    backbone_url: str,
    arm_label: str,
    seed: int,
    test_b: SplitBundle,
    store: ConversationMemoryStore,
    embed_model: str,
    embed_dim: int,
    concurrency: int,
) -> None:
    if _is_test_complete(run_dir, len(test_b.qas)):
        logger.info("[SKIP TRANSFER] %s already complete (n=%d)", run_dir, len(test_b.qas))
        return
    logger.info("[RUN TRANSFER] %s (%s on %s, n=%d QA)...", arm_label, harness_source, backbone_key, len(test_b.qas))
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "best_harness.json", harness.to_dict())
    llm = LLMClient(
        base_url=backbone_url,
        model=backbone_model,
        seed=seed,
        timeout_s=360.0,
        ledger=UsageLedger(),
    )
    store.llm = llm
    res = evaluate_frozen_harness(
        harness=harness,
        test_bundle=test_b,
        store=store,
        llm=llm,
        output_dir=run_dir / "test",
        concurrency=concurrency,
        judge_client=None,
    )
    # For LongMemEval-Oracle, also save per-question-type F1/B1 breakdown
    if test_b.name == "longmemeval_oracle":
        qtype_by_qid = {q.qid: str(q.extra.get("question_type", "unknown")) for q in test_b.qas}
        eval_by_conv = _read_json(run_dir / "test" / "eval_metrics.json")
        by_qtype: dict[str, list[dict[str, Any]]] = {}
        for rows in eval_by_conv.values():
            for row in rows:
                qt = qtype_by_qid.get(row.get("qid", ""), "unknown")
                by_qtype.setdefault(qt, []).append(row)
        qtype_summary = {
            qt: {
                "n": len(items),
                "f1": round(sum(x["f1_score"] for x in items) / len(items) * 100.0, 2),
                "bleu1": round(sum(x["bleu_score"] for x in items) / len(items) * 100.0, 2),
            }
            for qt, items in sorted(by_qtype.items())
            if items
        }
        _write_json(run_dir / "test" / "by_question_type.json", qtype_summary)

    _record_manifest(
        run_dir=run_dir,
        backbone_key=backbone_key,
        backbone_model=backbone_model,
        arm_id=arm_label,
        seed=seed,
        rounds=0,
        max_edits=0,
        embed_model=embed_model,
        embed_dim=embed_dim,
        train_b=None,
        val_b=None,
        test_b=test_b,
        llm=llm,
        extra={"harness_source": harness_source, "benchmark": test_b.name},
    )
    logger.info(
        "[DONE TRANSFER] %s: F1=%.2f B1=%.2f esc=%.1f%% avg_tok=%.0f elapsed=%.1fs",
        arm_label,
        res["scores"]["overall"]["f1"],
        res["scores"]["overall"]["bleu1"],
        res["telemetry"]["escalation_rate"] * 100.0,
        res["telemetry"]["avg_infer_tokens"],
        res["telemetry"]["elapsed_s"],
    )


def _select_best_val_seed(out_root: Path, backbone_key: str) -> tuple[int, Path, float] | None:
    best: tuple[float, int, Path] | None = None
    for s in SEEDS:
        rd = out_root / backbone_key / "dynamic_hint" / f"seed_{s}"
        ev_p = rd / "evolution_summary.json"
        h_p = rd / "best_harness.json"
        if ev_p.exists() and h_p.exists():
            ev = _read_json(ev_p)
            val_f1 = float(ev.get("best_val_f1", -1.0))
            if best is None or val_f1 > best[0]:
                best = (val_f1, s, rd)
    if best is None:
        return None
    return best[1], best[2], best[0]


def _mean_sd(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return round(m, 2), round(sd, 2)


def _collect_run_metrics(out_root: Path, backbone_key: str, arm_id: str, seed: int, h0_test_f1: float | None) -> dict[str, Any] | None:
    rd = out_root / backbone_key / arm_id / f"seed_{seed}"
    score_p = rd / "test" / "scores.json"
    tel_p = rd / "test" / "telemetry.json"
    if not (score_p.exists() and tel_p.exists()):
        return None
    sc = _read_json(score_p)
    tel = _read_json(tel_p)
    ev = _read_json(rd / "evolution_summary.json") if (rd / "evolution_summary.json").exists() else {}
    man = _read_json(rd / "run_manifest.json") if (rd / "run_manifest.json").exists() else {}

    tf1 = float(sc["overall"]["f1"])
    tb1 = float(sc["overall"]["bleu1"])
    by_cat = sc.get("by_category", {})
    c_f1 = {str(c): float(by_cat.get(str(c), {}).get("f1", 0.0)) for c in (1, 2, 3, 4)}

    best_val = ev.get("best_val_f1")
    r0_val = ev.get("r0_val_f1")
    vmt = round(float(best_val) - tf1, 2) if best_val is not None else None
    if best_val is not None and r0_val is not None and h0_test_f1 is not None:
        gg = round((float(best_val) - float(r0_val)) - (tf1 - float(h0_test_f1)), 2)
    else:
        gg = None

    evo_tok = int((ev.get("evolution_tokens") or {}).get("total_tokens", 0))
    return {
        "backbone": backbone_key,
        "arm": arm_id,
        "seed": seed,
        "n_test": int(sc.get("n_total", 0)),
        "f1": tf1,
        "bleu1": tb1,
        "c1_f1": c_f1["1"],
        "c2_f1": c_f1["2"],
        "c3_f1": c_f1["3"],
        "c4_f1": c_f1["4"],
        "m2_esc_pct": round(float(tel.get("escalation_rate", 0.0)) * 100.0, 2),
        "avg_infer_tokens": float(tel.get("avg_infer_tokens", 0.0)),
        "avg_pred_words": float(tel.get("avg_pred_words", 0.0)),
        "abstention_pct": round(float(tel.get("abstention_rate", 0.0)) * 100.0, 2),
        "best_val_f1": float(best_val) if best_val is not None else None,
        "val_minus_test_gap": vmt,
        "gain_gap": gg,
        "rollback_pct": round(float(ev["rollback_rate"]) * 100.0, 2) if "rollback_rate" in ev else None,
        "meta_json_valid_pct": round(float(ev["meta_json_valid_rate"]) * 100.0, 2) if "meta_json_valid_rate" in ev else None,
        "n_distinct_admitted": ev.get("n_distinct_admitted"),
        "admitted_components": ",".join(ev.get("admitted_components", [])),
        "evo_tokens": evo_tok,
        "test_elapsed_s": float(tel.get("elapsed_s", 0.0)),
        "pure_verified": man.get("pure_self_evolution_verified"),
        "predictions_path": str(rd / "test" / "predictions.json"),
        "scores_path": str(score_p),
    }


def _aggregate_arm_rows(rows: list[dict[str, Any]], backbone_key: str, arm_id: str) -> dict[str, Any]:
    def _ms(key: str) -> tuple[float | None, float | None]:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return _mean_sd(vals)

    f1_m, f1_s = _ms("f1")
    b1_m, b1_s = _ms("bleu1")
    c1_m, _ = _ms("c1_f1")
    c2_m, _ = _ms("c2_f1")
    c3_m, _ = _ms("c3_f1")
    c4_m, _ = _ms("c4_f1")
    esc_m, esc_s = _ms("m2_esc_pct")
    tok_m, _ = _ms("avg_infer_tokens")
    vmt_m, _ = _ms("val_minus_test_gap")
    gg_m, _ = _ms("gain_gap")
    rb_m, _ = _ms("rollback_pct")
    jv_m, _ = _ms("meta_json_valid_pct")
    adm_m, _ = _ms("n_distinct_admitted")
    evo_tok_m, _ = _ms("evo_tokens")
    el_m, _ = _ms("test_elapsed_s")

    return {
        "backbone": backbone_key,
        "arm": arm_id,
        "n_seeds": len(rows),
        "seeds": ",".join(str(r["seed"]) for r in rows),
        "f1_mean": f1_m,
        "f1_sd": f1_s,
        "b1_mean": b1_m,
        "b1_sd": b1_s,
        "c1_f1_mean": c1_m,
        "c2_f1_mean": c2_m,
        "c3_f1_mean": c3_m,
        "c4_f1_mean": c4_m,
        "m2_esc_pct_mean": esc_m,
        "m2_esc_pct_sd": esc_s,
        "avg_infer_tokens_mean": tok_m,
        "val_minus_test_gap_mean": vmt_m,
        "gain_gap_mean": gg_m,
        "rollback_pct_mean": rb_m,
        "meta_json_valid_pct_mean": jv_m,
        "n_distinct_admitted_mean": adm_m,
        "admitted_components_union": ",".join(
            sorted({c for r in rows for c in str(r.get("admitted_components", "")).split(",") if c})
        ),
        "evo_tokens_mean": evo_tok_m,
        "test_elapsed_s_mean": el_m,
        "all_pure_verified": all(bool(r.get("pure_verified", False)) for r in rows),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def refresh_summaries_and_manifest(
    *,
    out_root: Path,
    locomo_data: Path,
    longmemeval_data: Path | None,
    msc_data: Path | None,
    m0_counts_by_backbone: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Scan out_root and regenerate all 5 summary CSVs + predictions_manifest.json + global manifest.json."""
    h0_f1_by_bb: dict[str, float | None] = {}
    for bb in ("qwen25_7b", "llama31_8b"):
        p = out_root / bb / "H_0" / "seed_42" / "test" / "scores.json"
        h0_f1_by_bb[bb] = float(_read_json(p)["overall"]["f1"]) if p.exists() else None

    all_arms_order = (
        "H_0", "all_on", "limited", "full", "gepa_prompt_only",
        "random", "scheduled_no_hint", "scheduled_hint", "dynamic_no_hint", "dynamic_hint",
        "wo_mlookup", "wo_memory", "wo_prompt", "wo_retrieval",
    )

    per_run_records: dict[tuple[str, str], list[dict[str, Any]]] = {}
    predictions_manifest: list[dict[str, Any]] = []

    for bb in ("qwen25_7b", "llama31_8b"):
        for arm in all_arms_order:
            arm_seeds = (42,) if arm in ("H_0", "all_on") else SEEDS
            rows = []
            for s in arm_seeds:
                rec = _collect_run_metrics(out_root, bb, arm, s, h0_f1_by_bb[bb])
                if rec is not None:
                    rows.append(rec)
                    stage_tag = (
                        "stage1"
                        if arm in (*STAGE1_STATIC_ARMS, *STAGE1_EVO_ARMS)
                        else ("stage2a" if arm in STAGE2A_QWEN_ARMS else "stage2b")
                    )
                    predictions_manifest.append(
                        {
                            "stage": stage_tag,
                            "backbone": bb,
                            "arm": arm,
                            "seed": s,
                            "benchmark": "locomo_split118_test",
                            "n_qa": rec["n_test"],
                            "f1": rec["f1"],
                            "bleu1": rec["bleu1"],
                            "predictions_path": rec["predictions_path"],
                            "scores_path": rec["scores_path"],
                        }
                    )
            if rows:
                per_run_records[(bb, arm)] = rows

    # Table 1 / Main Table (Stage 1)
    t1_rows = []
    for bb in ("qwen25_7b", "llama31_8b"):
        for arm in ("H_0", "all_on", "limited", "full", "gepa_prompt_only", "dynamic_hint"):
            if (bb, arm) in per_run_records:
                t1_rows.append(_aggregate_arm_rows(per_run_records[(bb, arm)], bb, arm))
    _write_csv(out_root / "summary_main_table1.csv", t1_rows)

    # Table 3 / 2x2 Edit-Space Decoupling (Stage 2A)
    t3_rows = []
    for bb in ("qwen25_7b", "llama31_8b"):
        for arm in ("limited", "full", "random", "scheduled_no_hint", "scheduled_hint", "dynamic_no_hint", "dynamic_hint"):
            if (bb, arm) in per_run_records:
                t3_rows.append(_aggregate_arm_rows(per_run_records[(bb, arm)], bb, arm))
    _write_csv(out_root / "summary_editspace_table3.csv", t3_rows)

    # Table 4 / Component Ablation (Stage 2B)
    t4_rows = []
    dh_qwen_f1 = (
        _aggregate_arm_rows(per_run_records[("qwen25_7b", "dynamic_hint")], "qwen25_7b", "dynamic_hint")["f1_mean"]
        if ("qwen25_7b", "dynamic_hint") in per_run_records
        else None
    )
    for arm in ("dynamic_hint", "wo_mlookup", "wo_memory", "wo_prompt", "wo_retrieval", "H_0"):
        if ("qwen25_7b", arm) in per_run_records:
            agg = _aggregate_arm_rows(per_run_records[("qwen25_7b", arm)], "qwen25_7b", arm)
            agg["delta_vs_dynamic_hint_pp"] = (
                round(float(agg["f1_mean"]) - float(dh_qwen_f1), 2)
                if (agg["f1_mean"] is not None and dh_qwen_f1 is not None)
                else None
            )
            t4_rows.append(agg)
    _write_csv(out_root / "summary_components_table4.csv", t4_rows)

    # Cost-Pareto across all available LoCoMo runs
    pareto_rows = []
    for (bb, arm), rows in sorted(per_run_records.items()):
        pareto_rows.append(_aggregate_arm_rows(rows, bb, arm))
    _write_csv(out_root / "summary_cost_pareto.csv", pareto_rows)

    # Table 5 / Stage 3 Transfer (3A Cross-Backbone + 3B Cross-Benchmark)
    t5_rows: list[dict[str, Any]] = []
    for direction, target_bb in (("H_qwen_to_llama", "llama31_8b"), ("H_llama_to_qwen", "qwen25_7b")):
        seed_rows = []
        for s in SEEDS:
            rd = out_root / "transfer" / "cross_backbone" / direction / f"seed_{s}"
            sp = rd / "test" / "scores.json"
            tp = rd / "test" / "telemetry.json"
            if sp.exists() and tp.exists():
                sc = _read_json(sp)
                tel = _read_json(tp)
                seed_rows.append(
                    {
                        "seed": s,
                        "n_qa": int(sc.get("n_total", 0)),
                        "f1": float(sc["overall"]["f1"]),
                        "bleu1": float(sc["overall"]["bleu1"]),
                        "m2_esc_pct": round(float(tel.get("escalation_rate", 0.0)) * 100.0, 2),
                        "avg_infer_tokens": float(tel.get("avg_infer_tokens", 0.0)),
                    }
                )
                predictions_manifest.append(
                    {
                        "stage": "stage3a",
                        "backbone": target_bb,
                        "arm": direction,
                        "seed": s,
                        "benchmark": "locomo_split118_test",
                        "n_qa": int(sc.get("n_total", 0)),
                        "f1": float(sc["overall"]["f1"]),
                        "bleu1": float(sc["overall"]["bleu1"]),
                        "predictions_path": str(rd / "test" / "predictions.json"),
                        "scores_path": str(sp),
                    }
                )
        if seed_rows:
            f1_m, f1_s = _mean_sd([r["f1"] for r in seed_rows])
            b1_m, b1_s = _mean_sd([r["bleu1"] for r in seed_rows])
            esc_m, _ = _mean_sd([r["m2_esc_pct"] for r in seed_rows])
            tok_m, _ = _mean_sd([r["avg_infer_tokens"] for r in seed_rows])
            t5_rows.append(
                {
                    "transfer_type": "cross_backbone",
                    "benchmark": "locomo_split118_test",
                    "target_backbone": target_bb,
                    "config": direction,
                    "n_seeds": len(seed_rows),
                    "n_qa": seed_rows[0]["n_qa"],
                    "f1_mean": f1_m,
                    "f1_sd": f1_s,
                    "b1_mean": b1_m,
                    "b1_sd": b1_s,
                    "m2_esc_pct_mean": esc_m,
                    "avg_infer_tokens_mean": tok_m,
                    "status": "completed",
                }
            )

    for bb in ("qwen25_7b", "llama31_8b"):
        for cfg_name in ("H_0", "dynamic_hint_best"):
            rd = out_root / "transfer" / "cross_benchmark" / "longmemeval_oracle" / bb / cfg_name
            sp = rd / "test" / "scores.json"
            tp = rd / "test" / "telemetry.json"
            if sp.exists() and tp.exists():
                sc = _read_json(sp)
                tel = _read_json(tp)
                t5_rows.append(
                    {
                        "transfer_type": "cross_benchmark",
                        "benchmark": "longmemeval_oracle",
                        "target_backbone": bb,
                        "config": cfg_name,
                        "n_seeds": 1,
                        "n_qa": int(sc.get("n_total", 0)),
                        "f1_mean": float(sc["overall"]["f1"]),
                        "f1_sd": 0.0,
                        "b1_mean": float(sc["overall"]["bleu1"]),
                        "b1_sd": 0.0,
                        "m2_esc_pct_mean": round(float(tel.get("escalation_rate", 0.0)) * 100.0, 2),
                        "avg_infer_tokens_mean": float(tel.get("avg_infer_tokens", 0.0)),
                        "status": "completed",
                    }
                )
                predictions_manifest.append(
                    {
                        "stage": "stage3b",
                        "backbone": bb,
                        "arm": cfg_name,
                        "seed": 42,
                        "benchmark": "longmemeval_oracle",
                        "n_qa": int(sc.get("n_total", 0)),
                        "f1": float(sc["overall"]["f1"]),
                        "bleu1": float(sc["overall"]["bleu1"]),
                        "predictions_path": str(rd / "test" / "predictions.json"),
                        "scores_path": str(sp),
                    }
                )

    msc_exists = bool(msc_data and msc_data.exists())
    if not msc_exists:
        t5_rows.append(
            {
                "transfer_type": "cross_benchmark",
                "benchmark": "msc_memgpt",
                "target_backbone": "all",
                "config": "missing_dataset",
                "n_seeds": 0,
                "n_qa": 0,
                "f1_mean": None,
                "f1_sd": None,
                "b1_mean": None,
                "b1_sd": None,
                "m2_esc_pct_mean": None,
                "avg_infer_tokens_mean": None,
                "status": f"missing_on_disk (checked {msc_data})",
            }
        )
    _write_csv(out_root / "summary_transfer_table5.csv", t5_rows)
    _write_json(out_root / "predictions_manifest.json", predictions_manifest)

    # Preserve previously recorded m0 counts when refreshing
    manifest_path = out_root / "manifest.json"
    existing_manifest = _read_json(manifest_path) if manifest_path.exists() else {}
    merged_m0 = dict(existing_manifest.get("m0_memory_counts") or {})
    if m0_counts_by_backbone:
        for bb, cnts in m0_counts_by_backbone.items():
            prev_c = dict(merged_m0.get(bb) or {})
            prev_c.update(cnts)
            merged_m0[bb] = prev_c

    precheck_info = None
    pc_path = out_root / "llama31_8b" / "precheck.json"
    if pc_path.exists():
        precheck_info = _read_json(pc_path)

    global_manifest = {
        "updated_at": _utc_now(),
        "git_sha": _git_sha(),
        "evospace_v2_fingerprint": _evospace_v2_fingerprint(),
        "extraction_version": EXTRACTION_PROMPT_VERSION,
        "locomo_data": str(locomo_data),
        "judge_mode": "deferred_to_gemini_3_8_flash_batch",
        "llama_precheck": precheck_info,
        "m0_memory_counts": merged_m0,
        "cross_benchmarks": {
            "longmemeval_oracle": {
                "path": str(longmemeval_data) if longmemeval_data else None,
                "available": bool(longmemeval_data and longmemeval_data.exists()),
            },
            "msc_memgpt": {
                "path": str(msc_data) if msc_data else None,
                "available": msc_exists,
            },
        },
        "completed_prediction_files_count": len(predictions_manifest),
        "predictions_manifest": str(out_root / "predictions_manifest.json"),
        "summary_csvs": {
            "main_table1": str(out_root / "summary_main_table1.csv"),
            "editspace_table3": str(out_root / "summary_editspace_table3.csv"),
            "components_table4": str(out_root / "summary_components_table4.csv"),
            "cost_pareto": str(out_root / "summary_cost_pareto.csv"),
            "transfer_table5": str(out_root / "summary_transfer_table5.csv"),
        },
    }
    _write_json(manifest_path, global_manifest)
    return global_manifest


def main() -> None:
    p = argparse.ArgumentParser(description="EvoSpace v2 (ACL 2027) Resumable Stage 1-3 Orchestrator")
    p.add_argument("--stage", choices=["1", "2", "3", "all", "summary"], required=True)
    p.add_argument("--backbone", choices=["qwen25_7b", "llama31_8b", "all"], default="qwen25_7b")
    p.add_argument("--backbone-url", default="", help="Comma-separated vLLM OpenAI base URL(s) for active backbone")
    p.add_argument("--locomo-data", required=True)
    p.add_argument("--test-json", required=True)
    p.add_argument("--longmemeval-data", default="data/longmemeval/longmemeval_oracle.json")
    p.add_argument("--msc-data", default="data/msc/msc_memgpt.json")
    p.add_argument("--embed-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--embed-device", default="cpu")
    p.add_argument("--qwen-cache-dir", default="cache/evospace_v2")
    p.add_argument("--llama-cache-dir", default="cache/evospace_v2/llama31_8b")
    p.add_argument("--output-dir", default="outputs/acl2027_evospace")
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--max-edits", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--llama-full-2a", action="store_true", help="Also run scheduled/random on Llama in Stage 2A")
    args = p.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    lme_path = Path(args.longmemeval_data) if args.longmemeval_data else None
    msc_path = Path(args.msc_data) if args.msc_data else None

    if args.stage == "summary":
        m = refresh_summaries_and_manifest(
            out_root=out_root,
            locomo_data=Path(args.locomo_data),
            longmemeval_data=lme_path,
            msc_data=msc_path,
        )
        print(json.dumps(m, ensure_ascii=False, indent=2))
        return

    if args.backbone == "all":
        raise ValueError("Pass a single --backbone (qwen25_7b or llama31_8b) matching the active vLLM server.")
    if not args.backbone_url:
        raise ValueError("--backbone-url is required for execution stages.")

    bb_key = args.backbone
    bb_model = BACKBONE_CONFIGS[bb_key]["model_name"]
    cache_dir = Path(args.qwen_cache_dir if bb_key == "qwen25_7b" else args.llama_cache_dir)

    train_b, val_b, test_b = load_locomo_split118(args.locomo_data, test_json_path=args.test_json)
    assert len(train_b.qas) == 152, f"Train QA mismatch: {len(train_b.qas)}"
    assert len(val_b.qas) == 81, f"Val QA mismatch: {len(val_b.qas)}"
    assert len(test_b.qas) == 1307, f"Test QA mismatch: {len(test_b.qas)}"
    for b in (train_b, val_b, test_b):
        assert all(q.category != 5 for q in b.qas), f"Cat 5 leaked in {b.name}"
    logger.info(
        "Verified split118: Train=%d (%s) Val=%d (%s) Test=%d (%s) Cat5=0",
        len(train_b.qas), train_b.conv_ids, len(val_b.qas), val_b.conv_ids, len(test_b.qas), test_b.conv_ids,
    )

    embedder = ThreadSafeEmbedder(args.embed_model, device=args.embed_device)
    assert embedder.dim == 768, f"Expected 768-dim BGE embedder, got {embedder.dim}"

    base_llm = LLMClient(base_url=args.backbone_url, model=bb_model, seed=42)
    store = ConversationMemoryStore(
        cache_dir=cache_dir,
        backbone_model=bb_model,
        embedder=embedder,
        llm=base_llm,
        concurrency=args.concurrency,
    )

    stages_to_run = ["1", "2", "3"] if args.stage == "all" else [args.stage]
    m0_counts: dict[str, dict[str, int]] = {}

    if "1" in stages_to_run:
        if bb_key == "llama31_8b":
            verdict = _run_llama_precheck(
                out_root=out_root,
                backbone_url=args.backbone_url,
                train_b=train_b,
                val_b=val_b,
                test_b=test_b,
                store=store,
                embed_model=args.embed_model,
                embed_dim=embedder.dim,
                concurrency=args.concurrency,
                rounds=args.rounds,
                max_edits=args.max_edits,
            )
            if not verdict["passed"]:
                refresh_summaries_and_manifest(
                    out_root=out_root,
                    locomo_data=Path(args.locomo_data),
                    longmemeval_data=lme_path,
                    msc_data=msc_path,
                )
                logger.error("Llama-3.1-8B precheck FAILED: %s", verdict)
                sys.exit(2)

        # Pre-extract M0 for ALL 10 split118 conversations once
        m0_counts[bb_key] = _preextract_m0(
            bundles=[train_b, val_b, test_b],
            store=store,
            backbone_url=args.backbone_url,
            backbone_model=bb_model,
        )

        # 1. Static H_0 (seed=42)
        _run_static_h0(
            run_dir=out_root / bb_key / "H_0" / "seed_42",
            backbone_key=bb_key,
            backbone_model=bb_model,
            backbone_url=args.backbone_url,
            train_b=train_b,
            val_b=val_b,
            test_b=test_b,
            store=store,
            embed_model=args.embed_model,
            embed_dim=embedder.dim,
            concurrency=args.concurrency,
            seed=42,
        )
        refresh_summaries_and_manifest(
            out_root=out_root, locomo_data=Path(args.locomo_data),
            longmemeval_data=lme_path, msc_data=msc_path, m0_counts_by_backbone=m0_counts,
        )

        # 2. Evolution arms (3 seeds each): dynamic_hint first, then limited, full, gepa_prompt_only
        for arm_id in STAGE1_EVO_ARMS:
            for s in SEEDS:
                _run_arm_seed(
                    run_dir=out_root / bb_key / arm_id / f"seed_{s}",
                    backbone_key=bb_key,
                    backbone_model=bb_model,
                    backbone_url=args.backbone_url,
                    arm_id=arm_id,
                    seed=s,
                    rounds=args.rounds,
                    max_edits=args.max_edits,
                    train_b=train_b,
                    val_b=val_b,
                    test_b=test_b,
                    store=store,
                    embed_model=args.embed_model,
                    embed_dim=embedder.dim,
                    concurrency=args.concurrency,
                )
                refresh_summaries_and_manifest(
                    out_root=out_root, locomo_data=Path(args.locomo_data),
                    longmemeval_data=lme_path, msc_data=msc_path, m0_counts_by_backbone=m0_counts,
                )

        # 3. Static all_on (seed=42)
        _run_arm_seed(
            run_dir=out_root / bb_key / "all_on" / "seed_42",
            backbone_key=bb_key,
            backbone_model=bb_model,
            backbone_url=args.backbone_url,
            arm_id="all_on",
            seed=42,
            rounds=0,
            max_edits=0,
            train_b=train_b,
            val_b=val_b,
            test_b=test_b,
            store=store,
            embed_model=args.embed_model,
            embed_dim=embedder.dim,
            concurrency=args.concurrency,
        )
        refresh_summaries_and_manifest(
            out_root=out_root, locomo_data=Path(args.locomo_data),
            longmemeval_data=lme_path, msc_data=msc_path, m0_counts_by_backbone=m0_counts,
        )

    if "2" in stages_to_run:
        if bb_key not in m0_counts:
            m0_counts[bb_key] = _preextract_m0(
                bundles=[train_b, val_b, test_b],
                store=store,
                backbone_url=args.backbone_url,
                backbone_model=bb_model,
            )
        if bb_key == "qwen25_7b":
            stage2_arms = list(STAGE2A_QWEN_ARMS) + list(STAGE2B_QWEN_ARMS)
        else:
            stage2_arms = list(STAGE2A_LLAMA_CORE_ARMS) + (
                list(STAGE2A_LLAMA_EXTRA_ARMS) if args.llama_full_2a else []
            )
        for arm_id in stage2_arms:
            for s in SEEDS:
                _run_arm_seed(
                    run_dir=out_root / bb_key / arm_id / f"seed_{s}",
                    backbone_key=bb_key,
                    backbone_model=bb_model,
                    backbone_url=args.backbone_url,
                    arm_id=arm_id,
                    seed=s,
                    rounds=args.rounds,
                    max_edits=args.max_edits,
                    train_b=train_b,
                    val_b=val_b,
                    test_b=test_b,
                    store=store,
                    embed_model=args.embed_model,
                    embed_dim=embedder.dim,
                    concurrency=args.concurrency,
                )
                refresh_summaries_and_manifest(
                    out_root=out_root, locomo_data=Path(args.locomo_data),
                    longmemeval_data=lme_path, msc_data=msc_path, m0_counts_by_backbone=m0_counts,
                )

    if "3" in stages_to_run:
        if bb_key not in m0_counts:
            m0_counts[bb_key] = _preextract_m0(
                bundles=[train_b, val_b, test_b],
                store=store,
                backbone_url=args.backbone_url,
                backbone_model=bb_model,
            )

        # Stage 3A: Cross-backbone zero-shot transfer onto active backbone
        src_bb = "llama31_8b" if bb_key == "qwen25_7b" else "qwen25_7b"
        direction = "H_llama_to_qwen" if bb_key == "qwen25_7b" else "H_qwen_to_llama"
        for s in SEEDS:
            src_dir = out_root / src_bb / "dynamic_hint" / f"seed_{s}"
            if not (src_dir / "best_harness.json").exists():
                logger.warning("[SKIP 3A] Missing source harness %s", src_dir / "best_harness.json")
                continue
            h_src = _load_harness(src_dir)
            _run_frozen_eval_job(
                run_dir=out_root / "transfer" / "cross_backbone" / direction / f"seed_{s}",
                harness=h_src,
                harness_source=str(src_dir / "best_harness.json"),
                backbone_key=bb_key,
                backbone_model=bb_model,
                backbone_url=args.backbone_url,
                arm_label=direction,
                seed=s,
                test_b=test_b,
                store=store,
                embed_model=args.embed_model,
                embed_dim=embedder.dim,
                concurrency=args.concurrency,
            )
            refresh_summaries_and_manifest(
                out_root=out_root, locomo_data=Path(args.locomo_data),
                longmemeval_data=lme_path, msc_data=msc_path, m0_counts_by_backbone=m0_counts,
            )

        # Stage 3B: Cross-benchmark zero-shot transfer on LongMemEval-Oracle (500 QA)
        if lme_path and lme_path.exists():
            lme_b = load_longmemeval_oracle(lme_path)
            lme_store = ConversationMemoryStore(
                cache_dir=cache_dir / "longmemeval_oracle",
                backbone_model=bb_model,
                embedder=embedder,
                llm=base_llm,
                concurrency=1,
            )
            _preextract_m0(
                bundles=[lme_b],
                store=lme_store,
                backbone_url=args.backbone_url,
                backbone_model=bb_model,
                seed=42,
                concurrency=min(args.concurrency, 24),
            )
            # Evaluate H_0 on LongMemEval-Oracle
            _run_frozen_eval_job(
                run_dir=out_root / "transfer" / "cross_benchmark" / "longmemeval_oracle" / bb_key / "H_0",
                harness=default_h0(),
                harness_source="default_h0",
                backbone_key=bb_key,
                backbone_model=bb_model,
                backbone_url=args.backbone_url,
                arm_label="lme_H_0",
                seed=42,
                test_b=lme_b,
                store=lme_store,
                embed_model=args.embed_model,
                embed_dim=embedder.dim,
                concurrency=args.concurrency,
            )
            # Evaluate LoCoMo Val-best frozen dynamic_hint on LongMemEval-Oracle
            best_sel = _select_best_val_seed(out_root, bb_key)
            if best_sel is not None:
                best_seed, best_dir, best_val = best_sel
                logger.info("[3B LME] Selected %s dynamic_hint seed=%d (best_val_f1=%.2f)", bb_key, best_seed, best_val)
                _run_frozen_eval_job(
                    run_dir=out_root / "transfer" / "cross_benchmark" / "longmemeval_oracle" / bb_key / "dynamic_hint_best",
                    harness=_load_harness(best_dir),
                    harness_source=f"{best_dir / 'best_harness.json'} (seed={best_seed}, best_val={best_val})",
                    backbone_key=bb_key,
                    backbone_model=bb_model,
                    backbone_url=args.backbone_url,
                    arm_label=f"lme_dynamic_hint_seed{best_seed}",
                    seed=best_seed,
                    test_b=lme_b,
                    store=lme_store,
                    embed_model=args.embed_model,
                    embed_dim=embedder.dim,
                    concurrency=args.concurrency,
                )
            else:
                logger.warning("[SKIP 3B LME] No dynamic_hint best_harness found for %s", bb_key)
            refresh_summaries_and_manifest(
                out_root=out_root, locomo_data=Path(args.locomo_data),
                longmemeval_data=lme_path, msc_data=msc_path, m0_counts_by_backbone=m0_counts,
            )
        else:
            logger.warning("[SKIP 3B] LongMemEval-Oracle not found at %s", lme_path)

        if not (msc_path and msc_path.exists()):
            logger.info("[SKIP 3B MSC] MSC dataset not found at %s; recorded cleanly in manifest.json.", msc_path)

    final_manifest = refresh_summaries_and_manifest(
        out_root=out_root,
        locomo_data=Path(args.locomo_data),
        longmemeval_data=lme_path,
        msc_data=msc_path,
        m0_counts_by_backbone=m0_counts,
    )
    logger.info(
        "Stage=%s Backbone=%s COMPLETE | predictions_count=%d | manifest=%s",
        args.stage,
        bb_key,
        final_manifest["completed_prediction_files_count"],
        out_root / "manifest.json",
    )


if __name__ == "__main__":
    main()
