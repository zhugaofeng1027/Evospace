#!/usr/bin/env python3
"""Retire stale same-qid scoped rows and materialize caption evidence."""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import io
import json
import os
import re
import statistics
import sys
import tarfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/coevo_qa300")]
import run_quick_a1_a3 as quick
import run_staged_a1r2_m as staged

OUT = ROOT / "experiments/coevo_qa300/scoped_memory_replacement_20260914"
E3B = ROOT / "experiments/coevo_qa300/e3b_answer_evaluated_20260912/rounds/r0"
DETAIL = ROOT / "experiments/coevo_qa300/detail_preserving_extraction_20260914"
THETA = ROOT / "experiments/coevo_qa300/quick_a1_a3_3round_20260912/A1/rounds/r2/theta.json"
SUBSET = ROOT / "refine-logs/subset_ablation_20260910_v3"
PREREG = ROOT / "experiments/coevo_qa300/SCOPED_MEMORY_REPLACEMENT_PREREGISTRATION.md"
MAIN_KEY = ROOT / "openai_key.yaml"
JUDGE_KEY = ROOT / "gpt_key.yaml"
MAIN_MODEL = "qwen3.6-flash"
JUDGE_MODEL = "gpt-5.6-luna"
SEED = 20260910
N = 300
TARGETS = ["conv-41-42", "conv-41-62", "conv-42-119", "conv-42-89",
           "conv-43-21", "conv-48-25", "conv-49-106"]
CONFLICT = {"conv-41-42", "conv-41-62", "conv-42-119", "conv-43-21"}
PRESERVE = {"conv-42-89", "conv-48-25"}
CAPTIONS = {"conv-42-89": ("conv-42::session_7", "D7:3"),
            "conv-49-106": ("conv-49::session_8", "D8:14")}
NEGATIVE_PATTERN = re.compile(
    r"\b(?:does not|do not|did not|has not|have not|had not|not mention|no evidence|no mention|not adopted|not a)\b",
    re.I,
)


def predict_gain(state: dict) -> float:
    return state["conflict_count"] * .75 * 1.0 / state["N"] * 100


def apply(state: dict, targets: list[str]) -> dict:
    return {**state, "targets": targets,
            "operator": "retire same-qid scoped rows -> filter negative replacements -> deterministic caption rows -> supersedes -> inherited eval"}


def stop(history: list[dict]) -> bool:
    return bool(history) and int(history[-1].get("new_judge_correct", 0)) < 2


def accept(before: dict, after: dict) -> bool:
    return (after["judge_correct"] >= 5 and after["conflict_judge_correct"] >= 3
            and after["caption_judge_correct"] == 2 and after["preservation_judge_correct"] == 2
            and after["delivery_100pct"] and after["target_regressions"] == 0
            and after["non_target_changes"] == 0)


def usage_stats(root: Path) -> dict:
    ans = {"attempts": 0, "successful_attempts": 0, "failed_attempts": 0,
           "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cached_tokens": 0}
    for p in root.rglob("provider_attempts.jsonl"):
        for e in quick.rows(p):
            if e.get("event") == "start":
                ans["attempts"] += 1
            elif e.get("event") == "finish":
                ans["successful_attempts" if e.get("success") else "failed_attempts"] += 1
                u = (e.get("response") or {}).get("usage") or {}
                ans["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
                ans["completion_tokens"] += int(u.get("completion_tokens") or 0)
                ans["total_tokens"] += int(u.get("total_tokens") or 0)
                ans["cached_tokens"] += int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return ans


def prepare() -> None:
    required = [PREREG, Path(__file__).resolve(), E3B / "eval_after_M.jsonl",
                E3B / "memory_snapshot.json", E3B / "residual_target_failures.jsonl", THETA,
                DETAIL / "extraction/completed.json", DETAIL / "extraction_records.jsonl",
                DETAIL / "judge_results.json", DETAIL / "REPORT.json",
                SUBSET / "locomo_qa.json", SUBSET / "locomo_sessions.json",
                ROOT / "scripts/coevo_qa300/run_staged_a1r2_m.py",
                ROOT / "scripts/coevo_qa300/run_quick_a1_a3.py",
                ROOT / "scripts/table4_qa300/evaluate.py", ROOT / "evolvemem/evolution.py",
                ROOT / "scripts/repair_scheduler_live_api.py"]
    if any(not p.exists() for p in required):
        raise RuntimeError("missing frozen prerequisite")
    before = quick.rows(E3B / "eval_after_M.jsonl")
    memories = quick.load(E3B / "memory_snapshot.json")
    extracted = quick.load(DETAIL / "extraction/completed.json")
    if len(before) != N or len(memories) != 5699 or len(extracted["new"]) != 11:
        raise RuntimeError("frozen population mismatch")
    if sorted(TARGETS) != sorted({m["target_qids"][0] for m in extracted["new"]}):
        raise RuntimeError("replacement target mismatch")
    import yaml
    if yaml.safe_load(MAIN_KEY.read_text()).get("model") != MAIN_MODEL:
        raise RuntimeError("main model mapping mismatch")
    if yaml.safe_load(JUDGE_KEY.read_text()).get("model") != JUDGE_MODEL:
        raise RuntimeError("judge model mapping mismatch")
    state = {"conflict_count": len(CONFLICT), "N": N}
    manifest = {"version": "scoped_memory_replacement_v1", "created_before_provider_calls": True,
                "seed": SEED, "main_model": MAIN_MODEL, "judge_model": JUDGE_MODEL,
                "temperature": 0.0, "target_qids": TARGETS, "conflict_qids": sorted(CONFLICT),
                "preservation_qids": sorted(PRESERVE), "caption_sources": CAPTIONS,
                "negative_pattern": NEGATIVE_PATTERN.pattern, "source_memory_count": len(memories),
                "replacement_memory_count": len(extracted["new"]), "locator_calls": 0,
                "extractor_calls": 0, "reuse_before_judgments": True,
                "predict_gain_pre_run_pp": predict_gain(state), "predict_gain_state": state,
                "files": {str(p.relative_to(ROOT)): quick.sha256(p) for p in required}}
    quick.save(OUT / "freeze_manifest.json", manifest)
    quick.save(OUT / "preregistered_interface_values.json", {
        "predict_gain_pp": manifest["predict_gain_pre_run_pp"], "judge_correct_min": 5,
        "conflict_judge_correct_min": 3, "caption_judge_correct_required": 2,
        "preservation_judge_correct_required": 2, "delivery_required": 1.0,
        "target_regressions_required": 0, "non_target_changes_required": 0,
        "stop_new_judge_correct_lt": 2})


def verify_freeze() -> dict:
    manifest = quick.load(OUT / "freeze_manifest.json")
    for rel, expected in manifest["files"].items():
        if quick.sha256(ROOT / rel) != expected:
            raise RuntimeError("freeze mismatch: " + rel)
    return manifest


def build_active_memory(memories: list[dict], sessions: list) -> tuple[list[dict], dict]:
    target_set = set(TARGETS)
    active, retired = [], []
    retired_by_qid = collections.defaultdict(list)
    for ordinal, memory in enumerate(memories):
        item = copy.deepcopy(memory)
        old_targets = [str(x) for x in item.get("target_qids") or []]
        hit = sorted(target_set & set(old_targets))
        if hit:
            handle = str(item.get("memory_id") or f"snapshot-row-{ordinal:06d}")
            for qid in hit:
                retired_by_qid[qid].append(handle)
                retired.append({"qid": qid, "memory_id": handle, "content": item.get("content", ""),
                                "negative": bool(NEGATIVE_PATTERN.search(str(item.get("content") or "")))})
            remaining = [qid for qid in old_targets if qid not in target_set]
            if not remaining:
                continue
            item["target_qids"] = remaining
        active.append(item)
    extracted = quick.load(DETAIL / "extraction/completed.json")["new"]
    replacements, filtered = [], []
    for memory in extracted:
        item = copy.deepcopy(memory)
        qid = str(item["target_qids"][0])
        if NEGATIVE_PATTERN.search(str(item.get("content") or "")):
            filtered.append({"qid": qid, "memory_id": item.get("memory_id"), "content": item.get("content")})
            continue
        item["supersedes"] = retired_by_qid[qid]
        item["memory_lifecycle"] = "replacement"
        replacements.append(item)
    session_map = {s[0]: s for s in sessions}
    caption_rows = []
    for qid, (sid, did) in CAPTIONS.items():
        _sid, _date, turns = session_map[sid]
        turn = next(t for t in turns if str(t.get("dia_id")) == did)
        caption = str(turn.get("blip_caption") or "").strip()
        if not caption:
            raise RuntimeError("missing frozen caption")
        row = {"content": f"{turn.get('speaker', 'Speaker')} shared an image described as: {caption}.",
               "keywords": caption.split(), "timestamp": None, "location": None,
               "persons": [str(turn.get("speaker") or "")], "entities": [],
               "topic": "deterministic image caption evidence", "session_id": sid,
               "verbatim_spans": [caption], "dia_ids": [did], "target_qids": [qid],
               "repair_origin_target_qids": [qid], "coevo_scope": "per_question",
               "extraction_mode": "deterministic_caption", "supersedes": retired_by_qid[qid],
               "memory_lifecycle": "replacement"}
        row["memory_id"] = "caption-" + hashlib.sha256(f"{qid}|{sid}|{did}|{caption}".encode()).hexdigest()[:24]
        caption_rows.append(row)
    active += replacements + caption_rows
    audit = {"retired": retired, "retired_count": len(retired),
             "retired_negative_count": sum(r["negative"] for r in retired),
             "filtered_new": filtered, "filtered_new_count": len(filtered),
             "replacement_count": len(replacements), "caption_count": len(caption_rows),
             "active_memory_count": len(active), "retired_by_qid": dict(retired_by_qid)}
    quick.save(OUT / "memory_lifecycle_audit.json", audit)
    quick.save(OUT / "active_memory_snapshot.json", active)
    return active, audit


def parse_judge(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("judge returned no JSON")
    x = json.loads(m.group(0))
    return {"correct": bool(x["correct"]), "score": float(x["score"]),
            "rationale": str(x.get("rationale") or "")}


def judge_after(rows: list[dict]) -> dict:
    from repair_scheduler_live_api import DurableAPI
    from run_benchmark import _load_key_config
    cfg = dict(_load_key_config(str(JUDGE_KEY)))
    cfg.update({"model": JUDGE_MODEL, "temperature": 0.0, "seed": SEED})
    prior = quick.load(DETAIL / "judge_results.json")
    result = {}
    for i, row in enumerate(rows, 1):
        judgments = []
        for order in ("reference_first", "candidate_first"):
            fields = (f"REFERENCE: {row['reference_answer']}\nCANDIDATE: {row['prediction_after']}" if order == "reference_first"
                      else f"CANDIDATE: {row['prediction_after']}\nREFERENCE: {row['reference_answer']}")
            messages = [{"role": "system", "content": "You are a strict QA answer judge. Return JSON only."},
                        {"role": "user", "content":
                         "Judge whether CANDIDATE correctly answers QUESTION given REFERENCE. "
                         "Allow concise paraphrases; reject contradictions or missing required facts. "
                         "Return {\"correct\":boolean,\"score\":number from 0 to 1,\"rationale\":short string}.\n"
                         f"QUESTION: {row['question']}\n{fields}"}]
            log = OUT / "judge" / row["qid"] / "after" / order / "provider_attempts.jsonl"
            raw = DurableAPI(cfg, log, 3)(messages, max_tokens=256, temperature=0.0)
            judgments.append({"order": order, "raw": raw, **parse_judge(raw)})
        before = prior[row["qid"]]["before"]
        result[row["qid"]] = {"before_reused": before,
                              "after": {"judgments": judgments,
                                        "mean_correct": statistics.fmean(float(x["correct"]) for x in judgments),
                                        "mean_score": statistics.fmean(x["score"] for x in judgments)}}
        print(f"replacement judge {i}/{len(rows)}", flush=True)
    quick.save(OUT / "judge_results.json", result)
    return result


def run() -> None:
    import fcntl
    from sentence_transformers import SentenceTransformer
    import run_frozen_memory_mechanism_ablation as m
    manifest = verify_freeze()
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        qa = quick.load(SUBSET / "locomo_qa.json")
        sessions = quick.load(SUBSET / "locomo_sessions.json")
        memories = quick.load(E3B / "memory_snapshot.json")
        before = quick.rows(E3B / "eval_after_M.jsonl")
        theta = quick.load(THETA)
        active, lifecycle = build_active_memory(memories, sessions)
        embed = SentenceTransformer(str(m.EMBED), device="cpu")
        ctx = staged.context(OUT, embed, qa, sessions, memories)
        ctx.m.KEY_FILE = MAIN_KEY
        ctx.m.MODEL = MAIN_MODEL
        after = quick.eval_phase(ctx, "eval_after_replacement", active, qa, theta, before)
        quick.write_rows(OUT / "eval_after_replacement.jsonl", after)
        before_by = {r["qid"]: r for r in before}
        after_by = {r["qid"]: r for r in after}
        active_by_qid = collections.defaultdict(list)
        for mem in active:
            for qid in mem.get("target_qids") or []:
                if qid in TARGETS:
                    active_by_qid[qid].append(mem)
        rows, delivery, non_target_changes, target_regressions = [], [], [], []
        for old in before:
            cur = after_by[old["qid"]]
            lineage = (cur.get("table4_lineage") or {}).get("type")
            if old["qid"] not in TARGETS:
                if cur["prediction"] != old["prediction"] or float(cur["f1"]) != float(old["f1"]) or lineage != "inherited":
                    non_target_changes.append(old["qid"])
                rows.append({"qid": old["qid"], "category": int(old["category"]),
                             "reference_answer": old["reference"], "prediction_before": old["prediction"],
                             "prediction_after": old["prediction"], "f1_before": float(old["f1"]),
                             "f1_after": float(old["f1"]), "fresh_or_inherited": "inherited"})
                continue
            expected = [str(m.get("memory_id")) for m in active_by_qid[old["qid"]]]
            final = [str(x.get("memory_id")) for x in cur["trajectory"]["retrieval"]["final_retrieved"]]
            intersection = sorted(set(expected) & set(final))
            ok = set(expected) <= set(final)
            delivery.append({"qid": old["qid"], "injected_ids": expected,
                             "final_context_memory_ids": final, "final_context_intersection": intersection,
                             "in_final_context": ok, "delivery_ok": ok, "fresh_or_inherited": lineage})
            if float(cur["f1"]) < float(old["f1"]):
                target_regressions.append(old["qid"])
            rows.append({"qid": old["qid"], "category": int(old["category"]),
                         "question": old["question"], "reference_answer": old["reference"],
                         "prediction_before": old["prediction"], "prediction_after": cur["prediction"],
                         "f1_before": float(old["f1"]), "f1_after": float(cur["f1"]),
                         "delta_f1": float(cur["f1"])-float(old["f1"]),
                         "active_scoped_memories": active_by_qid[old["qid"]],
                         "retired_memory_ids": lifecycle["retired_by_qid"].get(old["qid"], []),
                         "in_final_context": ok, "fresh_or_inherited": lineage})
        quick.write_rows(OUT / "injection_context_audit.jsonl", delivery)
        target_rows = [r for r in rows if r["qid"] in TARGETS]
        judges = judge_after(target_rows)
        for r in target_rows:
            r["judge_before"] = judges[r["qid"]]["before_reused"]
            r["judge_after"] = judges[r["qid"]]["after"]
        quick.write_rows(OUT / "results.jsonl", rows)
        is_correct = lambda qid: judges[qid]["after"]["mean_correct"] == 1.0
        judge_correct = sum(is_correct(qid) for qid in TARGETS)
        conflict_correct = sum(is_correct(qid) for qid in CONFLICT)
        caption_correct = sum(is_correct(qid) for qid in CAPTIONS)
        preserve_correct = sum(is_correct(qid) for qid in PRESERVE)
        newly_correct = sum(is_correct(qid) and judges[qid]["before_reused"]["mean_correct"] < 1 for qid in TARGETS)
        state = {"judge_correct": judge_correct, "conflict_judge_correct": conflict_correct,
                 "caption_judge_correct": caption_correct, "preservation_judge_correct": preserve_correct,
                 "delivery_100pct": all(x["delivery_ok"] for x in delivery),
                 "target_regressions": len(target_regressions), "non_target_changes": len(non_target_changes)}
        passed = accept({}, state)
        usage = {"answer": usage_stats(OUT / "eval_after_replacement"),
                 "judge": usage_stats(OUT / "judge"),
                 "locator": usage_stats(OUT / "locator"), "extractor": usage_stats(OUT / "extraction")}
        report = {"status": "completed", "decision": "PASS" if passed else "FAIL",
                  "role": "QA300 mechanism/process acceptance; not effect-size validation",
                  "main_model": MAIN_MODEL, "judge_model": JUDGE_MODEL, "temperature": 0.0,
                  "targets": 7, "judge_correct": judge_correct, "newly_judge_correct": newly_correct,
                  "strict_f1_hits": sum(r["f1_after"] >= .5 for r in target_rows),
                  "conflict_judge_correct": conflict_correct, "caption_judge_correct": caption_correct,
                  "preservation_judge_correct": preserve_correct,
                  "judge_mean_score_before": statistics.fmean(r["judge_before"]["mean_score"] for r in target_rows),
                  "judge_mean_score_after": statistics.fmean(r["judge_after"]["mean_score"] for r in target_rows),
                  "memory_lifecycle": {k: v for k, v in lifecycle.items() if k not in {"retired", "retired_by_qid"}},
                  "delivery_rate": sum(r["delivery_ok"] for r in delivery)/len(delivery),
                  "non_target_count": 293, "non_target_changes": non_target_changes,
                  "target_regressions": target_regressions, "usage": usage,
                  "criteria": {"judge_correct_at_least_5_of_7": judge_correct >= 5,
                               "conflict_judge_correct_at_least_3_of_4": conflict_correct >= 3,
                               "caption_judge_correct_2_of_2": caption_correct == 2,
                               "preservation_judge_correct_2_of_2": preserve_correct == 2,
                               "delivery_100pct": state["delivery_100pct"],
                               "non_target_zero_change_and_inherited": not non_target_changes,
                               "target_regressions_zero": not target_regressions},
                  "interface": {"predict_gain": {"definition": "conflict_count * .75 * 1.0 / N * 100",
                                                   "state": manifest["predict_gain_state"],
                                                   "value_pp": manifest["predict_gain_pre_run_pp"]},
                                "apply": {"definition": apply({}, TARGETS)["operator"], "targets": TARGETS},
                                "accept": {"definition": "frozen PASS conjunction", "value": passed},
                                "stop": {"definition": "latest pass newly judge-correct < 2",
                                         "history": [{"new_judge_correct": newly_correct}],
                                         "value": stop([{"new_judge_correct": newly_correct}])}}}
        quick.save(OUT / "REPORT.json", report)
        lines = ["# Scoped-memory replacement pilot", "",
                 f"Decision: **{report['decision']}**. Judge-correct {judge_correct}/7; newly correct {newly_correct}; "
                 f"conflict subgroup {conflict_correct}/4; captions {caption_correct}/2.", "",
                 "This is a QA300 mechanism/process acceptance test using frozen prior extraction outputs, not an effect-size result.", "",
                 "## Preregistered criteria", ""]
        lines += [f"- {k}: **{'PASS' if v else 'FAIL'}**" for k, v in report["criteria"].items()]
        lines += ["", "## Lifecycle and cost", "",
                  f"- Retired old scoped rows: {lifecycle['retired_count']} (negative rows: {lifecycle['retired_negative_count']}).",
                  f"- Replacement rows: {lifecycle['replacement_count']}; deterministic captions: {lifecycle['caption_count']}; filtered new negative rows: {lifecycle['filtered_new_count']}.",
                  f"- Provider attempts: answer {usage['answer']['attempts']}, judge {usage['judge']['attempts']}, locator 0, extractor 0.",
                  f"- Delivery: {sum(r['delivery_ok'] for r in delivery)}/{len(delivery)}; non-target changes: {len(non_target_changes)}.",
                  "", "## Per target", "",
                  "| qid | before | after | F1 | judge before | judge after | retired | delivered |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        for r in target_rows:
            lines.append(f"| {r['qid']} | {r['prediction_before']} | {r['prediction_after']} | {r['f1_after']:.3f} | "
                         f"{r['judge_before']['mean_correct']:.1f} | {r['judge_after']['mean_correct']:.1f} | "
                         f"{len(r['retired_memory_ids'])} | {'yes' if r['in_final_context'] else 'no'} |")
        (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
        quick.save(OUT / "completed.json", {"status": "completed", "time": time.time(), "decision": report["decision"]})


def package() -> dict:
    if not (OUT / "completed.json").exists():
        raise RuntimeError("experiment incomplete")
    files = [p for p in OUT.rglob("*") if p.is_file() and p.name != "bundle_verification.json"]
    files += [PREREG, Path(__file__).resolve(), E3B / "eval_after_M.jsonl", E3B / "memory_snapshot.json",
              E3B / "residual_target_failures.jsonl", THETA, DETAIL / "extraction/completed.json",
              DETAIL / "extraction_records.jsonl", DETAIL / "judge_results.json", DETAIL / "REPORT.json",
              SUBSET / "locomo_qa.json", SUBSET / "locomo_sessions.json",
              ROOT / "scripts/coevo_qa300/run_staged_a1r2_m.py",
              ROOT / "scripts/coevo_qa300/run_quick_a1_a3.py", ROOT / "scripts/table4_qa300/evaluate.py",
              ROOT / "evolvemem/evolution.py", ROOT / "scripts/repair_scheduler_live_api.py"]
    files += list((DETAIL / "extraction").rglob("provider_attempts.jsonl"))
    files = sorted(set(files))
    records = {str(p.relative_to(ROOT)): quick.sha256(p) for p in files}
    dst = ROOT / "artifacts/experiment_bundles/coevo_qa300_scoped_memory_replacement_20260914_ALL_DATA.tar.xz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst, "w:xz", preset=6) as archive:
        for p in files:
            archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        payload = json.dumps(records, sort_keys=True, indent=2).encode()
        info = tarfile.TarInfo("FILE_MANIFEST.json"); info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    with tarfile.open(dst, "r:xz") as archive:
        for rel, expected in records.items():
            stream = archive.extractfile(rel)
            if stream is None or hashlib.sha256(stream.read()).hexdigest() != expected:
                raise RuntimeError("bundle verification failed: " + rel)
    result = {"archive": str(dst), "bytes": dst.stat().st_size, "sha256": quick.sha256(dst),
              "verified_files": len(records), "lossless": True, "credentials_included": False,
              "within_100MB": dst.stat().st_size <= 100_000_000}
    quick.save(OUT / "bundle_verification.json", result)
    if not result["within_100MB"]:
        raise RuntimeError("bundle exceeds 100 MB")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "run", "package", "all"])
    args = parser.parse_args()
    if args.command in {"prepare", "all"}: prepare()
    if args.command in {"run", "all"}: run()
    if args.command in {"package", "all"}: print(json.dumps(package(), indent=2))


if __name__ == "__main__":
    main()
