#!/usr/bin/env python3
"""Oracle-localized detail-preserving/caption-aware extraction pilot."""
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

OUT = ROOT / "experiments/coevo_qa300/detail_preserving_extraction_20260914"
SOURCE = ROOT / "experiments/coevo_qa300/e3b_answer_evaluated_20260912/rounds/r0"
THETA = ROOT / "experiments/coevo_qa300/quick_a1_a3_3round_20260912/A1/rounds/r2/theta.json"
SUBSET = ROOT / "refine-logs/subset_ablation_20260910_v3"
PREREG = ROOT / "experiments/coevo_qa300/DETAIL_PRESERVING_EXTRACTION_PREREGISTRATION.md"
MAIN_KEY = ROOT / "openai_key.yaml"
JUDGE_KEY = ROOT / "gpt_key.yaml"
MAIN_MODEL = "qwen3.6-flash"
JUDGE_MODEL = "gpt-5.6-luna"
SEED = 20260910
N = 300

TARGETS = {
    "conv-41-42": {"group": "text_detail", "sessions": ["conv-41::session_14", "conv-41::session_23"]},
    "conv-41-62": {"group": "text_detail", "sessions": ["conv-41::session_30", "conv-41::session_31"]},
    "conv-42-119": {"group": "text_detail", "sessions": ["conv-42::session_11"]},
    "conv-43-21": {"group": "text_detail", "sessions": ["conv-43::session_3", "conv-43::session_6", "conv-43::session_9"]},
    "conv-48-25": {"group": "text_detail", "sessions": ["conv-48::session_4"]},
    "conv-42-89": {"group": "caption", "sessions": ["conv-42::session_7"]},
    "conv-49-106": {"group": "caption", "sessions": ["conv-49::session_8"]},
}

PROMPT = """You are repairing a memory store for one failed question.
Read only the supplied evidence dialogue and create the smallest complete memory entries needed to answer the target question.

[Session {session_id} from {date}]
{dialogue_text}

[Target]
{targets_json}

[Requirements]
1. Use only the evidence dialogue, including explicit `[Image caption: ...]` text. Never use or guess a reference answer.
2. Preserve answer-bearing surface forms exactly. Copy every relevant quantity, count, place, proper name, quoted title, author, color, and list item verbatim. Never replace a specific item with a generic description.
3. For list questions, combine all relevant items in the session into one complete entry; do not drop an item.
4. `verbatim_spans` must be exact contiguous spans from the serialized dialogue, and `source_dia_ids` must cite their dialogue ids.
5. `target_qids` must contain only the supplied qid. Keep the restatement concise and question-conditioned.

Return only a JSON array with this schema:
[
  {{
    "lossless_restatement": "minimal self-contained answer-bearing fact",
    "verbatim_spans": ["exact span"],
    "source_dia_ids": ["D1:3"],
    "target_qids": ["qid"],
    "keywords": ["exact keyword"],
    "timestamp": "YYYY-MM-DD or null",
    "location": "location or null",
    "persons": ["name"],
    "entities": ["entity"],
    "topic": "topic phrase"
  }}
]"""


def predict_gain(state: dict) -> float:
    return state["target_count"] * state["hit_prior"] * state["mean_gain"] / state["N"] * 100


def apply(state: dict, targets: list[str]) -> dict:
    return {**state, "targets": targets, "operator": "oracle sessions -> caption serialization -> detail-preserving extraction -> per-question scope -> inherited eval"}


def stop(history: list[dict]) -> bool:
    return bool(history) and int(history[-1].get("new_strict_hits", 0)) < 2


def accept(before: dict, after: dict) -> bool:
    return (after["strict_hits"] >= 3 and after["text_detail_strict_hits"] >= 2
            and after["caption_strict_hits"] >= 1 and after["delivery_100pct"]
            and after["target_regressions"] == 0 and after["non_target_changes"] == 0)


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
    required = [PREREG, Path(__file__).resolve(), SOURCE / "eval_after_M.jsonl",
                THETA, SOURCE / "memory_snapshot.json",
                SOURCE / "residual_target_failures.jsonl", SOURCE / "injection_context_audit.jsonl",
                SUBSET / "locomo_qa.json", SUBSET / "locomo_sessions.json",
                ROOT / "scripts/coevo_qa300/run_staged_a1r2_m.py",
                ROOT / "scripts/coevo_qa300/run_quick_a1_a3.py",
                ROOT / "scripts/table4_qa300/evaluate.py", ROOT / "evolvemem/extractor.py",
                ROOT / "evolvemem/evolution.py", ROOT / "scripts/repair_scheduler_live_api.py"]
    if any(not p.exists() for p in required):
        raise RuntimeError("missing frozen prerequisite")
    before = quick.rows(SOURCE / "eval_after_M.jsonl")
    memories = quick.load(SOURCE / "memory_snapshot.json")
    residual = {r["qid"] for r in quick.rows(SOURCE / "residual_target_failures.jsonl")}
    if len(before) != N or len(memories) != 5699 or not set(TARGETS) <= residual:
        raise RuntimeError("frozen population/target mismatch")
    if any(float(next(r for r in before if r["qid"] == qid)["f1"]) != 0 for qid in TARGETS):
        raise RuntimeError("target is not a zero-F1 E3b residual")
    sessions = {s[0] for s in quick.load(SUBSET / "locomo_sessions.json")}
    if any(sid not in sessions for x in TARGETS.values() for sid in x["sessions"]):
        raise RuntimeError("frozen source session missing")
    import yaml
    if yaml.safe_load(MAIN_KEY.read_text()).get("model") != MAIN_MODEL:
        raise RuntimeError("main model mapping mismatch")
    if yaml.safe_load(JUDGE_KEY.read_text()).get("model") != JUDGE_MODEL:
        raise RuntimeError("judge model mapping mismatch")
    state = {"target_count": 7, "hit_prior": .33, "mean_gain": .50, "N": N}
    manifest = {"version": "detail_preserving_extraction_v1", "created_before_provider_calls": True,
                "seed": SEED, "main_model": MAIN_MODEL, "judge_model": JUDGE_MODEL,
                "temperature": 0.0, "target_qids": sorted(TARGETS), "target_spec": TARGETS,
                "target_spec_sha256": quick.digest(TARGETS), "source_memory_count": len(memories),
                "source_answer_count": len(before), "oracle_localized_component_pilot": True,
                "predict_gain_pre_run_pp": predict_gain(state), "predict_gain_state": state,
                "files": {str(p.relative_to(ROOT)): quick.sha256(p) for p in required}}
    quick.save(OUT / "freeze_manifest.json", manifest)
    quick.save(OUT / "preregistered_interface_values.json", {
        "predict_gain_pp": manifest["predict_gain_pre_run_pp"], "accept_strict_hits_min": 3,
        "accept_text_detail_strict_min": 2, "accept_caption_strict_min": 1,
        "accept_delivery_rate": 1.0, "accept_non_target_changes": 0,
        "accept_target_regressions": 0, "stop_new_strict_hits_lt": 2})


def verify_freeze() -> dict:
    manifest = quick.load(OUT / "freeze_manifest.json")
    for rel, expected in manifest["files"].items():
        if quick.sha256(ROOT / rel) != expected:
            raise RuntimeError("freeze mismatch: " + rel)
    return manifest


def caption_turns(turns: list[dict]) -> list[dict]:
    result = []
    for original in turns:
        turn = copy.deepcopy(original)
        caption = str(turn.get("blip_caption") or "").strip()
        if caption:
            turn["text"] = str(turn.get("text") or "") + f" [Image caption: {caption}]"
        result.append(turn)
    return result


def extract_all(ctx, qa: list[dict], sessions: list, memories: list[dict]) -> dict:
    import evolvemem.extractor as extractor_module
    from evolvemem.extractor import ExtractionConfig, MemoryExtractor
    extractor_module.TARGETED_EVIDENCE_EXTRACTION_PROMPT = PROMPT
    qmap = {q["meta"]["qid"]: q for q in qa}
    session_map = {s[0]: s for s in sessions}
    new, records = [], []
    for qid in sorted(TARGETS):
        q = qmap[qid]
        for sid in TARGETS[qid]["sessions"]:
            _sid, date, raw_turns = session_map[sid]
            turns = caption_turns(raw_turns)
            key = quick.digest([qid, sid, "detail_preserving_caption_v1"])
            llm = ctx.api(OUT / "extraction" / key, 3, 0.0)
            extractor = MemoryExtractor(llm, ExtractionConfig(max_retries=3, llm_max_tokens=4096,
                                                               llm_temperature=0.0, min_restatement_words=3))
            value = extractor.extract_targeted_evidence(
                turns, sid, date,
                targets=[{"qid": qid, "question": q["question"],
                          "evidence_ids": list(q["meta"]["extras"].get("evidence") or [])}],
            )
            accepted = []
            for memory in value.memories:
                item = dict(memory)
                item.update({"target_qids": [qid], "repair_origin_target_qids": [qid],
                             "coevo_scope": "per_question", "detail_preserving_pilot": True,
                             "caption_serialized": any(t.get("blip_caption") for t in raw_turns)})
                accepted.append(item)
                new.append(item)
            records.append({"qid": qid, "group": TARGETS[qid]["group"], "session_id": sid,
                            "evidence_ids": list(q["meta"]["extras"].get("evidence") or []),
                            "caption_turn_count": sum(bool(t.get("blip_caption")) for t in raw_turns),
                            "success": value.success, "error": value.error, "memories": accepted})
        print(f"detail extraction {sum(r['qid']==qid for r in records)}/{len(TARGETS[qid]['sessions'])} for {qid}", flush=True)
    new = quick.assign_memory_ids(new, "detail-preserving")
    # Replace audit copies with their assigned IDs.
    by_key = collections.defaultdict(list)
    for m in new:
        by_key[(m["target_qids"][0], m["session_id"])].append(m)
    for r in records:
        r["memories"] = by_key[(r["qid"], r["session_id"])]
    result = {"new": new, "records": records, "target_count": len(TARGETS),
              "source_session_count": sum(len(x["sessions"]) for x in TARGETS.values()),
              "new_memory_count": len(new), "scope": "per_question", "locator_attempts": 0}
    quick.save(OUT / "extraction/completed.json", result)
    quick.write_rows(OUT / "extraction_records.jsonl", records)
    return result


def parse_judge(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("judge returned no JSON")
    x = json.loads(m.group(0))
    return {"correct": bool(x["correct"]), "score": float(x["score"]),
            "rationale": str(x.get("rationale") or "")}


def judge_all(rows: list[dict]) -> dict:
    from repair_scheduler_live_api import DurableAPI
    from run_benchmark import _load_key_config
    cfg = dict(_load_key_config(str(JUDGE_KEY)))
    cfg.update({"model": JUDGE_MODEL, "temperature": 0.0, "seed": SEED})
    result = {}
    for i, row in enumerate(rows, 1):
        result[row["qid"]] = {}
        for label, answer in (("before", row["prediction_before"]), ("after", row["prediction_after"])):
            judgments = []
            for order in ("reference_first", "candidate_first"):
                fields = (f"REFERENCE: {row['reference_answer']}\nCANDIDATE: {answer}" if order == "reference_first"
                          else f"CANDIDATE: {answer}\nREFERENCE: {row['reference_answer']}")
                messages = [{"role": "system", "content": "You are a strict QA answer judge. Return JSON only."},
                            {"role": "user", "content":
                             "Judge whether CANDIDATE correctly answers QUESTION given REFERENCE. "
                             "Allow concise paraphrases; reject contradictions or missing required facts. "
                             "Return {\"correct\":boolean,\"score\":number from 0 to 1,\"rationale\":short string}.\n"
                             f"QUESTION: {row['question']}\n{fields}"}]
                log = OUT / "judge" / row["qid"] / label / order / "provider_attempts.jsonl"
                raw = DurableAPI(cfg, log, 3)(messages, max_tokens=256, temperature=0.0)
                judgments.append({"order": order, "raw": raw, **parse_judge(raw)})
            result[row["qid"]][label] = {
                "judgments": judgments,
                "mean_correct": statistics.fmean(float(x["correct"]) for x in judgments),
                "mean_score": statistics.fmean(x["score"] for x in judgments)}
        print(f"detail judge {i}/{len(rows)}", flush=True)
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
        memories = quick.load(SOURCE / "memory_snapshot.json")
        before = quick.rows(SOURCE / "eval_after_M.jsonl")
        theta = quick.load(THETA)
        embed = SentenceTransformer(str(m.EMBED), device="cpu")
        ctx = staged.context(OUT, embed, qa, sessions, memories)
        ctx.m.KEY_FILE = MAIN_KEY
        ctx.m.MODEL = MAIN_MODEL
        extracted = extract_all(ctx, qa, sessions, memories)
        after = quick.eval_phase(ctx, "eval_after_detail_extraction", memories + extracted["new"], qa, theta, before)
        quick.write_rows(OUT / "eval_after_detail_extraction.jsonl", after)
        before_by = {r["qid"]: r for r in before}
        after_by = {r["qid"]: r for r in after}
        new_by_qid = collections.defaultdict(list)
        for mem in extracted["new"]:
            new_by_qid[mem["target_qids"][0]].append(mem)
        target_set = set(TARGETS)
        non_target_changes, target_regressions, delivery = [], [], []
        rows = []
        for old in before:
            cur = after_by[old["qid"]]
            lineage = (cur.get("table4_lineage") or {}).get("type")
            if old["qid"] not in target_set:
                if cur["prediction"] != old["prediction"] or float(cur["f1"]) != float(old["f1"]) or lineage != "inherited":
                    non_target_changes.append(old["qid"])
                rows.append({"qid": old["qid"], "category": int(old["category"]),
                             "reference_answer": old["reference"], "prediction_before": old["prediction"],
                             "prediction_after": old["prediction"], "f1_before": float(old["f1"]),
                             "f1_after": float(old["f1"]), "fresh_or_inherited": "inherited"})
                continue
            expected = [m["memory_id"] for m in new_by_qid[old["qid"]]]
            final = [str(x.get("memory_id")) for x in cur["trajectory"]["retrieval"]["final_retrieved"]]
            ok = all(mid in final for mid in expected)
            delivery.append({"qid": old["qid"], "injected_ids": expected,
                             "final_context_memory_ids": final, "delivery_ok": ok,
                             "fresh_or_inherited": lineage})
            if float(cur["f1"]) < float(old["f1"]):
                target_regressions.append(old["qid"])
            rows.append({"qid": old["qid"], "group": TARGETS[old["qid"]]["group"],
                         "category": int(old["category"]), "question": old["question"],
                         "reference_answer": old["reference"], "prediction_before": old["prediction"],
                         "prediction_after": cur["prediction"], "f1_before": float(old["f1"]),
                         "f1_after": float(cur["f1"]), "delta_f1": float(cur["f1"])-float(old["f1"]),
                         "new_memories": new_by_qid[old["qid"]], "delivery_ok": ok,
                         "fresh_or_inherited": lineage})
        quick.write_rows(OUT / "injection_context_audit.jsonl", delivery)
        target_rows = [r for r in rows if r["qid"] in target_set]
        judges = judge_all(target_rows)
        for row in target_rows:
            row["judge_before"] = judges[row["qid"]]["before"]
            row["judge_after"] = judges[row["qid"]]["after"]
        quick.write_rows(OUT / "results.jsonl", rows)
        hits = sum(r["f1_before"] == 0 and r["f1_after"] > 0 for r in target_rows)
        strict = sum(r["f1_after"] >= .5 for r in target_rows)
        detail_strict = sum(r["f1_after"] >= .5 for r in target_rows if r["group"] == "text_detail")
        caption_strict = sum(r["f1_after"] >= .5 for r in target_rows if r["group"] == "caption")
        after_state = {"strict_hits": strict, "text_detail_strict_hits": detail_strict,
                       "caption_strict_hits": caption_strict,
                       "delivery_100pct": bool(delivery) and all(r["delivery_ok"] for r in delivery),
                       "target_regressions": len(target_regressions),
                       "non_target_changes": len(non_target_changes)}
        passed = accept({}, after_state)
        usage = {"extraction": usage_stats(OUT / "extraction"),
                 "answer": usage_stats(OUT / "eval_after_detail_extraction"),
                 "judge": usage_stats(OUT / "judge")}
        report = {"status": "completed", "decision": "PASS" if passed else "FAIL",
                  "role": "QA300 mechanism/process acceptance; not effect-size validation",
                  "oracle_localized_component_pilot": True, "main_model": MAIN_MODEL,
                  "judge_model": JUDGE_MODEL, "temperature": 0.0, "targets": len(TARGETS),
                  "text_detail_targets": 5, "caption_targets": 2, "hits": hits,
                  "strict_hits": strict, "text_detail_strict_hits": detail_strict,
                  "caption_strict_hits": caption_strict,
                  "judge_correct_before": sum(judges[q]["before"]["mean_correct"] for q in judges),
                  "judge_correct_after": sum(judges[q]["after"]["mean_correct"] for q in judges),
                  "judge_mean_score_before": statistics.fmean(judges[q]["before"]["mean_score"] for q in judges),
                  "judge_mean_score_after": statistics.fmean(judges[q]["after"]["mean_score"] for q in judges),
                  "new_memory_count": len(extracted["new"]), "source_session_count": extracted["source_session_count"],
                  "delivery_rate": sum(r["delivery_ok"] for r in delivery)/len(delivery),
                  "non_target_count": 293, "non_target_changes": non_target_changes,
                  "target_regressions": target_regressions, "usage": usage,
                  "criteria": {"strict_hits_at_least_3_of_7": strict >= 3,
                               "text_detail_strict_at_least_2_of_5": detail_strict >= 2,
                               "caption_strict_at_least_1_of_2": caption_strict >= 1,
                               "delivery_100pct": after_state["delivery_100pct"],
                               "non_target_zero_change_and_inherited": not non_target_changes,
                               "target_regressions_zero": not target_regressions},
                  "interface": {"predict_gain": {"definition": "target_count * .33 * .50 / N * 100",
                                                   "state": manifest["predict_gain_state"],
                                                   "value_pp": manifest["predict_gain_pre_run_pp"]},
                                "apply": {"definition": apply({}, sorted(TARGETS))["operator"],
                                          "targets": sorted(TARGETS)},
                                "accept": {"definition": "frozen PASS conjunction", "value": passed},
                                "stop": {"definition": "latest pass new strict hits < 2",
                                         "history": [{"new_strict_hits": strict}],
                                         "value": stop([{"new_strict_hits": strict}])}}}
        quick.save(OUT / "REPORT.json", report)
        lines = ["# Detail-preserving and caption-aware extraction pilot", "",
                 f"Decision: **{report['decision']}**. Strict hits {strict}/7 "
                 f"(text detail {detail_strict}/5; caption {caption_strict}/2); token-F1 hits {hits}/7.", "",
                 "This is an oracle-localized QA300 component/process acceptance test, not an end-to-end effect-size result.", "",
                 "## Preregistered criteria", ""]
        lines += [f"- {k}: **{'PASS' if v else 'FAIL'}**" for k, v in report["criteria"].items()]
        lines += ["", "## Judge and cost", "",
                  f"- Two-order judge correct totals: {report['judge_correct_before']:.1f}/7 -> {report['judge_correct_after']:.1f}/7.",
                  f"- Judge mean score: {report['judge_mean_score_before']:.3f} -> {report['judge_mean_score_after']:.3f}.",
                  f"- Provider attempts: extraction {usage['extraction']['attempts']}, answer {usage['answer']['attempts']}, judge {usage['judge']['attempts']}.",
                  f"- Scoped delivery: {sum(r['delivery_ok'] for r in delivery)}/{len(delivery)}; non-target changes: {len(non_target_changes)}.",
                  "", "## Unified interface", "",
                  f"- `predict_gain`: {manifest['predict_gain_pre_run_pp']:.3f} pp before running.",
                  f"- `apply`: {report['interface']['apply']['definition']}.",
                  f"- `accept`: `{str(passed).lower()}`.",
                  f"- `stop`: `{str(report['interface']['stop']['value']).lower()}`.",
                  "", "## Per target", "",
                  "| qid | group | before | after | F1 | judge before | judge after | delivered |",
                  "|---|---|---|---|---:|---:|---:|---:|"]
        for r in target_rows:
            lines.append(f"| {r['qid']} | {r['group']} | {r['prediction_before']} | {r['prediction_after']} | "
                         f"{r['f1_after']:.3f} | {r['judge_before']['mean_correct']:.1f} | "
                         f"{r['judge_after']['mean_correct']:.1f} | {'yes' if r['delivery_ok'] else 'no'} |")
        (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
        quick.save(OUT / "completed.json", {"status": "completed", "time": time.time(), "decision": report["decision"]})


def package() -> dict:
    if not (OUT / "completed.json").exists():
        raise RuntimeError("experiment incomplete")
    files = [p for p in OUT.rglob("*") if p.is_file() and p.name != "bundle_verification.json"]
    files += [PREREG, Path(__file__).resolve(), SOURCE / "eval_after_M.jsonl", THETA,
              SOURCE / "memory_snapshot.json", SOURCE / "residual_target_failures.jsonl",
              SOURCE / "injection_context_audit.jsonl", SUBSET / "locomo_qa.json",
              SUBSET / "locomo_sessions.json", ROOT / "scripts/coevo_qa300/run_staged_a1r2_m.py",
              ROOT / "scripts/coevo_qa300/run_quick_a1_a3.py", ROOT / "scripts/table4_qa300/evaluate.py",
              ROOT / "evolvemem/extractor.py", ROOT / "evolvemem/evolution.py",
              ROOT / "scripts/repair_scheduler_live_api.py"]
    files = sorted(set(files))
    records = {str(p.relative_to(ROOT)): quick.sha256(p) for p in files}
    dst = ROOT / "artifacts/experiment_bundles/coevo_qa300_detail_preserving_extraction_20260914_ALL_DATA.tar.xz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst, "w:xz", preset=6) as archive:
        for p in files:
            archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        payload = json.dumps(records, sort_keys=True, indent=2).encode()
        info = tarfile.TarInfo("FILE_MANIFEST.json")
        info.size = len(payload)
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
    if args.command in {"prepare", "all"}:
        prepare()
    if args.command in {"run", "all"}:
        run()
    if args.command in {"package", "all"}:
        print(json.dumps(package(), indent=2))


if __name__ == "__main__":
    main()
