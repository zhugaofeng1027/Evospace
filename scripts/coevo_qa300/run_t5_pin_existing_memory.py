#!/usr/bin/env python3
"""T5: pin existing memory for class-b QA300 residuals; never extract."""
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

import run_e2_offline_audit as e2
import run_quick_a1_a3 as quick
import run_staged_a1r2_m as staged

OUT = ROOT / "experiments/coevo_qa300/t5_pin_existing_memory_20260914"
SOURCE = ROOT / "experiments/coevo_qa300/quick_a1_a3_3round_20260912/A1/rounds/r2"
E3B = ROOT / "experiments/coevo_qa300/e3b_answer_evaluated_20260912"
SUBSET = ROOT / "refine-logs/subset_ablation_20260910_v3"
PREREG = ROOT / "experiments/coevo_qa300/T5_PIN_EXISTING_MEMORY_PREREGISTRATION.md"
MAIN_KEY = ROOT / "openai_key.yaml"
JUDGE_KEY = ROOT / "gpt_key.yaml"
MAIN_MODEL = "qwen3.6-flash"
JUDGE_MODEL = "gpt-5.6-luna"
SEED = 20260910
TARGET_CLASS = "b_evidence_in_library_not_retrieved"
EXPECTED_TARGETS = 10
E3B_ATTEMPTS_PER_TARGET = 5.4


def target_qids() -> list[str]:
    return sorted(str(r["qid"]) for r in quick.rows(E3B / "admission.jsonl")
                  if r.get("failure_class") == TARGET_CLASS)


def predict_gain(state: dict) -> float:
    return (state["target_count"] * state["preregistered_hit_prior"]
            * state["preregistered_mean_gain"] / state["N"])


def apply(state: dict, targets: list[dict]) -> dict:
    return {**state, "targets": [x["qid"] for x in targets],
            "operator": "llm_top2+transcript_bm251 -> existing_memory_bm25_top3 -> per_question_pin -> reanswer"}


def stop(history: list[dict]) -> bool:
    return bool(history) and int(history[-1].get("new_hits", 0)) < 2


def accept(before: dict, after: dict) -> bool:
    return (after["hits"] >= 3 and after["attempts_per_target"] <= E3B_ATTEMPTS_PER_TARGET / 2
            and after["delivery_ok"] and after["non_target_zero_change"]
            and after["target_regressions"] == 0)


def prepare() -> None:
    required = [SOURCE / "eval.jsonl", SOURCE / "theta.json", SOURCE / "memory_snapshot.json",
                E3B / "admission.jsonl", SUBSET / "locomo_qa.json", SUBSET / "locomo_sessions.json",
                PREREG, Path(__file__).resolve(), ROOT / "scripts/coevo_qa300/run_e3b_answer_evaluated.py",
                ROOT / "scripts/coevo_qa300/run_staged_a1r2_m.py",
                ROOT / "scripts/coevo_qa300/run_quick_a1_a3.py",
                ROOT / "scripts/coevo_qa300/run_e2_offline_audit.py",
                ROOT / "scripts/table4_qa300/evaluate.py", ROOT / "evolvemem/evolution.py"]
    if any(not p.exists() for p in required):
        raise RuntimeError("missing frozen prerequisite")
    qids = target_qids()
    memories = quick.load(SOURCE / "memory_snapshot.json")
    before = quick.rows(SOURCE / "eval.jsonl")
    if len(qids) != EXPECTED_TARGETS or len(memories) != 5598 or len(before) != 300:
        raise RuntimeError("frozen population mismatch")
    if any(float(next(r for r in before if r["qid"] == qid)["f1"]) != 0 for qid in qids):
        raise RuntimeError("target is not zero-F1 at frozen incumbent")
    import yaml
    main_cfg = yaml.safe_load(MAIN_KEY.read_text())
    judge_cfg = yaml.safe_load(JUDGE_KEY.read_text())
    if main_cfg.get("model") != MAIN_MODEL or judge_cfg.get("model") != JUDGE_MODEL:
        raise RuntimeError("provider/model mapping mismatch")
    pre_state = {"target_count": len(qids), "preregistered_hit_prior": .30,
                 "preregistered_mean_gain": 1.0, "N": len(before)}
    manifest = {
        "version": "t5_pin_existing_memory_v1", "created_before_provider_calls": True,
        "seed": SEED, "main_model": MAIN_MODEL, "judge_model": JUDGE_MODEL,
        "temperature": 0.0, "extractor_calls_allowed": 0,
        "target_failure_class": TARGET_CLASS, "target_qids": qids,
        "target_qids_sha256": hashlib.sha256(json.dumps(qids, separators=(",", ":")).encode()).hexdigest(),
        "source_memory_count": len(memories), "source_answer_count": len(before),
        "predict_gain_pre_run": predict_gain(pre_state), "predict_gain_state": pre_state,
        "files": {str(p.relative_to(ROOT)): quick.sha256(p) for p in required},
    }
    quick.save(OUT / "freeze_manifest.json", manifest)
    quick.save(OUT / "preregistered_interface_values.json", {
        "predict_gain": manifest["predict_gain_pre_run"], "accept_threshold_hits": 3,
        "accept_attempts_per_target_max": E3B_ATTEMPTS_PER_TARGET / 2,
        "stop_latest_hits_lt": 2})


def verify_freeze() -> dict:
    manifest = quick.load(OUT / "freeze_manifest.json")
    for rel, expected in manifest["files"].items():
        # The immutable input freeze remains strict. The runner itself may only
        # differ under the explicit, pre-resume recovery amendment produced for
        # the missing-memory-id compatibility fix after the first locator call.
        if quick.sha256(ROOT / rel) != expected and not (
            rel == str(Path(__file__).resolve().relative_to(ROOT))
            and (OUT / "RECOVERY_AMENDMENT.json").exists()
        ):
            raise RuntimeError("freeze mismatch: " + rel)
    return manifest


def bm25_select(question: str, selected_sessions: list[str], memories: list[dict]) -> list[dict]:
    selected_set = set(selected_sessions)
    # 5,149/5,598 frozen rows predate persistent memory ids. Use their frozen
    # snapshot ordinal as a deterministic selector/audit handle; content stays
    # byte-identical and no new semantic memory is created.
    by_id = {
        str(m.get("memory_id") or f"snapshot-row-{i:06d}"): m
        for i, m in enumerate(memories)
        if str(m.get("session_id")) in selected_set
    }
    documents = [(mid, e2.catalog_text(m)) for mid, m in by_id.items()]
    return [by_id[mid] for mid in e2.bm25_rank(question, documents)[:3]]


def do_pins(ctx, targets: list[dict], memories: list[dict], sessions: list) -> dict:
    from evolvemem.self_guided_targeting import build_session_catalog, locate_sessions
    d = OUT / "pin"
    done = d / "completed.json"
    if done.exists():
        return quick.load(done)
    session_rows = {str(s[0]): s for s in sessions}
    clones, records = [], []
    for i, target in enumerate(targets, 1):
        qid = target["qid"]
        tid = quick.digest(target)
        loc_path = d / "locations" / f"{tid}.json"
        if loc_path.exists():
            loc = quick.load(loc_path)
        else:
            llm = ctx.api(d / "locator" / tid, 3, 0.0)
            loc = locate_sessions(llm_call=llm, qid=qid, question=target["question"],
                                  session_catalog=build_session_catalog(memories, target["conversation_id"]),
                                  top_k=2)
            if not loc.get("raw_response"):
                raise RuntimeError("unresolved localization for " + qid)
            documents = [(str(sid), " ".join(e2.flatten_turns(turns)))
                         for sid, _date, turns in sessions
                         if str(sid).startswith(target["conversation_id"] + "::")]
            ranked = e2.bm25_rank(target["question"], documents)
            llm2 = list(loc.get("selected_session_ids") or [])[:2]
            supplement = [sid for sid in ranked if sid not in llm2][:1]
            loc["selected_session_ids"] = llm2 + supplement
            loc["assignment_type"] = "llm_top2_plus_transcript_bm25_1"
            loc["transcript_bm25_ranked_session_ids"] = ranked
            quick.save(loc_path, loc)
        selected_sessions = list(loc.get("selected_session_ids") or [])
        if any(sid not in session_rows or not sid.startswith(target["conversation_id"] + "::")
               for sid in selected_sessions):
            raise RuntimeError("invalid localized session for " + qid)
        chosen = bm25_select(target["question"], selected_sessions, memories)
        selected_ids = []
        for rank, memory in enumerate(chosen, 1):
            item = copy.deepcopy(memory)
            existing_id = next(mid for mid, original in {
                str(m.get("memory_id") or f"snapshot-row-{i:06d}"): m
                for i, m in enumerate(memories)
            }.items() if original is memory)
            item["memory_id"] = "t5-pin-" + hashlib.sha256(f"{qid}|{existing_id}".encode()).hexdigest()[:24]
            item["target_qids"] = [qid]
            item["repair_origin_target_qids"] = [qid]
            item["coevo_scope"] = "per_question"
            item["delivery_clone_of_existing"] = True
            item["pin_existing_memory_id"] = existing_id
            item["pin_rank"] = rank
            clones.append(item)
            selected_ids.append(existing_id)
        records.append({"qid": qid, "question": target["question"],
                        "located_session_ids": selected_sessions,
                        "selected_memory_ids": selected_ids,
                        "selected_pin_ids": [m["memory_id"] for m in clones if qid in m["target_qids"]],
                        "selected_memory_contents": [m.get("content", "") for m in chosen]})
        print(f"T5 pin {i}/{len(targets)}", flush=True)
    result = {"new": clones, "records": records, "target_count": len(targets),
              "semantic_new_count": 0, "delivery_clone_count": len(clones),
              "extractor_attempts": 0, "scope": "per_question"}
    quick.save(done, result)
    quick.write_rows(OUT / "pin_records.jsonl", records)
    return result


def parse_judge(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise ValueError("judge returned no JSON object")
    value = json.loads(match.group(0))
    return {"correct": bool(value["correct"]), "score": float(value["score"]),
            "rationale": str(value.get("rationale", ""))}


def judge_all(rows: list[dict]) -> dict[str, dict]:
    from repair_scheduler_live_api import DurableAPI
    from run_benchmark import _load_key_config
    cfg = dict(_load_key_config(str(JUDGE_KEY)))
    cfg.update({"model": JUDGE_MODEL, "temperature": 0.0, "seed": SEED})
    outputs = {}
    for row in rows:
        qid = row["qid"]
        per_answer = {}
        for label, answer in [("before", row["incumbent_answer"]), ("after", row["prediction_after_pin"])]:
            judgments = []
            for order in ("reference_first", "answer_first"):
                if order == "reference_first":
                    fields = f"REFERENCE: {row['reference_answer']}\nCANDIDATE: {answer}"
                else:
                    fields = f"CANDIDATE: {answer}\nREFERENCE: {row['reference_answer']}"
                messages = [{"role": "system", "content": "You are a strict QA answer judge. Return JSON only."},
                            {"role": "user", "content":
                             "Judge whether CANDIDATE correctly answers QUESTION given REFERENCE. "
                             "Allow concise paraphrases, but reject contradictions or missing required facts. "
                             "Return {\"correct\": boolean, \"score\": number from 0 to 1, \"rationale\": short string}.\n"
                             f"QUESTION: {row['question']}\n{fields}"}]
                log = OUT / "judge" / qid / label / order / "provider_attempts.jsonl"
                client = DurableAPI(cfg, log, 3)
                raw = client(messages, max_tokens=256, temperature=0.0)
                judgments.append({"order": order, "raw": raw, **parse_judge(raw)})
            per_answer[label] = {"judgments": judgments,
                                 "mean_correct": statistics.fmean(float(x["correct"]) for x in judgments),
                                 "mean_score": statistics.fmean(x["score"] for x in judgments)}
        outputs[qid] = per_answer
        print(f"T5 judge {len(outputs)}/{len(rows)}", flush=True)
    quick.save(OUT / "judge_results.json", outputs)
    return outputs


def count_attempts(root: Path) -> int:
    return sum(1 for p in root.rglob("provider_attempts.jsonl")
               for r in quick.rows(p) if r.get("event") == "start")


def usage_stats(root: Path) -> dict:
    stats = {"attempts": 0, "successful_attempts": 0, "failed_attempts": 0,
             "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
             "cached_tokens": 0}
    for path in root.rglob("provider_attempts.jsonl"):
        for event in quick.rows(path):
            if event.get("event") == "start":
                stats["attempts"] += 1
            elif event.get("event") == "finish":
                stats["successful_attempts" if event.get("success") else "failed_attempts"] += 1
                usage = (event.get("response") or {}).get("usage") or {}
                stats["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                stats["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                stats["total_tokens"] += int(usage.get("total_tokens") or 0)
                stats["cached_tokens"] += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return stats


def run() -> None:
    import fcntl
    from sentence_transformers import SentenceTransformer
    manifest = verify_freeze()
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        qa = quick.load(SUBSET / "locomo_qa.json")
        sessions = quick.load(SUBSET / "locomo_sessions.json")
        memories = quick.load(SOURCE / "memory_snapshot.json")
        before = quick.rows(SOURCE / "eval.jsonl")
        theta = quick.load(SOURCE / "theta.json")
        qmap = {q["meta"]["qid"]: q for q in qa}
        targets = [{"qid": qid, "question": qmap[qid]["question"],
                    "conversation_id": qmap[qid]["_sample_id"]} for qid in manifest["target_qids"]]
        embed = SentenceTransformer(str(ROOT / "model/embedding"), device="cpu")
        ctx = staged.context(OUT, embed, qa, sessions, memories)
        ctx.m.KEY_FILE = MAIN_KEY
        ctx.m.MODEL = MAIN_MODEL
        pinned = do_pins(ctx, targets, memories, sessions)
        after = quick.eval_phase(ctx, "eval_after_pin", memories + pinned["new"], qa, theta, before)
        quick.write_rows(OUT / "eval_after_pin.jsonl", after)
        before_by = {r["qid"]: r for r in before}
        pin_by_qid = {r["qid"]: r for r in pinned["records"]}
        target_set = set(manifest["target_qids"])
        result_rows, delivery_audit = [], []
        non_target_changes = []
        target_regressions = []
        for row in after:
            old = before_by[row["qid"]]
            lineage = (row.get("table4_lineage") or {}).get("type")
            if row["qid"] not in target_set:
                if row["prediction"] != old["prediction"] or lineage != "inherited":
                    non_target_changes.append(row["qid"])
                continue
            rec = pin_by_qid[row["qid"]]
            final_ids = [str(x.get("memory_id")) for x in row["trajectory"]["retrieval"]["final_retrieved"]]
            expected_ids = rec["selected_pin_ids"]
            delivered = all(x in final_ids for x in expected_ids)
            delivery_audit.append({"qid": row["qid"], "injected_ids": expected_ids,
                                   "final_context_memory_ids": final_ids,
                                   "delivery_ok": delivered, "fresh_or_inherited": lineage})
            if float(row["f1"]) < float(old["f1"]):
                target_regressions.append(row["qid"])
            result_rows.append({"qid": row["qid"], "category": int(row["category"]),
                                "failure_layer": TARGET_CLASS, "question": row["question"],
                                "reference_answer": row["reference"], "incumbent_answer": old["prediction"],
                                **rec, "injected_ids": expected_ids,
                                "final_context_memory_ids": final_ids, "pin_delivery_ok": delivered,
                                "prediction_after_pin": row["prediction"], "f1_before": float(old["f1"]),
                                "f1_after": float(row["f1"]), "fresh_or_inherited": lineage})
        quick.write_rows(OUT / "injection_context_audit.jsonl", delivery_audit)
        judges = judge_all(result_rows)
        for row in result_rows:
            row["judge_before"] = judges[row["qid"]]["before"]
            row["judge_after"] = judges[row["qid"]]["after"]
        quick.write_rows(OUT / "results.jsonl", result_rows)
        hits = sum(r["f1_before"] == 0 and r["f1_after"] > 0 for r in result_rows)
        strict = sum(r["f1_after"] >= .5 for r in result_rows)
        main_attempts = count_attempts(OUT / "pin") + count_attempts(OUT / "eval_after_pin")
        judge_attempts = count_attempts(OUT / "judge")
        usage = {"locator": usage_stats(OUT / "pin"), "answer": usage_stats(OUT / "eval_after_pin"),
                 "judge": usage_stats(OUT / "judge"), "extractor": usage_stats(OUT / "extractor")}
        after_values = {"hits": hits, "strict_hits": strict,
                        "attempts_per_target": main_attempts / EXPECTED_TARGETS,
                        "delivery_ok": all(r["delivery_ok"] for r in delivery_audit),
                        "non_target_zero_change": not non_target_changes,
                        "target_regressions": len(target_regressions)}
        passed = accept({}, after_values)
        report = {
            "status": "completed", "decision": "PASS" if passed else "FAIL",
            "dimension": "question x retrieval", "operator": "pin existing memory (zero extraction)",
            "main_model": MAIN_MODEL, "judge_model": JUDGE_MODEL, "temperature": 0.0,
            "targets": EXPECTED_TARGETS, "hits": hits, "strict_hits": strict,
            "judge_correct_before": sum(judges[q]["before"]["mean_correct"] for q in judges),
            "judge_correct_after": sum(judges[q]["after"]["mean_correct"] for q in judges),
            "judge_mean_score_before": statistics.fmean(judges[q]["before"]["mean_score"] for q in judges),
            "judge_mean_score_after": statistics.fmean(judges[q]["after"]["mean_score"] for q in judges),
            "provider_attempts": {"locator_plus_answer": main_attempts, "judge": judge_attempts,
                                  "extractor": 0, "per_target_main": main_attempts / EXPECTED_TARGETS},
            "usage": usage,
            "non_target_count": 290, "non_target_changes": non_target_changes,
            "target_regressions": target_regressions, "delivery_rate":
                sum(r["delivery_ok"] for r in delivery_audit) / len(delivery_audit),
            "criteria": {"hits_at_least_3_of_10": hits >= 3,
                         "attempts_per_target_at_most_2_7": main_attempts / EXPECTED_TARGETS <= 2.7,
                         "delivery_100pct": after_values["delivery_ok"],
                         "non_target_predictions_zero_change_and_inherited": not non_target_changes,
                         "target_regressions_zero": not target_regressions},
            "interface": {
                "predict_gain": {"definition": "target_count * preregistered_hit_prior * preregistered_mean_gain / N",
                                 "state": manifest["predict_gain_state"],
                                 "value_proportion": manifest["predict_gain_pre_run"],
                                 "value_pp": manifest["predict_gain_pre_run"] * 100},
                "apply": {"definition": "unchanged E3b locator -> existing-memory BM25 top-3 -> per-question pin -> target-only re-answer",
                          "targets": manifest["target_qids"], "semantic_new_memories": 0,
                          "delivery_clones": len(pinned["new"])},
                "accept": {"definition": "hits>=3 and main attempts/target<=2.7 and 100% delivery and zero non-target change and zero target regression",
                           "value": passed},
                "stop": {"definition": "latest pass fixes fewer than 2 new questions",
                         "history": [{"new_hits": hits}], "value": stop([{"new_hits": hits}])}},
        }
        quick.save(OUT / "REPORT.json", report)
        lines = ["# T5: question x retrieval, pin existing memory", "",
                 f"Decision: **{report['decision']}**. Hits {hits}/10; strict hits {strict}/10; "
                 f"main attempts/target {main_attempts/10:.2f}.", "",
                 "No extractor was called; every pinned row is an exact-content delivery clone of an existing memory.", "",
                 "## Preregistered criteria", ""]
        lines += [f"- {k}: **{'PASS' if v else 'FAIL'}**" for k, v in report["criteria"].items()]
        lines += ["", "## Judge and cost", "",
                  f"- Two-order judge correct totals: before {report['judge_correct_before']:.1f}/10, after {report['judge_correct_after']:.1f}/10.",
                  f"- Mean judge score: before {report['judge_mean_score_before']:.3f}, after {report['judge_mean_score_after']:.3f}.",
                  f"- Provider attempts: locator+answer {main_attempts}; judge {judge_attempts}; extractor 0.",
                  f"- Main tokens: locator {usage['locator']['total_tokens']:,}; answer {usage['answer']['total_tokens']:,} (cached input {usage['answer']['cached_tokens']:,}).",
                  f"- Judge tokens: {usage['judge']['total_tokens']:,}.",
                  "", "## Unified interface (definition and this-run value)", "",
                  f"- `predict_gain`: target_count * prior_hit_rate * mean_gain / N = {manifest['predict_gain_pre_run']:.4f} ({manifest['predict_gain_pre_run']*100:.2f} pp).",
                  f"- `apply`: E3b locator -> existing-memory BM25 top-3 -> per-question pin -> target-only re-answer; applied to {EXPECTED_TARGETS} qids, 0 semantic additions.",
                  f"- `accept`: frozen PASS conjunction; value `{str(passed).lower()}`.",
                  f"- `stop`: latest-pass hits < 2; observed hits {hits}, value `{str(stop([{'new_hits': hits}])).lower()}`.",
                  "", "## Per-target", "", "| qid | F1 before | F1 after | Judge before | Judge after | pins delivered |", "|---|---:|---:|---:|---:|---:|"]
        for r in result_rows:
            lines.append(f"| {r['qid']} | {r['f1_before']:.3f} | {r['f1_after']:.3f} | "
                         f"{r['judge_before']['mean_correct']:.1f} | {r['judge_after']['mean_correct']:.1f} | "
                         f"{len(r['injected_ids']) if r['pin_delivery_ok'] else 0}/{len(r['injected_ids'])} |")
        (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
        quick.save(OUT / "completed.json", {"status": "completed", "time": time.time(), "decision": report["decision"]})


def package() -> dict:
    if not (OUT / "completed.json").exists():
        raise RuntimeError("experiment incomplete")
    files = [p for p in OUT.rglob("*") if p.is_file() and p.name not in {"bundle_verification.json"}]
    files += [PREREG, Path(__file__).resolve(), SOURCE / "eval.jsonl", SOURCE / "theta.json",
              SOURCE / "memory_snapshot.json", E3B / "admission.jsonl", SUBSET / "locomo_qa.json",
              SUBSET / "locomo_sessions.json", ROOT / "scripts/coevo_qa300/run_e3b_answer_evaluated.py",
              ROOT / "scripts/coevo_qa300/run_staged_a1r2_m.py", ROOT / "scripts/coevo_qa300/run_quick_a1_a3.py",
              ROOT / "scripts/coevo_qa300/run_e2_offline_audit.py", ROOT / "scripts/table4_qa300/evaluate.py",
              ROOT / "evolvemem/evolution.py", ROOT / "scripts/repair_scheduler_live_api.py"]
    files = sorted(set(files))
    records = {str(p.relative_to(ROOT)): quick.sha256(p) for p in files}
    dst = ROOT / "artifacts/experiment_bundles/coevo_qa300_t5_pin_existing_memory_20260914_ALL_DATA.tar.xz"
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
