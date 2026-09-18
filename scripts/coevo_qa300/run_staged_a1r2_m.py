#!/usr/bin/env python3
"""One routed, delivery-corrected M-step from the committed A1 R2 state."""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import os
import random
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

OUT = ROOT / "experiments/coevo_qa300/staged_a1r2_m_20260912"
QUICK = ROOT / "experiments/coevo_qa300/quick_a1_a3_3round_20260912"
SOURCE = QUICK / "A1/rounds/r2"
PREREG = ROOT / "experiments/coevo_qa300/STAGED_A1R2_M_PREREGISTRATION.md"
CONFIG = ROOT / "experiments/coevo_qa300/configs/staged_A1R2_M.yaml"
SUBSET = ROOT / "refine-logs/subset_ablation_20260910_v3"
SEED = 20260910
MODEL = "qwen3.6-flash"
CAP = 150


def norm(text) -> str:
    return " ".join(str(text or "").lower().split())


def context(out: Path, embed, qa: list[dict], sessions: list, memories: list[dict]):
    import run_frozen_memory_mechanism_ablation as m
    from run_table4_qa300 import Context, jr, write_rows
    ctx = Context()
    ctx.out = out
    ctx.out.mkdir(parents=True, exist_ok=True)
    ctx.root_out = OUT
    ctx.m = m
    ctx.seed = SEED
    ctx.m0 = memories
    ctx.sessions = sessions
    ctx.embed = embed
    ctx.qa = qa
    ctx.repair_cap = CAP
    ctx.serialize = m.shared.serialize_result
    ctx.jr = jr
    ctx.write_rows = write_rows
    m.SEED = SEED
    ctx.base_url = m.key_config("identity", temperature=0.0)["base_url"]
    ctx.qid_directory = {
        conv: sorted(q["meta"]["qid"] for q in qa if q["_sample_id"] == conv)
        for conv in {q["_sample_id"] for q in qa}
    }
    return ctx


def prior_no_output_audit() -> dict:
    result = {}
    for r in (1, 2):
        rd = QUICK / f"A3/rounds/r{r}"
        completed = quick.load(rd / "repair/completed.json")
        produced = {
            qid for memory in completed["new"] for qid in memory.get("target_qids", [])
        }
        by_qid: dict[str, list[dict]] = collections.defaultdict(list)
        for path in (rd / "repair/tasks").glob("*.json"):
            record = quick.load(path)
            by_qid[str(record["task"]["target"]["qid"])].append(record)
        location_by_qid = {}
        for path in (rd / "repair/locations").glob("*.json"):
            record = quick.load(path)
            location_by_qid[str(record.get("qid") or "")] = record
        rows = []
        for qid in completed["processed_targets"]:
            if qid in produced:
                outcome = "produced_scoped_memory"
            else:
                tasks = by_qid.get(qid, [])
                loc = location_by_qid.get(qid, {})
                if not loc.get("selected_session_ids"):
                    outcome = "locator_selected_no_session"
                elif not tasks:
                    outcome = "budget_exhausted_before_extraction"
                elif not any(t.get("memories") for t in tasks):
                    outcome = "extractor_no_memory"
                else:
                    outcome = "all_extractions_deduplicated"
            rows.append({"qid": qid, "outcome": outcome})
        result[f"r{r}"] = {
            "processed": len(rows),
            "counts": dict(collections.Counter(x["outcome"] for x in rows)),
            "targets": rows,
        }
    return result


def repair(ctx, targets: list[dict], memories: list[dict]) -> dict:
    from evolvemem.extractor import ExtractionConfig, MemoryExtractor
    from evolvemem.self_guided_targeting import build_session_catalog, locate_sessions
    from table4_qa300.components import summarize_usage

    d = OUT / "repair"
    done = d / "completed.json"
    if done.exists():
        return quick.load(done)
    session_map = {s[0]: s for s in ctx.sessions}
    global_by_content: dict[str, list[str]] = collections.defaultdict(list)
    per_qid_seen: set[tuple[str, str]] = set()
    for memory in memories:
        content = norm(memory.get("content"))
        if content:
            global_by_content[content].append(str(memory.get("memory_id") or ""))
            for qid in memory.get("target_qids") or []:
                per_qid_seen.add((str(qid), content))
    new, processed, outcomes = [], [], []

    def spent() -> int:
        return int(summarize_usage(d).get("attempts", 0))

    stopped = False
    for target in targets:
        if spent() >= CAP:
            stopped = True
            break
        qid = target["qid"]
        tid = quick.digest(target)
        loc_path = d / "locations" / f"{tid}.json"
        if loc_path.exists():
            loc = quick.load(loc_path)
        else:
            llm = ctx.api(d / "locator" / tid, min(3, CAP - spent()), 0.0)
            loc = locate_sessions(
                llm_call=llm, qid=qid, question=target["question"],
                session_catalog=build_session_catalog(memories, target["conversation_id"]),
                top_k=2,
            )
            if os.environ.get("E3_TRANSCRIPT_LOCATOR") == "1":
                # Frozen E3 component: preserve LLM top-2, then append two
                # unseen transcript-BM25 sessions using question-only ranking.
                import run_e2_offline_audit as e2
                sample_id = target["conversation_id"]
                documents = [
                    (str(sid), " ".join(e2.flatten_turns(turns)))
                    for sid, _date, turns in ctx.sessions
                    if str(sid).startswith(sample_id + "::")
                ]
                ranked = e2.bm25_rank(target["question"], documents)
                selected0 = list(loc.get("selected_session_ids") or [])[:2]
                supplement_count = int(os.environ.get("E3_TRANSCRIPT_SUPPLEMENTS", "2"))
                supplements = [sid for sid in ranked if sid not in selected0][:supplement_count]
                loc["selected_session_ids"] = selected0 + supplements
                loc["assignment_type"] = "llm_top2_plus_transcript_bm25_2"
                loc["transcript_bm25_ranked_session_ids"] = ranked
                loc["decisions"] = list(loc.get("decisions") or []) + [
                    {"session_id": sid, "confidence": 0.0,
                     "rationale": "frozen E3 question-only transcript BM25 supplement"}
                    for sid in supplements
                ]
            if not loc.get("raw_response"):
                raise RuntimeError(f"unresolved localization for {qid}")
            quick.save(loc_path, loc)
        selected = list(loc.get("selected_session_ids") or [])
        if any(not sid.startswith(target["conversation_id"] + "::") for sid in selected):
            raise RuntimeError(f"foreign localization for {qid}")
        extracted_n = added_n = duplicate_within_qid = 0
        clones = semantic_new = 0
        for sid in selected:
            if spent() >= CAP:
                stopped = True
                break
            key = quick.digest([tid, sid])
            task_path = d / "tasks" / f"{key}.json"
            if task_path.exists():
                record = quick.load(task_path)
            else:
                llm = ctx.api(d / "extraction" / key, min(3, CAP - spent()), 0.0)
                extractor = MemoryExtractor(llm, ExtractionConfig(
                    max_retries=3, llm_max_tokens=4096, llm_temperature=0.0,
                    min_restatement_words=3,
                ))
                _, date, turns = session_map[sid]
                value = extractor.extract_targeted_evidence(
                    turns, sid, date,
                    targets=[{"qid": qid, "question": target["question"], "evidence_ids": []}],
                )
                record = {
                    "task": {"target": target, "session_id": sid},
                    "success": value.success, "error": value.error,
                    "memories": value.memories,
                }
                quick.save(task_path, record)
            for memory in record.get("memories") or []:
                extracted_n += 1
                if memory.get("session_id") != sid:
                    raise RuntimeError(f"source session mismatch for {qid}")
                content = norm(memory.get("content"))
                if not content or (qid, content) in per_qid_seen:
                    duplicate_within_qid += 1
                    continue
                existing_ids = list(global_by_content.get(content, []))
                item = dict(memory)
                item.update({
                    "target_qids": [qid],
                    "repair_origin_target_qids": [qid],
                    "coevo_scope": "per_question",
                    "delivery_clone_of_existing": bool(existing_ids),
                    "semantic_duplicate_memory_ids": existing_ids,
                })
                new.append(item)
                per_qid_seen.add((qid, content))
                if existing_ids:
                    clones += 1
                else:
                    semantic_new += 1
                    global_by_content[content].append("")
                added_n += 1
        if not selected:
            outcome = "locator_selected_no_session"
        elif added_n:
            outcome = "produced_scoped_memory"
        elif extracted_n:
            outcome = "all_extractions_duplicate_within_qid"
        else:
            outcome = "extractor_no_memory"
        outcomes.append({
            "qid": qid, "selected_sessions": selected, "extracted": extracted_n,
            "added": added_n, "delivery_clones": clones,
            "semantic_new": semantic_new, "duplicates_within_qid": duplicate_within_qid,
            "outcome": outcome,
        })
        processed.append(qid)
        print(f"staged repair {len(processed)}/{len(targets)}, calls={spent()}/{CAP}", flush=True)
        if stopped:
            break
    new = quick.assign_memory_ids(new, "staged-a1r2")
    result = {
        "new": new, "processed_targets": processed, "target_count": len(targets),
        "attempts": spent(), "cap": CAP, "budget_exhausted": stopped,
        "scope": "per_question", "deduplication": "per_qid",
        "outcomes": outcomes, "outcome_counts": dict(collections.Counter(x["outcome"] for x in outcomes)),
        "delivery_clone_count": sum(bool(x.get("delivery_clone_of_existing")) for x in new),
        "semantic_new_count": sum(not bool(x.get("delivery_clone_of_existing")) for x in new),
        "usage": summarize_usage(d),
    }
    if result["attempts"] > CAP:
        raise RuntimeError("repair cap exceeded")
    quick.save(done, result)
    return result


def bootstrap(before: list[dict], after: list[dict], draws: int = 10_000) -> dict:
    left = {x["qid"]: float(x["f1"]) for x in before}
    diffs = [float(x["f1"]) - left[x["qid"]] for x in after]
    rng = random.Random(SEED)
    values = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(draws))
    return {
        "draws": draws, "mean": statistics.fmean(diffs),
        "ci95": [values[int(.025 * draws)], values[int(.975 * draws)]],
    }


def analyze(qa: list[dict], before: list[dict], memories: list[dict], repaired: dict) -> dict:
    from table4_qa300.components import summarize_usage
    after = quick.rows(OUT / "rounds/r0/eval_after_M.jsonl")
    qmap = {q["meta"]["qid"]: q for q in qa}
    routed = set(repaired["processed_targets"])
    target_ids: dict[str, set[str]] = collections.defaultdict(set)
    for memory in repaired["new"]:
        for qid in memory.get("target_qids") or []:
            target_ids[qid].add(str(memory["memory_id"]))
    audits = []
    for row in after:
        final_ids = {str(x.get("memory_id")) for x in row["trajectory"]["retrieval"]["final_retrieved"]}
        expected = target_ids.get(row["qid"], set())
        audits.append({
            "qid": row["qid"], "injected_ids": sorted(expected),
            "final_context_intersection": sorted(expected & final_ids),
            "missing_from_final_context": sorted(expected - final_ids),
            "delivery_ok": expected <= final_ids,
            "fresh_or_inherited": (row.get("table4_lineage") or {}).get("type"),
        })
    quick.write_rows(OUT / "rounds/r0/injection_context_audit.jsonl", audits)
    before_by = {x["qid"]: x for x in before}
    non_target_changes = []
    for row in after:
        old = before_by[row["qid"]]
        if row["qid"] not in target_ids and (
            row["prediction"] != old["prediction"] or float(row["f1"]) != float(old["f1"])
            or (row.get("table4_lineage") or {}).get("type") != "inherited"
        ):
            non_target_changes.append(row["qid"])
    before_fail = [x for x in before if int(x["category"]) != 5 and float(x["f1"]) == 0]
    after_fail = [x for x in after if int(x["category"]) != 5 and float(x["f1"]) == 0]
    before_classes = collections.Counter(quick.classify(x, qmap[x["qid"]], memories) for x in before_fail)
    final_memories = memories + repaired["new"]
    after_classes = collections.Counter(quick.classify(x, qmap[x["qid"]], final_memories) for x in after_fail)
    quick.write_rows(OUT / "rounds/r0/failure_classifications_after.jsonl", [
        {"qid": x["qid"], "failure_class": quick.classify(x, qmap[x["qid"]], final_memories)}
        for x in after_fail
    ])
    deltas = [float(x["f1"]) - float(before_by[x["qid"]]["f1"]) for x in after]
    delivery_targets = [x for x in audits if x["injected_ids"]]
    gain = statistics.fmean(deltas)
    a_before = before_classes.get("a_evidence_not_in_library", 0)
    a_after = after_classes.get("a_evidence_not_in_library", 0)
    delivery_rate = statistics.fmean(float(x["delivery_ok"]) for x in delivery_targets) if delivery_targets else 0.0
    report = {
        "status": "completed", "seed": SEED, "model": MODEL,
        "control_f1": quick.score(before), "treatment_f1": quick.score(after),
        "gain": gain, "bootstrap": bootstrap(before, after),
        "improved": sum(d > 0 for d in deltas), "harmed": sum(d < 0 for d in deltas),
        "unchanged": sum(d == 0 for d in deltas),
        "fresh": sum((x.get("table4_lineage") or {}).get("type") == "fresh" for x in after),
        "inherited": sum((x.get("table4_lineage") or {}).get("type") == "inherited" for x in after),
        "routed_target_count": len(routed), "produced_target_count": len(target_ids),
        "failure_classes_before": dict(before_classes),
        "failure_classes_after": dict(after_classes),
        "class_a_before": a_before, "class_a_after": a_after,
        "delivery_target_count": len(delivery_targets), "delivery_rate": delivery_rate,
        "delivery_misses": [x["qid"] for x in delivery_targets if not x["delivery_ok"]],
        "non_target_changes": non_target_changes,
        "repair": {k: v for k, v in repaired.items() if k != "new"},
        "usage": summarize_usage(OUT),
    }
    conditions = {
        "gain_at_least_3pp": gain >= .03,
        "class_a_decreased": a_after < a_before,
        "delivery_100_percent": delivery_rate == 1.0 and bool(delivery_targets),
        "non_targets_unchanged": not non_target_changes,
    }
    report["conditions"] = conditions
    report["decision"] = (
        "supports_staged_coupling" if all(conditions.values())
        else "suggestive" if gain >= .01 and conditions["delivery_100_percent"]
        else "no_staged_support" if conditions["delivery_100_percent"]
        else "invalid_delivery_failure"
    )
    quick.save(OUT / "REPORT.json", report)
    b = report["bootstrap"]["ci95"]
    lines = [
        "# Staged A1-R2 + routed M-step quick screen", "",
        f"Result: **{report['decision']}**. F1 {report['control_f1']*100:.3f} → "
        f"{report['treatment_f1']*100:.3f} (**{gain*100:+.3f}pp**; paired bootstrap "
        f"95% CI [{b[0]*100:+.3f}, {b[1]*100:+.3f}]).", "",
        "| Metric | Value |", "|---|---:|",
        f"| Routed class-(a) targets | {len(routed)} |",
        f"| Processed / produced targets | {len(repaired['processed_targets'])} / {len(target_ids)} |",
        f"| New scoped rows: semantic / delivery clone | {repaired['semantic_new_count']} / {repaired['delivery_clone_count']} |",
        f"| Improved / harmed / unchanged questions | {report['improved']} / {report['harmed']} / {report['unchanged']} |",
        f"| Fresh / inherited answers | {report['fresh']} / {report['inherited']} |",
        f"| Scoped delivery | {len(delivery_targets)-len(report['delivery_misses'])}/{len(delivery_targets)} ({delivery_rate*100:.1f}%) |",
        f"| Residual class-(a) | {a_before} → {a_after} |",
        f"| Provider attempts / input tokens | {report['usage'].get('attempts',0)} / {report['usage'].get('input_tokens',0):,} |",
        "", "## Frozen decision conditions", "",
    ]
    lines.extend(f"- {name}: **{'PASS' if value else 'FAIL'}**" for name, value in conditions.items())
    lines += ["", "## Repair output audit", "", "| Outcome | Count |", "|---|---:|"]
    for key, value in sorted(repaired["outcome_counts"].items()):
        lines.append(f"| {key} | {value} |")
    lines += ["", "The single replicate is a screening result, not paper evidence."]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    return report


def prepare() -> None:
    required = [
        SOURCE / "eval.jsonl", SOURCE / "theta.json", SOURCE / "memory_snapshot.json",
        QUICK / "A1/rounds/r3/eval.jsonl", PREREG, CONFIG, Path(__file__).resolve(),
        SUBSET / "locomo_qa.json", SUBSET / "locomo_sessions.json",
        ROOT / "evolvemem/evolution.py", ROOT / "tests/test_scoped_delivery.py",
    ]
    if any(not path.exists() for path in required):
        raise RuntimeError("missing frozen prerequisite")
    r2, r3 = quick.rows(SOURCE / "eval.jsonl"), quick.rows(QUICK / "A1/rounds/r3/eval.jsonl")
    answer_state = lambda values: [
        (x["qid"], x["prediction"], float(x["f1"])) for x in values
    ]
    if answer_state(r2) != answer_state(r3):
        raise RuntimeError("A1 R2 and committed R3 answer/F1 states differ")
    if quick.load(SOURCE / "theta.json") != quick.load(QUICK / "A1/rounds/r3/theta.json"):
        raise RuntimeError("A1 R2 and committed R3 theta differ")
    if quick.load(SOURCE / "memory_snapshot.json") != quick.load(QUICK / "A1/rounds/r3/memory_snapshot.json"):
        raise RuntimeError("A1 R2 and committed R3 memory snapshots differ")
    manifest = {
        "version": "staged_a1r2_m_v1", "seed": SEED, "model": MODEL,
        "source_f1": quick.score(r2), "source_memory_count": len(quick.load(SOURCE / "memory_snapshot.json")),
        "files": {str(path.relative_to(ROOT)): quick.sha256(path) for path in required},
    }
    quick.save(OUT / "freeze_manifest.json", manifest)
    quick.save(OUT / "prior_no_output_audit.json", prior_no_output_audit())


def run() -> None:
    import fcntl
    from sentence_transformers import SentenceTransformer
    import run_frozen_memory_mechanism_ablation as m

    manifest = quick.load(OUT / "freeze_manifest.json")
    for rel, expected in manifest["files"].items():
        if quick.sha256(ROOT / rel) != expected:
            raise RuntimeError("freeze mismatch: " + rel)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        qa = quick.load(SUBSET / "locomo_qa.json")
        sessions = quick.load(SUBSET / "locomo_sessions.json")
        memories = quick.load(SOURCE / "memory_snapshot.json")
        before = quick.rows(SOURCE / "eval.jsonl")
        theta = quick.load(SOURCE / "theta.json")
        if len(qa) != 300 or len(before) != 300 or len(memories) != 5598:
            raise RuntimeError("frozen population mismatch")
        qmap = {q["meta"]["qid"]: q for q in qa}
        routing = []
        targets = []
        for row in before:
            if int(row["category"]) == 5 or float(row["f1"]) != 0:
                continue
            failure_class = quick.classify(row, qmap[row["qid"]], memories)
            route = "memory_step" if failure_class == "a_evidence_not_in_library" else "theta_only"
            routing.append({"qid": row["qid"], "failure_class": failure_class, "route": route})
            if route == "memory_step":
                q = qmap[row["qid"]]
                targets.append({"qid": row["qid"], "question": q["question"], "conversation_id": q["_sample_id"]})
        quick.write_rows(OUT / "failure_routing.jsonl", routing)
        quick.save(OUT / "repair_targets.json", targets)
        embed = SentenceTransformer(str(m.EMBED), device="cpu")
        witness = embed.encode(["witness", "witness"], normalize_embeddings=True)
        if abs(float((witness[0] * witness[1]).sum()) - 1) > 1e-5:
            raise RuntimeError("embedding witness failed")
        ctx = context(OUT, embed, qa, sessions, memories)
        repaired = repair(ctx, targets, memories)
        after_memories = memories + repaired["new"]
        rows_after = quick.eval_phase(
            ctx, "rounds/r0/eval_after_M", after_memories, qa, theta, before,
        )
        quick.write_rows(OUT / "rounds/r0/eval_after_M.jsonl", rows_after)
        quick.save(OUT / "rounds/r0/memory_snapshot.json", after_memories)
        (OUT / "rounds/r0/memory_snapshot_hash.txt").write_text(quick.digest(after_memories) + "\n")
        analyze(qa, before, memories, repaired)
        quick.save(OUT / "completed.json", {"status": "completed", "time": time.time()})


def package() -> dict:
    if not (OUT / "completed.json").exists():
        raise RuntimeError("experiment incomplete")
    files = [p for p in OUT.rglob("*") if p.is_file() and p.name != "bundle_verification.json"]
    files += [
        PREREG, CONFIG, Path(__file__).resolve(), ROOT / "tests/test_scoped_delivery.py",
        ROOT / "evolvemem/evolution.py", ROOT / "evolvemem/extractor.py",
        ROOT / "evolvemem/multi_retriever.py", ROOT / "evolvemem/layer_metrics.py",
        ROOT / "evolvemem/self_guided_targeting.py", ROOT / "scripts/table4_qa300/evaluate.py",
        ROOT / "scripts/run_table4_qa300.py", ROOT / "scripts/table4_qa300/components.py",
        ROOT / "scripts/run_frozen_memory_mechanism_ablation.py", ROOT / "scripts/frozen_intent_plan.py",
        ROOT / "scripts/cookbook_membench/api.py", SOURCE / "eval.jsonl", SOURCE / "theta.json",
        SOURCE / "memory_snapshot.json", QUICK / "A1/rounds/r3/eval.jsonl",
        SUBSET / "locomo_qa.json", SUBSET / "locomo_sessions.json",
    ]
    for r in (1, 2):
        rd = QUICK / f"A3/rounds/r{r}/repair"
        files += list((rd / "tasks").glob("*.json")) + list((rd / "locations").glob("*.json"))
        files += [rd / "completed.json"]
    files = sorted(set(files))
    records = {str(path.relative_to(ROOT)): quick.sha256(path) for path in files}
    destination = ROOT / "artifacts/experiment_bundles/coevo_qa300_staged_a1r2_m_20260912_ALL_DATA.tar.xz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination, "w:xz", preset=6) as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        payload = json.dumps(records, sort_keys=True, indent=2).encode()
        info = tarfile.TarInfo("FILE_MANIFEST.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    with tarfile.open(destination, "r:xz") as archive:
        for rel, expected in records.items():
            stream = archive.extractfile(rel)
            if stream is None or hashlib.sha256(stream.read()).hexdigest() != expected:
                raise RuntimeError("bundle verification failed: " + rel)
    result = {
        "archive": str(destination), "bytes": destination.stat().st_size,
        "sha256": quick.sha256(destination), "verified_files": len(records),
        "lossless": True, "credentials_included": False,
        "within_100MB": destination.stat().st_size <= 100_000_000,
    }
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
