#!/usr/bin/env python3
"""Three-transition, single-replicate A1/A3 quick co-evolution screen."""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import io
import json
import os
import random
import statistics
import sys
import tarfile
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
OUT = ROOT / "experiments/coevo_qa300/quick_a1_a3_3round_20260912"
SHARED = ROOT / "experiments/coevo_qa300/quick_r0_minimal_20260912"
SUBSET = ROOT / "refine-logs/subset_ablation_20260910_v3"
M0_PATH = ROOT / "refine-logs/repair_strategy_step0_v2_20260907/inputs/M0.json"
SEED = 20260910
MODEL = "qwen3.6-flash"
THRESHOLD = 0.003
REPAIR_CAP = 150


def load(path: Path):
    return json.loads(path.read_text())


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def write_rows(path: Path, values: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(v, ensure_ascii=False, default=str) + "\n" for v in values))
    os.replace(tmp, path)


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def qaresult(row: dict):
    from evolvemem.diagnosis import QAResult
    t = row.get("trajectory") or {}
    retrieved = ((t.get("retrieval") or {}).get("final_retrieved") or [])
    return QAResult(
        question=row["question"], prediction=row["prediction"],
        reference=row["reference"], f1=float(row["f1"]),
        category=int(row["category"]), qid=str(row["qid"]),
        qtype=str(row.get("qtype") or ""), metrics=dict(row.get("metrics") or {}),
        subcategory=tuple(row.get("subcategory") or ()),
        retrieved_count=len(retrieved),
        retrieved_sources=[str(x.get("source") or "") for x in retrieved],
        retrieved_memory_ids=[str(x.get("memory_id")) for x in retrieved],
        retrieved_ids_sha256=str(row.get("retrieved_ids_sha256") or ""),
        context_sha256=str(row.get("context_sha256") or ""), trajectory=t,
    )


def score(values: list[dict]) -> float:
    return statistics.fmean(float(v["f1"]) for v in values)


def categories(values: list[dict]) -> dict:
    return {
        str(c): {"n": sum(int(v["category"]) == c for v in values),
                 "f1": statistics.fmean(float(v["f1"]) for v in values if int(v["category"]) == c)}
        for c in sorted({int(v["category"]) for v in values})
    }


def assign_memory_ids(memories: list[dict], prefix: str) -> list[dict]:
    result = []
    for i, memory in enumerate(memories):
        m = dict(memory)
        m.setdefault("memory_id", prefix + "-" + digest([m.get("session_id"), m.get("content"), i])[:20])
        result.append(m)
    return result


def guard(candidate_score: float, incumbent_score: float | None, candidate: dict, incumbent: dict) -> tuple[dict, dict]:
    if incumbent_score is None:
        return copy.deepcopy(candidate), {"decision": "baseline", "candidate_f1": candidate_score, "incumbent_f1": None, "delta": 0.0}
    delta = candidate_score - incumbent_score
    if delta > THRESHOLD:
        decision = "apply"
        committed = candidate
    elif delta > 0:
        decision = "soft_apply"
        committed = candidate
    else:
        decision = "revert"
        committed = incumbent
    return copy.deepcopy(committed), {
        "decision": decision, "candidate_f1": candidate_score,
        "incumbent_f1": incumbent_score, "delta": delta,
        "acceptance_threshold": THRESHOLD,
    }


def proposed_theta(diagnostics, report, theta: dict) -> tuple[dict, dict]:
    proposal = diagnostics.suggest_config_update(
        report, theta, benchmark="locomo", max_changes=2,
    )
    delta = {key: [theta.get(key), value] for key, value in proposal.items() if theta.get(key) != value}
    return proposal, delta


def eligible_targets(qa: list[dict], eval_rows: list[dict]) -> list[dict]:
    by_qid = {v["qid"]: float(v["f1"]) for v in eval_rows}
    return [
        {"qid": q["meta"]["qid"], "question": q["question"], "conversation_id": q["_sample_id"]}
        for q in qa if int(q.get("category", 0)) != 5 and by_qid[q["meta"]["qid"]] == 0.0
    ]


def scoped_repair(ctx, round_dir: Path, targets: list[dict], memories: list[dict]) -> dict:
    from evolvemem.extractor import ExtractionConfig, MemoryExtractor
    from evolvemem.self_guided_targeting import build_session_catalog, locate_sessions
    from table4_qa300.components import summarize_usage

    d = round_dir / "repair"
    done = d / "completed.json"
    if done.exists():
        return load(done)
    session_map = {s[0]: s for s in ctx.sessions}
    existing = {" ".join(str(m.get("content", "")).lower().split()) for m in memories}
    new, processed, task_count = [], [], 0
    random.Random(SEED + int(round_dir.name[1:])).shuffle(targets)

    def spent():
        return int(summarize_usage(d).get("attempts", 0))

    stopped = False
    for target in targets:
        if spent() >= REPAIR_CAP:
            stopped = True
            break
        tid = digest(target)
        loc_path = d / "locations" / (tid + ".json")
        if loc_path.exists():
            selected = load(loc_path)["selected_session_ids"]
        else:
            catalog = build_session_catalog(memories, target["conversation_id"])
            llm = ctx.api(d / "locator" / tid, min(3, REPAIR_CAP - spent()), 0.0)
            loc = locate_sessions(
                llm_call=llm, qid=target["qid"], question=target["question"],
                session_catalog=catalog, top_k=2,
            )
            if not loc.get("raw_response"):
                raise RuntimeError("unresolved localization")
            selected = loc["selected_session_ids"]
            if any(not sid.startswith(target["conversation_id"] + "::") for sid in selected):
                raise RuntimeError("foreign localization")
            save(loc_path, loc)
        for sid in selected:
            if spent() >= REPAIR_CAP:
                stopped = True
                break
            key = digest([tid, sid])
            record = d / "tasks" / (key + ".json")
            if record.exists():
                result = load(record)
            else:
                llm = ctx.api(d / "extraction" / key, min(3, REPAIR_CAP - spent()), 0.0)
                extractor = MemoryExtractor(llm, ExtractionConfig(
                    max_retries=3, llm_max_tokens=4096, llm_temperature=0.0,
                    min_restatement_words=3,
                ))
                _, date, turns = session_map[sid]
                value = extractor.extract_targeted_evidence(
                    turns, sid, date,
                    targets=[{"qid": target["qid"], "question": target["question"], "evidence_ids": []}],
                )
                result = {"task": {"target": target, "session_id": sid},
                          "success": value.success, "error": value.error, "memories": value.memories}
                save(record, result)
            task_count += 1
            for memory in result["memories"]:
                if memory.get("session_id") != sid:
                    raise RuntimeError("source session mismatch")
                content = " ".join(str(memory.get("content", "")).lower().split())
                if content and content not in existing:
                    existing.add(content)
                    m = dict(memory)
                    m["target_qids"] = [target["qid"]]
                    m["repair_origin_target_qids"] = [target["qid"]]
                    m["coevo_scope"] = "per_question"
                    new.append(m)
        processed.append(target["qid"])
        print(f"A3 {round_dir.name}: repair {len(processed)}/{len(targets)} targets, calls={spent()}/{REPAIR_CAP}", flush=True)
        if stopped:
            break
    new = assign_memory_ids(new, "a3-" + round_dir.name)
    result = {"new": new, "processed_targets": processed, "target_count": len(targets),
              "task_count": task_count, "attempts": spent(), "cap": REPAIR_CAP,
              "budget_exhausted": stopped, "scope": "per_question",
              "usage": summarize_usage(d)}
    if result["attempts"] > REPAIR_CAP:
        raise RuntimeError("repair cap exceeded")
    save(done, result)
    return result


def eval_phase(ctx, label: str, memories: list[dict], qa: list[dict], theta: dict, baseline: list[dict] | None) -> list[dict]:
    from table4_qa300.evaluate import evaluate
    from frozen_intent_plan import FrozenIntentEngine
    ctx.cfg = theta
    ctx.cfg_id = ctx.m.shared.config_key(theta)
    # One frozen intent plan per qid and theta. In particular, the post-M
    # evaluation must reuse the candidate evaluation's plans so memory is the
    # only changed input dimension.
    if theta.get("enable_intent_planning") and FrozenIntentEngine.plan_config != theta:
        ctx.plans(qa, label + "/intent_planning")
    return evaluate(ctx, label, memories, qa, baseline=baseline)


def context_with_runtime(out: Path, embed, qa: list[dict], sessions: list, memories: list[dict]):
    import run_frozen_memory_mechanism_ablation as m
    from run_table4_qa300 import Context, jr, write_rows as table_write_rows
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
    ctx.repair_cap = REPAIR_CAP
    ctx.serialize = m.shared.serialize_result
    ctx.jr = jr
    ctx.write_rows = table_write_rows
    m.SEED = SEED
    ctx.base_url = m.key_config("identity", temperature=0.0)["base_url"]
    ctx.qid_directory = {conv: sorted(q["meta"]["qid"] for q in qa if q["_sample_id"] == conv)
                         for conv in {q["_sample_id"] for q in qa}}
    return ctx


def native_coverage(ctx, round_dir: Path, report, sessions: list, memories: list[dict]) -> list[dict]:
    from evolvemem.benchmarks import LoCoMoAdapter
    from evolvemem.evolution import EvolutionConfig, EvolutionEngine
    if len(report.missing_keywords) <= 5:
        save(round_dir / "native_coverage.json", {"triggered": False, "missing_keywords": report.missing_keywords, "new": []})
        return []
    llm = ctx.api(round_dir / "native_coverage" / "requests", 1000, 0.1)
    engine = EvolutionEngine(llm, ctx.embed, EvolutionConfig(max_rounds=1, stage0_tracking=False), LoCoMoAdapter())
    new = engine._targeted_extraction(sessions, memories, report.missing_keywords[:10])
    new = assign_memory_ids(new, "a1-" + round_dir.name)
    save(round_dir / "native_coverage.json", {"triggered": True, "missing_keywords": report.missing_keywords,
                                               "selected_keywords": report.missing_keywords[:10], "new": new})
    return new


def arm_run(arm: str, shared_rows: list[dict], qa: list[dict], sessions: list, m0: list[dict], embed) -> None:
    from evolvemem.diagnosis import MemoryDiagnostics
    from evolvemem.evolution import weak_initial_config
    from evolvemem.meta_analysis import MetaEvolutionAnalyzer
    from table4_qa300.components import summarize_usage

    arm_dir = OUT / arm
    ctx = context_with_runtime(arm_dir, embed, qa, sessions, m0)
    theta = asdict(weak_initial_config())
    incumbent_theta = copy.deepcopy(theta)
    incumbent_score = None
    memories = copy.deepcopy(m0)
    current_rows = copy.deepcopy(shared_rows)
    attempt_history = []
    trajectory = []

    for r in range(4):
        rd = arm_dir / "rounds" / f"r{r}"
        rd.mkdir(parents=True, exist_ok=True)
        candidate_rows = current_rows if r == 0 else eval_phase(ctx, f"rounds/r{r}/candidate_eval", memories, qa, theta, None)
        candidate_score = score(candidate_rows)
        committed_theta, guard_record = guard(candidate_score, incumbent_score, theta, incumbent_theta)
        guard_record.update({"candidate_theta": theta, "committed_theta": committed_theta})
        save(rd / "guard.json", guard_record)

        # A reverted candidate must not leak into either repair or diagnosis.
        if r > 0 and guard_record["decision"] == "revert":
            # Compare against the last committed state first. If neither its
            # theta nor memory-program input changed, every row is inherited;
            # otherwise the evaluator refreshes only changed signatures.
            committed_rows = eval_phase(
                ctx, f"rounds/r{r}/revert_eval", memories, qa,
                committed_theta, current_rows,
            )
        else:
            committed_rows = candidate_rows
        committed_score = score(committed_rows)
        write_rows(rd / "eval_candidate.jsonl", candidate_rows)

        if r == 3:
            write_rows(rd / "eval.jsonl", committed_rows)
            save(rd / "theta.json", committed_theta)
            save(rd / "summary.json", {"round": r, "f1": committed_score, "candidate_f1": candidate_score,
                                         "categories": categories(committed_rows), "memory_count": len(memories),
                                         "guard": guard_record})
            save(rd / "memory_snapshot.json", memories)
            (rd / "memory_snapshot_hash.txt").write_text(digest(memories) + "\n")
            trajectory.append(load(rd / "summary.json"))
            break

        if arm == "A3":
            targets = eligible_targets(qa, committed_rows)
            save(rd / "repair_targets.json", targets)
            ctx.m0 = memories
            repaired = scoped_repair(ctx, rd, targets, memories)
            new_memories = repaired["new"]
            memories = memories + new_memories
            post_rows = eval_phase(ctx, f"rounds/r{r}/eval_after_M", memories, qa, committed_theta, committed_rows)
            write_rows(rd / "eval_after_M.jsonl", post_rows)
            new_ids = {str(m["memory_id"]) for m in new_memories}
            audit = []
            for row in post_rows:
                retrieved = {str(m.get("memory_id")) for m in row["trajectory"]["retrieval"]["final_retrieved"]}
                target_injected = {str(m["memory_id"]) for m in new_memories if row["qid"] in (m.get("target_qids") or [])}
                audit.append({"qid": row["qid"], "injected_ids": sorted(target_injected),
                              "final_context_intersection": sorted(target_injected & retrieved),
                              "any_new_memory_in_context": bool(new_ids & retrieved),
                              "fresh_or_inherited": row.get("table4_lineage", {}).get("type")})
            write_rows(rd / "injection_context_audit.jsonl", audit)
            diagnosis_rows = post_rows
        else:
            repaired = None
            diagnosis_rows = committed_rows

        diag_llm = ctx.api(rd / "diagnosis" / "requests", 10, 0.0)
        diagnostics = MemoryDiagnostics(diag_llm)
        report = diagnostics.diagnose([qaresult(v) for v in diagnosis_rows], memories,
                                      benchmark_name="locomo", current_config=committed_theta,
                                      attempt_history=attempt_history)
        save(rd / "diagnosis.json", asdict(report))
        proposal, delta_theta = proposed_theta(diagnostics, report, committed_theta)
        save(rd / "delta_theta.json", {"delta": delta_theta, "proposed_theta": proposal,
                                        "diagnosis_failure_categories": report.category_weaknesses})
        # Preserve the original meta-diagnosis call; elitist EvolveMem ignores its parameter overrides.
        meta_llm = ctx.api(rd / "meta_diagnosis" / "requests", 10, 0.0)
        meta = MetaEvolutionAnalyzer(meta_llm).analyze(
            benchmark="locomo", primary_metric="f1",
            round_history=[{"round": x["round"], "primary": x["f1"], "config": x.get("theta", {}),
                            "all_metrics": {}, "subcategory_scores": {}, "improvements": []} for x in trajectory]
                          + [{"round": r, "primary": score(diagnosis_rows), "config": committed_theta,
                              "all_metrics": {}, "subcategory_scores": {}, "improvements": []}],
            current_qa_failures=[{"question": x["question"], "prediction": x["prediction"],
                                  "reference": x["reference"], "category": x["category"], "qtype": x.get("qtype", "")}
                                 for x in sorted(diagnosis_rows, key=lambda x: x["f1"])[:12]],
            current_config=committed_theta,
        )
        save(rd / "meta_diagnosis.json", asdict(meta))

        if arm == "A1":
            new_native = native_coverage(ctx, rd, report, sessions, memories)
            memories = memories + new_native

        baseline_rows = diagnosis_rows
        incumbent_score = score(baseline_rows)
        incumbent_theta = copy.deepcopy(committed_theta)
        attempt_history.append({"round": r, "diff": delta_theta,
                                "f1_before": guard_record["incumbent_f1"], "f1_after": candidate_score,
                                "delta": guard_record["delta"], "accepted": guard_record["decision"] != "revert"})
        theta = proposal
        current_rows = baseline_rows
        write_rows(rd / "eval.jsonl", diagnosis_rows)
        save(rd / "theta.json", committed_theta)
        save(rd / "theta_proposed_next.json", proposal)
        save(rd / "summary.json", {"round": r, "f1": score(diagnosis_rows),
                                     "pre_memory_f1": committed_score, "candidate_f1": candidate_score,
                                     "categories": categories(diagnosis_rows), "memory_count": len(memories),
                                     "new_memory_count": len(repaired["new"]) if repaired else len(new_native),
                                     "guard": guard_record, "theta": committed_theta,
                                     "fresh": sum(v.get("table4_lineage", {}).get("type") == "fresh" for v in diagnosis_rows),
                                     "inherited": sum(v.get("table4_lineage", {}).get("type") == "inherited" for v in diagnosis_rows)})
        save(rd / "memory_snapshot.json", memories)
        (rd / "memory_snapshot_hash.txt").write_text(digest(memories) + "\n")
        trajectory.append(load(rd / "summary.json"))
        save(arm_dir / "progress.json", {"completed_through": r, "trajectory": trajectory,
                                          "usage": summarize_usage(arm_dir)})

    save(arm_dir / "completed.json", {"status": "completed", "trajectory": trajectory,
                                       "usage": summarize_usage(arm_dir)})


def token_coverage(reference, content) -> float:
    from evolvemem.layer_metrics import normalized_tokens
    ts = normalized_tokens(reference)
    present = set(normalized_tokens(content))
    return sum(t in present for t in ts) / len(ts) if ts else 0.0


def classify(row: dict, q: dict, memories: list[dict]) -> str:
    from evolvemem.layer_metrics import evidence_session_ids
    sessions = evidence_session_ids(((q.get("meta") or {}).get("extras") or {}).get("evidence") or [], q["_sample_id"])
    if not sessions:
        return "d_other_or_annotation"
    bearing = [m for m in memories if m.get("session_id") in sessions and token_coverage(row["reference"], m.get("content", "")) >= 0.75]
    if not bearing:
        return "a_evidence_not_in_library"
    keys = {(m.get("session_id"), m.get("content")) for m in bearing}
    retrieved = row["trajectory"]["retrieval"]["final_retrieved"]
    return "c_evidence_retrieved_answer_wrong" if any((m.get("session_id"), m.get("content")) in keys for m in retrieved) else "b_evidence_in_library_not_retrieved"


def analyze(qa: list[dict], shared_rows: list[dict]) -> dict:
    from table4_qa300.components import summarize_usage
    qmap = {q["meta"]["qid"]: q for q in qa}
    f0 = {r["qid"] for r in shared_rows if float(r["f1"]) == 0}
    s0 = {r["qid"] for r in shared_rows} - f0
    r0_eligible = [r for r in shared_rows if int(r["category"]) != 5 and float(r["f1"]) == 0]
    m0 = load(M0_PATH)
    r0_classes = collections.Counter(classify(r, qmap[r["qid"]], m0) for r in r0_eligible)
    report = {"seed": SEED, "shared_R0_f1": score(shared_rows), "F0_n": len(f0), "S0_n": len(s0),
              "R0_eligible_failure_n": len(r0_eligible), "R0_failure_classes": dict(r0_classes), "arms": {}}
    for arm in ("A1", "A3"):
        summaries = [load(OUT / arm / "rounds" / f"r{r}" / "summary.json") for r in range(4)]
        final_rows = rows(OUT / arm / "rounds/r3/eval.jsonl")
        final_mem = load(OUT / arm / "rounds/r3/memory_snapshot.json")
        eligible = [r for r in final_rows if int(r["category"]) != 5 and float(r["f1"]) == 0]
        classes = collections.Counter(classify(r, qmap[r["qid"]], final_mem) for r in eligible)
        transition_curve = [score(shared_rows)] + [
            float(summaries[r]["pre_memory_f1"] if r < 3 else summaries[r]["f1"])
            for r in range(1, 4)
        ]
        injection = []
        if arm == "A3":
            for r in range(3):
                audit_rows = rows(OUT / arm / "rounds" / f"r{r}" / "injection_context_audit.jsonl")
                targeted = [x for x in audit_rows if x["injected_ids"]]
                hit = [x for x in targeted if x["final_context_intersection"]]
                repair = load(OUT / arm / "rounds" / f"r{r}" / "repair/completed.json")
                injection.append({"round": r, "eligible": repair["target_count"],
                                  "processed": len(repair["processed_targets"]), "attempts": repair["attempts"],
                                  "new_memories": len(repair["new"]), "targets_with_new_memory": len(targeted),
                                  "targets_retrieving_new_memory": len(hit),
                                  "retrieval_rate": len(hit) / len(targeted) if targeted else None})
        report["arms"][arm] = {
            "rounds": summaries, "R3_f1": score(final_rows), "R3_categories": categories(final_rows),
            "transition_curve": transition_curve,
            "F0_gain": statistics.fmean(float(r["f1"]) - float(next(x["f1"] for x in shared_rows if x["qid"] == r["qid"])) for r in final_rows if r["qid"] in f0),
            "S0_gain": statistics.fmean(float(r["f1"]) - float(next(x["f1"] for x in shared_rows if x["qid"] == r["qid"])) for r in final_rows if r["qid"] in s0),
            "eligible_failure_n": len(eligible), "failure_classes": dict(classes),
            "valid_usage": summarize_usage(OUT / arm), "injection_context": injection,
        }
        write_rows(OUT / arm / "rounds/r3/failure_classifications.jsonl",
                   [{"qid": r["qid"], "failure_class": classify(r, qmap[r["qid"]], final_mem)} for r in eligible])
    delta = report["arms"]["A3"]["R3_f1"] - report["arms"]["A1"]["R3_f1"]
    report["A3_minus_A1_R3"] = delta
    report["A3_minus_A1_S0"] = report["arms"]["A3"]["S0_gain"] - report["arms"]["A1"]["S0_gain"]
    report["excluded_invalid_usage"] = summarize_usage(OUT / "excluded_invalid_replanned_intent")
    report["decision"] = "pass_full_experiment" if delta > .02 else "gray_add_replicate" if delta >= .01 else "interference" if delta < -.02 else "no_quick_pass"
    save(OUT / "REPORT.json", report)
    integrity = {
        "status": "PASS",
        "shared_initial_memory_sha256": sha256(M0_PATH),
        "shared_initial_theta_sha256": load(SHARED / "freeze_manifest.json")["theta0_sha256"],
        "row_counts": {arm: [len(rows(OUT / arm / "rounds" / f"r{r}" / "eval.jsonl")) for r in range(4)] for arm in ("A1", "A3")},
        "unique_qid_counts": {arm: [len({x["qid"] for x in rows(OUT / arm / "rounds" / f"r{r}" / "eval.jsonl")}) for r in range(4)] for arm in ("A1", "A3")},
        "valid_unresolved_provider_attempts": {arm: report["arms"][arm]["valid_usage"].get("unresolved", 0) for arm in ("A1", "A3")},
        "A3_cross_qid_injection_leaks": {
            str(r): sum(1 for x in rows(OUT / "A3" / "rounds" / f"r{r}" / "injection_context_audit.jsonl") if x["any_new_memory_in_context"] and not x["injected_ids"])
            for r in range(3)
        },
        "excluded_invalid_phase_retained": True,
        "excluded_invalid_phase_used_in_metrics": False,
        "excluded_invalid_usage": report["excluded_invalid_usage"],
    }
    if any(n != 300 for values in integrity["row_counts"].values() for n in values):
        raise RuntimeError("integrity audit: wrong row count")
    if any(n != 300 for values in integrity["unique_qid_counts"].values() for n in values):
        raise RuntimeError("integrity audit: wrong unique qid count")
    if any(integrity["valid_unresolved_provider_attempts"].values()) or any(integrity["A3_cross_qid_injection_leaks"].values()):
        raise RuntimeError("integrity audit failed")
    save(OUT / "integrity_audit.json", integrity)
    lines = ["# Three-round single-replicate A1/A3 quick validation", "", f"R3 A3-A1: **{delta*100:+.3f} pp**; decision: **{report['decision']}**.", "", "| Arm | R0 | R1 | R2 | R3 | F0 gain | S0 gain |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ("A1", "A3"):
        a = report["arms"][arm]
        fs = [x * 100 for x in a["transition_curve"]]
        lines.append(f"| {arm} | {fs[0]:.3f} | {fs[1]:.3f} | {fs[2]:.3f} | {fs[3]:.3f} | {a['F0_gain']*100:+.3f} | {a['S0_gain']*100:+.3f} |")
    lines += ["", f"A3 relative to A1 on S0 is **{report['A3_minus_A1_S0']*100:+.3f} pp**.",
              "", "The curve uses the shared pre-step R0 and each transition's committed pre-next-M state.",
              "", "## A3 direct within-round M-step effects", "", "| M-step | Before | After | Gain | Fresh / inherited |", "|---|---:|---:|---:|---:|"]
    for r in range(3):
        x = report["arms"]["A3"]["rounds"][r]
        lines.append(f"| {r} | {x['pre_memory_f1']*100:.3f} | {x['f1']*100:.3f} | {(x['f1']-x['pre_memory_f1'])*100:+.3f} | {x['fresh']} / {x['inherited']} |")
    lines += ["", "## R3 category F1", "", "| Category | N | A1 | A3 | A3-A1 |", "|---|---:|---:|---:|---:|"]
    for c in sorted(report["arms"]["A1"]["R3_categories"], key=int):
        a = report["arms"]["A1"]["R3_categories"][c]
        b = report["arms"]["A3"]["R3_categories"][c]
        lines.append(f"| Cat{c} | {a['n']} | {a['f1']*100:.3f} | {b['f1']*100:.3f} | {(b['f1']-a['f1'])*100:+.3f} |")
    lines += [
              "", "## Eligible residual failures", "", "| State | Eligible | a absent | b not retrieved | c answer wrong | d other |", "|---|---:|---:|---:|---:|---:|",
              f"| Shared R0 | {len(r0_eligible)} | {r0_classes.get('a_evidence_not_in_library',0)} | {r0_classes.get('b_evidence_in_library_not_retrieved',0)} | {r0_classes.get('c_evidence_retrieved_answer_wrong',0)} | {r0_classes.get('d_other_or_annotation',0)} |"]
    for arm in ("A1", "A3"):
        c = report["arms"][arm]["failure_classes"]
        lines.append(f"| {arm} R3 | {report['arms'][arm]['eligible_failure_n']} | {c.get('a_evidence_not_in_library',0)} | {c.get('b_evidence_in_library_not_retrieved',0)} | {c.get('c_evidence_retrieved_answer_wrong',0)} | {c.get('d_other_or_annotation',0)} |")
    lines += ["", "## A3 scoped-injection audit", "", "| M-step | Eligible / processed | New memories | Targets with new memory | Retrieved in final context |", "|---|---:|---:|---:|---:|"]
    for x in report["arms"]["A3"]["injection_context"]:
        lines.append(f"| {x['round']} | {x['eligible']} / {x['processed']} | {x['new_memories']} | {x['targets_with_new_memory']} | {x['targets_retrieving_new_memory']} ({100*x['retrieval_rate']:.1f}%) |")
    lines += ["", "## Cost and validity", "",
              f"- Valid A1: {report['arms']['A1']['valid_usage'].get('attempts',0)} attempts, {report['arms']['A1']['valid_usage'].get('input_tokens',0):,} input tokens, unresolved=0.",
              f"- Valid A3: {report['arms']['A3']['valid_usage'].get('attempts',0)} attempts, {report['arms']['A3']['valid_usage'].get('input_tokens',0):,} input tokens, unresolved=0.",
              f"- Excluded implementation-error phase: {report['excluded_invalid_usage'].get('attempts',0)} attempts ({report['excluded_invalid_usage'].get('finished',0)} finished), never used in metrics; retained losslessly for audit.",
              "", "This is a preregistered screening run, not paper evidence."]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    return report


def prepare() -> None:
    required = [SHARED / "completed.json", SHARED / "rounds/r0/eval.jsonl", M0_PATH,
                ROOT / "experiments/coevo_qa300/QUICK_A1_A3_PREREGISTRATION.md",
                ROOT / "experiments/coevo_qa300/QUICK_A1_A3_PREREGISTRATION_AMENDMENT.md",
                ROOT / "experiments/coevo_qa300/configs/quick_A1.yaml",
                ROOT / "experiments/coevo_qa300/configs/quick_A3.yaml", Path(__file__).resolve()]
    if any(not p.exists() for p in required):
        raise RuntimeError("missing frozen prerequisite")
    manifest = {"version": "quick_a1_a3_3round_v3", "seed": SEED, "model": MODEL,
                "shared_R0": str(SHARED.relative_to(ROOT)), "shared_R0_f1": load(SHARED / "REPORT.json")["overall_f1"],
                "M0_count": 5149, "files": {str(p.relative_to(ROOT)): sha256(p) for p in required}}
    save(OUT / "freeze_manifest.json", manifest)


def run() -> None:
    import fcntl
    from sentence_transformers import SentenceTransformer
    import run_frozen_memory_mechanism_ablation as m
    manifest = load(OUT / "freeze_manifest.json")
    for rel, expected in manifest["files"].items():
        if sha256(ROOT / rel) != expected:
            raise RuntimeError("freeze mismatch: " + rel)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        qa, sessions, m0 = load(SUBSET / "locomo_qa.json"), load(SUBSET / "locomo_sessions.json"), load(M0_PATH)
        shared_rows = rows(SHARED / "rounds/r0/eval.jsonl")
        if len(qa) != 300 or len(shared_rows) != 300 or len(m0) != 5149:
            raise RuntimeError("frozen population mismatch")
        embed = SentenceTransformer(str(m.EMBED), device="cpu")
        witness = embed.encode(["witness", "witness"], normalize_embeddings=True)
        if abs(float((witness[0] * witness[1]).sum()) - 1) > 1e-5:
            raise RuntimeError("embedding witness failed")
        for arm in ("A1", "A3"):
            if not (OUT / arm / "completed.json").exists():
                arm_run(arm, shared_rows, qa, sessions, m0, embed)
        analyze(qa, shared_rows)
        save(OUT / "completed.json", {"status": "completed", "time": time.time()})


def package() -> dict:
    if not (OUT / "completed.json").exists():
        raise RuntimeError("experiment incomplete")
    files = [p for p in OUT.rglob("*") if p.is_file() and p.name != "bundle_verification.json"]
    files += [ROOT / "experiments/coevo_qa300/QUICK_A1_A3_PREREGISTRATION.md",
              ROOT / "experiments/coevo_qa300/QUICK_A1_A3_PREREGISTRATION_AMENDMENT.md",
              ROOT / "experiments/coevo_qa300/configs/quick_A1.yaml",
              ROOT / "experiments/coevo_qa300/configs/quick_A3.yaml", Path(__file__).resolve(),
              ROOT / "evolvemem/evolution.py", ROOT / "evolvemem/diagnosis.py",
              ROOT / "evolvemem/meta_analysis.py", ROOT / "evolvemem/extractor.py",
              ROOT / "evolvemem/multi_retriever.py", ROOT / "evolvemem/layer_metrics.py",
              ROOT / "evolvemem/self_guided_targeting.py",
              ROOT / "evolvemem/benchmarks/base.py", ROOT / "evolvemem/benchmarks/locomo.py",
              ROOT / "scripts/table4_qa300/evaluate.py", ROOT / "scripts/run_table4_qa300.py",
              ROOT / "scripts/table4_qa300/components.py",
              ROOT / "scripts/run_frozen_memory_mechanism_ablation.py",
              ROOT / "scripts/repair_scheduler_live_api.py",
              ROOT / "scripts/frozen_intent_plan.py", ROOT / "scripts/cookbook_membench/api.py",
              M0_PATH, SUBSET / "locomo_qa.json", SUBSET / "locomo_sessions.json",
              SHARED / "rounds/r0/eval.jsonl", SHARED / "freeze_manifest.json"]
    files = sorted(set(files))
    records = {str(p.relative_to(ROOT)): sha256(p) for p in files}
    destination = ROOT / "artifacts/experiment_bundles/coevo_qa300_quick_a1_a3_3round_20260912_ALL_DATA.tar.xz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination, "w:xz", preset=6) as archive:
        for p in files:
            archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        payload = json.dumps(records, sort_keys=True, indent=2).encode()
        info = tarfile.TarInfo("FILE_MANIFEST.json"); info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    with tarfile.open(destination, "r:xz") as archive:
        for rel, expected in records.items():
            f = archive.extractfile(rel)
            if f is None or hashlib.sha256(f.read()).hexdigest() != expected:
                raise RuntimeError("bundle verification failed: " + rel)
    result = {"archive": str(destination), "bytes": destination.stat().st_size,
              "sha256": sha256(destination), "verified_files": len(records), "lossless": True,
              "credentials_included": False, "within_100MB": destination.stat().st_size <= 100_000_000}
    save(OUT / "bundle_verification.json", result)
    if not result["within_100MB"]:
        raise RuntimeError("bundle exceeds 100 MB")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--package", action="store_true")
    args = parser.parse_args()
    if args.prepare: prepare(); print("PREPARE PASS; zero API", flush=True)
    if args.live: run()
    if args.package: print(json.dumps(package(), indent=2), flush=True)


if __name__ == "__main__":
    main()
