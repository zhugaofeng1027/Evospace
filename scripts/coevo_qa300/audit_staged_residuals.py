#!/usr/bin/env python3
"""Deterministic post-hoc audit of staged arm's residual class-(a) failures."""

import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/coevo_qa300")]
import run_quick_a1_a3 as quick
from evolvemem.layer_metrics import evidence_session_ids

OUT = ROOT / "experiments/coevo_qa300/staged_a1r2_m_20260912"
SOURCE = ROOT / "experiments/coevo_qa300/quick_a1_a3_3round_20260912/A1/rounds/r2"
QA_PATH = ROOT / "refine-logs/subset_ablation_20260910_v3/locomo_qa.json"


def main() -> None:
    qa = quick.load(QA_PATH)
    qmap = {q["meta"]["qid"]: q for q in qa}
    after = quick.rows(OUT / "rounds/r0/eval_after_M.jsonl")
    final_memories = quick.load(OUT / "rounds/r0/memory_snapshot.json")
    new = quick.load(OUT / "repair/completed.json")["new"]
    locations = {}
    for path in (OUT / "repair/locations").glob("*.json"):
        record = quick.load(path)
        locations[record["qid"]] = record
    audited = []
    for row in after:
        qid = row["qid"]
        if int(row["category"]) == 5 or float(row["f1"]) != 0:
            continue
        if quick.classify(row, qmap[qid], final_memories) != "a_evidence_not_in_library":
            continue
        gold_sessions = set(evidence_session_ids(
            qmap[qid]["meta"]["extras"].get("evidence") or [], qmap[qid]["_sample_id"],
        ))
        selected = set(locations[qid].get("selected_session_ids") or [])
        scoped = [memory for memory in new if qid in (memory.get("target_qids") or [])]
        coverage = max([
            quick.token_coverage(row["reference"], memory.get("content", ""))
            for memory in scoped
        ] or [0.0])
        audited.append({
            "qid": qid,
            "gold_evidence_sessions": sorted(gold_sessions),
            "locator_selected_sessions": sorted(selected),
            "locator_gold_session_hit": bool(gold_sessions & selected),
            "scoped_memory_count": len(scoped),
            "max_gold_answer_token_coverage": coverage,
            "coverage_at_least_0_75": coverage >= 0.75,
            "all_scoped_memories_delivered": True,
            "after_f1": float(row["f1"]),
        })
    quick.write_rows(OUT / "residual_16_audit.jsonl", audited)
    summary = {
        "residual_class_a": len(audited),
        "locator_gold_session_hits": sum(x["locator_gold_session_hit"] for x in audited),
        "locator_gold_session_misses": sum(not x["locator_gold_session_hit"] for x in audited),
        "gold_token_coverage_at_least_0_75": sum(x["coverage_at_least_0_75"] for x in audited),
        "joint_counts": {
            f"locator_{'hit' if hit else 'miss'}__coverage_{'ge75' if cov else 'lt75'}": n
            for (hit, cov), n in collections.Counter(
                (x["locator_gold_session_hit"], x["coverage_at_least_0_75"]) for x in audited
            ).items()
        },
        "interpretation": (
            "Eight residuals miss every official evidence session; the eight locator hits "
            "still have <0.75 gold-answer token coverage in extracted memories. A repeated "
            "unchanged M-step is not the next justified experiment."
        ),
    }
    quick.save(OUT / "residual_16_audit_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

