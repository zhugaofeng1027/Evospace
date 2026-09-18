#!/usr/bin/env python3
"""Prepare the corrected 10-patch scope-learning pilot.

This is an offline manifest builder.  It deliberately excludes Cat5 until the
LoCoMo adversarial scoring path is corrected and requires disjoint, audited
related/hard-negative examples for every selected patch.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pilot-dir",
        type=Path,
        default=Path("/Users/zhugaofeng/project/EvolveMemory-cluster/exp/locomo/qwen3.6-flash/patch_scope_learning_pilot"),
    )
    ap.add_argument("--n-patches", type=int, default=10)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    audit_rows = read_csv(args.pilot_dir / "candidate_patches_audit.csv")
    scope_rows = read_csv(args.pilot_dir / "scope_candidates_audited_assistant.csv")
    by_patch: dict[str, dict[str, list[dict[str, str]]]] = {}
    for row in scope_rows:
        if row.get("human_keep", "").lower() != "yes":
            continue
        by_patch.setdefault(row["patch_id"], {}).setdefault(row["candidate_type"], []).append(row)

    # Prefer non-Cat5 patches and spread the small pilot across tags/categories.
    eligible: list[dict] = []
    for row in audit_rows:
        if row.get("category") == "5":
            continue
        if not all(row.get(k, "").lower() == "yes" for k in ("keep_patch", "fact_supported", "target_match", "provenance_ok")):
            continue
        groups = by_patch.get(row["patch_id"], {})
        related = groups.get("related", [])
        hard = groups.get("hard_negative", []) or groups.get("hard_negative_candidate", [])
        if len(related) < 2 or len(hard) < 2:
            continue
        related_qids = {r["candidate_qid"] for r in related[:2]}
        hard_qids = {r["candidate_qid"] for r in hard[:2]}
        if related_qids & hard_qids:
            continue
        row = dict(row)
        row["related_rows"] = related[:2]
        row["hard_negative_rows"] = hard[:2]
        eligible.append(row)

    # Deterministic diversity with disjoint query units.
    eligible.sort(key=lambda r: (int(r["category"]), r["patch_id"]))
    selected = []
    used_qids: set[str] = set()
    for row in eligible:
        candidate_qids = {row["qid"]}
        candidate_qids.update(x["candidate_qid"] for x in row["related_rows"][:2])
        candidate_qids.update(x["candidate_qid"] for x in row["hard_negative_rows"][:2])
        if candidate_qids & used_qids:
            continue
        selected.append(row)
        used_qids.update(candidate_qids)
        if len(selected) == args.n_patches:
            break
    if len(selected) != args.n_patches:
        raise SystemExit(f"only {len(selected)} eligible patches; need {args.n_patches}")

    units = []
    for row in selected:
        units.append({
            "patch_id": row["patch_id"],
            "category": int(row["category"]),
            "target": {
                "qid": row["qid"],
                "question": row["question"],
                "reference": row["reference"],
            },
            "patch": {
                "content": row["patch_content"],
                "session_id": row["session_id"],
                "dia_ids": [x for x in row["dia_ids"].split(",") if x],
            },
            "related": [
                {"qid": x["candidate_qid"], "question": x["candidate_question"], "reference": x["candidate_reference"], "category": x["candidate_category"], "conflict_type": x["human_conflict_type"]}
                for x in row["related_rows"]
            ],
            "hard_negative": [
                {"qid": x["candidate_qid"], "question": x["candidate_question"], "reference": x["candidate_reference"], "category": x["candidate_category"], "conflict_type": x["human_conflict_type"]}
                for x in row["hard_negative_rows"]
            ],
        })

    qids = [u["target"]["qid"] for u in units]
    qids += [x["qid"] for u in units for x in u["related"]]
    qids += [x["qid"] for u in units for x in u["hard_negative"]]
    if len(qids) != len(set(qids)):
        raise SystemExit("selected pilot has duplicate qids across units")

    out = args.output or args.pilot_dir / "pilot_v2_manifest.json"
    payload = {
        "experiment": "patch scope learning pilot v2",
        "status": "offline_ready_pending_cat5_fix_and_fresh_run",
        "backbone": "qwen3.6-flash",
        "dataset": "LoCoMo full",
        "patches": len(units),
        "queries_per_patch": {"target": 1, "related": 2, "hard_negative": 2},
        "unique_query_count": len(qids),
        "scoring_note": "Cat5 excluded pending corrected adversarial reference/prompt/parser path; malformed or truncated answers are invalid and must be repeated.",
        "arms": ["strict_qid", "fixed_gate", "learned_gate", "conversation_open", "direct_original_retrieval_baseline"],
        "fresh_policy": "each condition and replicate calls API; provider prefix cache allowed; no local answer replay",
        "replicates_per_condition": 2,
        "units": units,
        "category_counts": dict(Counter(str(u["category"]) for u in units)),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(out), "patches": len(units), "unique_qids": len(qids), "categories": payload["category_counts"]}, indent=2))


if __name__ == "__main__":
    main()
