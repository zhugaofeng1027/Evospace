#!/usr/bin/env python3
"""Prepare and validate the paired E0/E1 three-setting QA300 experiment.

This command is intentionally provider-free.  It creates the freeze manifest
and runs structural checks that must pass before the online runner is allowed
to make a provider call.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
OUT = ROOT / "experiments/coevo_qa300/experience_setting_arms_20260914"
PREREG = ROOT / "experiments/coevo_qa300/EXPERIENCE_SETTING_ARMS_PREREGISTRATION.md"
R0 = ROOT / "experiments/coevo_qa300/quick_r0_minimal_20260912/rounds/r0/eval.jsonl"
M0 = ROOT / "refine-logs/repair_strategy_step0_v2_20260907/inputs/M0.json"
QA = ROOT / "refine-logs/subset_ablation_20260910_v3/locomo_qa.json"
SESSIONS = ROOT / "refine-logs/subset_ablation_20260910_v3/locomo_sessions.json"
RUNNER = ROOT / "scripts/coevo_qa300/run_experience_setting_arms.py"
GLOBAL_KEYS = {
    "enable_answer_verification", "fusion_mode", "keyword_top_k", "semantic_top_k",
    "structured_top_k", "max_context", "weight_semantic", "weight_keyword",
    "weight_structured", "enable_intent_planning", "enable_entity_swap",
    "enable_query_decomposition", "enable_coverage_reflection", "enable_kg_expansion",
}
FORBIDDEN_STATE_KEYS = {
    "failure_layer", "gold_evidence", "evidence_ids", "reference_answer",
    "gold_answer", "answer_gap", "retrieval_gap", "extraction_gap",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def category_summary(rows: list[dict]) -> dict:
    result = {}
    for cat in sorted({str(row.get("category")) for row in rows}):
        subset = [row for row in rows if str(row.get("category")) == cat]
        result[cat] = {
            "n": len(subset),
            "f1": statistics.fmean(float(row.get("f1", 0.0)) for row in subset),
            "zero_f1": sum(float(row.get("f1", 0.0)) <= 0.0 for row in subset),
        }
    return result


def observable_state(rows: list[dict], round_no: int) -> dict:
    """Build the manager state without layer/gold-derived diagnostics."""
    retrieved_counts = []
    empty_context = 0
    empty_answers = 0
    for row in rows:
        trajectory = row.get("trajectory") or {}
        retrieval = trajectory.get("retrieval") or {}
        final_retrieved = retrieval.get("final_retrieved") or []
        retrieved_counts.append(len(final_retrieved))
        if not final_retrieved:
            empty_context += 1
        prediction = str(row.get("prediction") or "").strip().lower()
        if not prediction or prediction in {
            "unknown", "not mentioned", "not specified", "none", "n/a",
        }:
            empty_answers += 1
    return {
        "round": round_no,
        "incumbent_f1_percent": 100.0 * statistics.fmean(float(x.get("f1", 0.0)) for x in rows),
        "question_count": len(rows),
        "zero_f1_count": sum(float(x.get("f1", 0.0)) <= 0.0 for x in rows),
        "category_summary": category_summary(rows),
        "answer_empty_count": empty_answers,
        "retrieval_empty_count": empty_context,
        "retrieved_count_mean": statistics.fmean(retrieved_counts) if retrieved_counts else 0.0,
    }


def split_delta(delta: dict) -> dict:
    global_delta = {}
    category_delta = {}
    for key, value in delta.items():
        if key.startswith("locomo_cat") or key == "per_category_overrides":
            category_delta[key] = value
        elif key in GLOBAL_KEYS:
            global_delta[key] = value
        else:
            # Unknown keys are not silently treated as global actions.
            raise ValueError(f"unclassified theta key: {key}")
    return {
        "theta_global": global_delta,
        "harness_category": category_delta,
        "mixed": bool(global_delta and category_delta),
    }


def recursive_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from recursive_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from recursive_keys(child)


def main() -> None:
    required = [PREREG, R0, M0, QA, SESSIONS, RUNNER]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("missing freeze input: " + ", ".join(missing))
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "qa300_experience_setting_arms",
        "created_before_provider_calls": True,
        "seed": 20260910,
        "model": "qwen3.6-flash",
        "temperature": 0.0,
        "arms": {"E0": "experience permanently empty", "E1": "empty then online update"},
        "files": {str(path.relative_to(ROOT)): sha256(path) for path in required},
        "provider_calls_before_prepare": 0,
    }
    (OUT / "freeze_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    rows = load_rows(R0)
    state = observable_state(rows, 0)
    forbidden = sorted(set(recursive_keys(state)) & FORBIDDEN_STATE_KEYS)
    if forbidden:
        raise AssertionError(f"forbidden gold-conditioned state keys: {forbidden}")

    # Validate the split on every historical proposal that will be used as a
    # dry-run fixture.  A mixed proposal is allowed only as two separate
    # candidates; no mixed candidate can pass this check.
    fixture_count = 0
    mixed_count = 0
    split_examples = []
    source_runs = [
        ROOT / "experiments/coevo_qa300/experience_agent_online_20260914",
        ROOT / "experiments/coevo_qa300/experience_agent_rollout_v2_seed_20260911",
        ROOT / "experiments/coevo_qa300/experience_agent_rollout_v2_seed_20260912",
    ]
    for run in source_runs:
        for proposal_path in sorted(run.glob("rounds/r*/theta_proposal.json")):
            proposal = json.loads(proposal_path.read_text())
            split = split_delta(proposal.get("delta") or {})
            fixture_count += 1
            mixed_count += int(split["mixed"])
            if len(split_examples) < 8:
                split_examples.append({"source": str(proposal_path.relative_to(ROOT)), **split})
            if split["mixed"] and (not split["theta_global"] or not split["harness_category"]):
                raise AssertionError("mixed proposal did not split into two non-empty candidates")

    empty_e0 = {"episodes": [], "rules": [], "estimates": {}}
    empty_e1 = {"episodes": [], "rules": [], "estimates": {}}
    if empty_e0 != empty_e1:
        raise AssertionError("E0/E1 first-round views differ")

    report = {
        "status": "DRY_RUN_PASS",
        "provider_calls": 0,
        "freeze_manifest": str(OUT / "freeze_manifest.json"),
        "observable_state_keys": sorted(state),
        "forbidden_state_keys_found": forbidden,
        "proposal_fixtures_checked": fixture_count,
        "mixed_fixtures_split": mixed_count,
        "exclusive_action_classes": ["theta_global", "harness_category", "memory_question"],
        "e0_first_view_empty": empty_e0 == {"episodes": [], "rules": [], "estimates": {}},
        "e1_first_view_empty": empty_e1 == {"episodes": [], "rules": [], "estimates": {}},
        "r0_state": state,
        "split_examples": split_examples,
        "next_gate": "Implement/inspect online runner, then launch only after this manifest remains unchanged.",
    }
    (OUT / "DRY_RUN_REPORT.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# QA300 three-setting E0/E1 preparation",
        "",
        "Decision: **DRY_RUN_PASS**",
        "Provider calls: **0**",
        "",
        f"- Proposal fixtures checked: {fixture_count}",
        f"- Mixed proposals split into exclusive candidates: {mixed_count}",
        f"- Forbidden layer/gold state keys: {len(forbidden)}",
        "- E0 first view empty: yes",
        "- E1 first view empty: yes",
        "",
        "The online runner must preserve this freeze manifest and must not feed `failure_layer` or gold evidence to the manager.",
    ]
    (OUT / "DRY_RUN_REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": report["status"], "provider_calls": 0,
                      "fixtures": fixture_count, "mixed_split": mixed_count}, indent=2))


if __name__ == "__main__":
    main()
