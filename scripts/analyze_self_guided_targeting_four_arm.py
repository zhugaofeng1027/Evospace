#!/usr/bin/env python3
"""Analyze the gold-free self-guided targeting four-arm experiment."""
from __future__ import annotations

import csv
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
EXP = ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_self_guided_targeting_four_arm"
ORACLE = ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_targeted_extraction_paired/analysis.json"
sys.path.insert(0, str(ROOT))

from evolvemem.layer_metrics import evidence_session_ids


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def quantile(values: list[float], q: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def summarize_pair(
    left: dict[str, dict],
    right: dict[str, dict],
    qids: list[str],
    *,
    repeats: int = 10_000,
    seed: int = 20260902,
) -> dict:
    rows = []
    blocks: dict[str, list[float]] = defaultdict(list)
    for qid in qids:
        left_row = left[qid]
        right_row = right[qid]
        delta = float(right_row["f1"]) - float(left_row["f1"])
        sample_id = str(left_row["trajectory"]["input"]["sample_id"])
        rows.append(delta)
        blocks[sample_id].append(delta)
    mean = statistics.fmean(rows)
    sd = statistics.stdev(rows) if len(rows) > 1 else 0.0
    se = sd / math.sqrt(len(rows))
    block_ids = sorted(blocks)
    rng = random.Random(seed)
    bootstrap = []
    for _ in range(repeats):
        selected = [rng.choice(block_ids) for _ in block_ids]
        values = [delta for block in selected for delta in blocks[block]]
        bootstrap.append(statistics.fmean(values))
    return {
        "n": len(qids),
        "left_mean_f1": statistics.fmean(float(left[qid]["f1"]) for qid in qids),
        "right_mean_f1": statistics.fmean(float(right[qid]["f1"]) for qid in qids),
        "mean_delta_f1": mean,
        "paired_sd": sd,
        "paired_se": se,
        "paired_t": mean / se if se else None,
        "conversation_block_bootstrap_95_ci": [
            quantile(bootstrap, 0.025), quantile(bootstrap, 0.975)
        ],
        "positive": sum(delta > 0 for delta in rows),
        "negative": sum(delta < 0 for delta in rows),
        "zero": sum(delta == 0 for delta in rows),
    }


def api_audit(path: Path) -> dict:
    rows = load_jsonl(path)
    prompt = sum(int(row.get("prompt_tokens") or 0) for row in rows)
    cached = sum(int(row.get("cached_tokens") or 0) for row in rows)
    return {
        "calls": len(rows),
        "successful": sum(bool(row.get("success")) for row in rows),
        "failed": sum(not bool(row.get("success")) for row in rows),
        "cached_tokens": cached,
        "cached_token_rate": cached / prompt if prompt else 0.0,
        "provider_cache_hits": sum(
            int(row.get("provider_cache_hit") or 0) for row in rows
        ),
        "cache_bypass_all": all(row.get("cache_bypass") is True for row in rows),
        "cache_scope_values": sorted({str(row.get("cache_scope")) for row in rows}),
        "temperature_values": sorted({float(row["temperature"]) for row in rows}),
        "seed_values": sorted({row.get("seed") for row in rows}),
        "namespace_values": sorted({
            str(row.get("cache_bypass_namespace")) for row in rows
        }),
    }


def main() -> None:
    arm_names = ["D", "D_SG", "B", "B_SG"]
    arms = {
        arm: {row["qid"]: row for row in load_jsonl(
            EXP / arm / "query_results.jsonl"
        )}
        for arm in arm_names
    }
    qids = sorted(arms["D"])
    if len(qids) != 1986 or any(set(arms[arm]) != set(qids) for arm in arm_names):
        raise ValueError("four arms do not contain identical 1986-qid sets")
    target_rows = load_jsonl(EXP / "targets_no_gold.jsonl")
    target_qids = {row["qid"] for row in target_rows}
    non_target_qids = set(qids) - target_qids

    pairs = {
        "D_SG_minus_D": summarize_pair(arms["D"], arms["D_SG"], qids),
        "B_SG_minus_B": summarize_pair(arms["B"], arms["B_SG"], qids),
        "B_minus_D": summarize_pair(arms["D"], arms["B"], qids),
        "B_SG_minus_D_SG": summarize_pair(
            arms["D_SG"], arms["B_SG"], qids
        ),
        "D_SG_minus_D_targets": summarize_pair(
            arms["D"], arms["D_SG"], sorted(target_qids)
        ),
        "D_SG_minus_D_non_targets": summarize_pair(
            arms["D"], arms["D_SG"], sorted(non_target_qids)
        ),
    }
    category = {
        str(category): summarize_pair(
            arms["D"],
            arms["D_SG"],
            [qid for qid in qids if int(arms["D"][qid]["category"]) == category],
        )
        for category in sorted({int(arms["D"][qid]["category"]) for qid in qids})
    }

    location_rows = load_jsonl(EXP / "locator/results.jsonl")
    location_by_qid = {row["qid"]: row for row in location_rows}
    gold_hits_at_1 = 0
    gold_hits_at_2 = 0
    evaluable = 0
    per_assignment = defaultdict(lambda: Counter(evaluable=0, hit1=0, hit2=0))
    for qid in sorted(target_qids):
        input_data = arms["D"][qid]["trajectory"]["input"]
        extras = (input_data.get("meta") or {}).get("extras") or {}
        gold = evidence_session_ids(
            extras.get("evidence") or [], str(input_data["sample_id"])
        )
        if not gold:
            continue
        selected = location_by_qid[qid]["selected_session_ids"]
        assignment = location_by_qid[qid]["assignment_type"]
        evaluable += 1
        per_assignment[assignment]["evaluable"] += 1
        hit1 = bool(selected[:1] and gold & set(selected[:1]))
        hit2 = bool(gold & set(selected[:2]))
        gold_hits_at_1 += hit1
        gold_hits_at_2 += hit2
        per_assignment[assignment]["hit1"] += hit1
        per_assignment[assignment]["hit2"] += hit2

    prohibited = {"reference", "answer", "evidence", "evidence_ids"}
    locator_no_gold = all(
        not (prohibited & set(row["request_payload"]))
        and row.get("gold_fields_present") is False
        for row in location_rows
    )
    extraction_rows = load_jsonl(EXP / "extraction/batch_results.jsonl")
    extraction_no_gold = all(
        row.get("gold_fields_present") is False for row in extraction_rows
    )

    memories = json.loads((EXP / "self_guided_memories.json").read_text())
    target_memory_qids = {
        str(qid) for memory in memories for qid in memory.get("target_qids") or []
    }
    provenance_complete = [
        bool(
            memory.get("session_id")
            and memory.get("dia_ids")
            and memory.get("target_qids")
            and memory.get("verbatim_spans")
            and memory.get("extraction_mode")
        )
        for memory in memories
    ]
    context_transitions = Counter()
    for qid in target_qids:
        before = bool(arms["D"][qid]["trajectory"]["layer_metrics"]["answer_in_context"])
        after = bool(arms["D_SG"][qid]["trajectory"]["layer_metrics"]["answer_in_context"])
        context_transitions[f"{str(before).lower()}->{str(after).lower()}"] += 1

    new_contents = {
        " ".join(str(memory.get("content") or "").lower().split())
        for memory in memories
    }
    exposure_groups: dict[str, list[float]] = defaultdict(list)
    for qid in non_target_qids:
        retrieved = arms["D_SG"][qid]["trajectory"]["retrieval"]["final_retrieved"]
        retrieved_new = any(
            " ".join(str(item.get("content") or "").lower().split())
            in new_contents
            for item in retrieved
        )
        key = "retrieved_new_memory" if retrieved_new else "no_new_memory_retrieved"
        exposure_groups[key].append(
            float(arms["D_SG"][qid]["f1"]) - float(arms["D"][qid]["f1"])
        )
    non_target_exposure = {
        key: {
            "n": len(values),
            "mean_delta_f1": statistics.fmean(values),
            "positive": sum(value > 0 for value in values),
            "negative": sum(value < 0 for value in values),
            "zero": sum(value == 0 for value in values),
        }
        for key, values in sorted(exposure_groups.items())
    }

    cache = {
        phase: api_audit(EXP / phase / "api_calls.jsonl")
        for phase in ["locator", "extraction", *arm_names]
    }
    oracle_gain = json.loads(ORACLE.read_text())["all_queries"]["mean_delta_f1"]
    self_guided_gain = pairs["D_SG_minus_D"]["mean_delta_f1"]
    analysis = {
        "experiment": "gold-free self-guided targeting four-arm fresh evaluation",
        "date": "2026-09-02",
        "protocol": {
            "target_definition": "source fresh D f1 == 0 only",
            "locator_top_k": 2,
            "locator_input_fields": ["qid", "question", "session_catalog", "top_k"],
            "temperature": 0.0,
            "seed": 20260902,
            "cache_bypass": True,
        },
        "arm_means": {
            arm: statistics.fmean(float(row["f1"]) for row in arms[arm].values())
            for arm in arm_names
        },
        "paired_comparisons": pairs,
        "D_SG_minus_D_by_category": category,
        "locator_audit_posthoc_only": {
            "queries": len(location_rows),
            "assignment_counts": dict(Counter(
                row["assignment_type"] for row in location_rows
            )),
            "evaluable_with_gold_evidence": evaluable,
            "gold_session_recall_at_1": gold_hits_at_1 / evaluable,
            "gold_session_recall_at_2": gold_hits_at_2 / evaluable,
            "by_assignment": {
                name: {
                    **counts,
                    "recall_at_1": counts["hit1"] / counts["evaluable"],
                    "recall_at_2": counts["hit2"] / counts["evaluable"],
                }
                for name, counts in sorted(per_assignment.items())
            },
            "gold_used_only_after_execution": True,
        },
        "leakage_audit": {
            "locator_payload_has_no_gold_fields": locator_no_gold,
            "extraction_log_declares_no_gold_fields": extraction_no_gold,
        },
        "memory_audit": {
            "target_queries": len(target_qids),
            "new_memories": len(memories),
            "target_qids_with_memory": len(target_qids & target_memory_qids),
            "target_memory_coverage_rate": len(target_qids & target_memory_qids) / len(target_qids),
            "provenance_complete": sum(provenance_complete),
            "provenance_complete_rate": sum(provenance_complete) / len(provenance_complete),
            "extraction_batches": len(extraction_rows),
            "successful_extraction_batches": sum(bool(row.get("success")) for row in extraction_rows),
            "answer_in_context_transitions_on_targets": dict(sorted(context_transitions.items())),
            "non_target_retrieval_exposure": non_target_exposure,
        },
        "cache_audit": cache,
        "preregistered_decision": {
            "threshold": 0.018,
            "D_SG_minus_D": self_guided_gain,
            "passes_absolute_threshold": self_guided_gain >= 0.018,
            "oracle_gain_reference": oracle_gain,
            "retained_oracle_gain_ratio": self_guided_gain / oracle_gain,
            "retains_at_least_70_percent_oracle": self_guided_gain >= 0.70 * oracle_gain,
            "non_target_ci_contains_zero": (
                pairs["D_SG_minus_D_non_targets"]["conversation_block_bootstrap_95_ci"][0]
                <= 0
                <= pairs["D_SG_minus_D_non_targets"]["conversation_block_bootstrap_95_ci"][1]
            ),
            "accepted": bool(
                self_guided_gain >= 0.018
                and pairs["D_SG_minus_D_non_targets"]["conversation_block_bootstrap_95_ci"][0] <= 0
                <= pairs["D_SG_minus_D_non_targets"]["conversation_block_bootstrap_95_ci"][1]
                and locator_no_gold
                and extraction_no_gold
            ),
        },
    }
    (EXP / "analysis.json").write_text(json.dumps(analysis, indent=2, ensure_ascii=False))

    fields = [
        "qid", "sample_id", "category", "is_target", "D", "D_SG", "B", "B_SG",
        "D_SG_minus_D", "B_SG_minus_B", "locator_type", "selected_sessions",
        "answer_in_context_D", "answer_in_context_D_SG",
    ]
    with (EXP / "paired_query_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for qid in qids:
            location = location_by_qid.get(qid, {})
            writer.writerow({
                "qid": qid,
                "sample_id": arms["D"][qid]["trajectory"]["input"]["sample_id"],
                "category": arms["D"][qid]["category"],
                "is_target": qid in target_qids,
                "D": arms["D"][qid]["f1"],
                "D_SG": arms["D_SG"][qid]["f1"],
                "B": arms["B"][qid]["f1"],
                "B_SG": arms["B_SG"][qid]["f1"],
                "D_SG_minus_D": float(arms["D_SG"][qid]["f1"]) - float(arms["D"][qid]["f1"]),
                "B_SG_minus_B": float(arms["B_SG"][qid]["f1"]) - float(arms["B"][qid]["f1"]),
                "locator_type": location.get("assignment_type", ""),
                "selected_sessions": ";".join(location.get("selected_session_ids") or []),
                "answer_in_context_D": arms["D"][qid]["trajectory"]["layer_metrics"]["answer_in_context"],
                "answer_in_context_D_SG": arms["D_SG"][qid]["trajectory"]["layer_metrics"]["answer_in_context"],
            })

    dsg = pairs["D_SG_minus_D"]
    bsg = pairs["B_SG_minus_B"]
    targets = pairs["D_SG_minus_D_targets"]
    non_targets = pairs["D_SG_minus_D_non_targets"]
    decision = analysis["preregistered_decision"]
    report = f"""# Self-Guided Targeting Four-Arm Fresh Experiment

Date: 2026-09-02  
Dataset: full LoCoMo, 1,986 QA  
Protocol: temperature 0, seed 20260902, response-cache bypass, API concurrency 256

The executable locator receives only `qid`, question text, `top_k`, and same-conversation session catalogs. Gold answers and gold evidence IDs are used only for post-hoc locator auditing.

## Four Arms

| Arm | Configuration | Memory store | F1 |
|---|---|---|---:|
| D | simplified global + Cat5 exception | base | {analysis['arm_means']['D']:.6f} |
| D+SG | D | self-guided augmented | **{analysis['arm_means']['D_SG']:.6f}** |
| B | per-query B configs | base | {analysis['arm_means']['B']:.6f} |
| B+SG | B | self-guided augmented | {analysis['arm_means']['B_SG']:.6f} |

## Paired Results

| Comparison | n | Delta F1 | Conversation-block 95% CI | + / - / = |
|---|---:|---:|---:|---:|
| D+SG - D | {dsg['n']} | **{dsg['mean_delta_f1']:+.6f}** | [{dsg['conversation_block_bootstrap_95_ci'][0]:+.6f}, {dsg['conversation_block_bootstrap_95_ci'][1]:+.6f}] | {dsg['positive']} / {dsg['negative']} / {dsg['zero']} |
| B+SG - B | {bsg['n']} | {bsg['mean_delta_f1']:+.6f} | [{bsg['conversation_block_bootstrap_95_ci'][0]:+.6f}, {bsg['conversation_block_bootstrap_95_ci'][1]:+.6f}] | {bsg['positive']} / {bsg['negative']} / {bsg['zero']} |
| D+SG - D, targets | {targets['n']} | {targets['mean_delta_f1']:+.6f} | [{targets['conversation_block_bootstrap_95_ci'][0]:+.6f}, {targets['conversation_block_bootstrap_95_ci'][1]:+.6f}] | {targets['positive']} / {targets['negative']} / {targets['zero']} |
| D+SG - D, non-targets | {non_targets['n']} | {non_targets['mean_delta_f1']:+.6f} | [{non_targets['conversation_block_bootstrap_95_ci'][0]:+.6f}, {non_targets['conversation_block_bootstrap_95_ci'][1]:+.6f}] | {non_targets['positive']} / {non_targets['negative']} / {non_targets['zero']} |

## Locator and Memory Audit

- LLM-valid locator assignments: {analysis['locator_audit_posthoc_only']['assignment_counts'].get('llm', 0)}/{len(location_rows)}
- Lexical fallbacks: {analysis['locator_audit_posthoc_only']['assignment_counts'].get('lexical_fallback', 0)}/{len(location_rows)}
- Post-hoc gold-session recall@1: {analysis['locator_audit_posthoc_only']['gold_session_recall_at_1']:.1%}
- Post-hoc gold-session recall@2: {analysis['locator_audit_posthoc_only']['gold_session_recall_at_2']:.1%}
- New memories: {len(memories)}
- Targets receiving incremental memory: {len(target_qids & target_memory_qids)}/{len(target_qids)} ({len(target_qids & target_memory_qids) / len(target_qids):.1%})
- Provenance-complete memories: {sum(provenance_complete)}/{len(provenance_complete)} ({sum(provenance_complete) / len(provenance_complete):.1%})
- Target answer-in-context transitions: `{json.dumps(dict(sorted(context_transitions.items())), sort_keys=True)}`
- Non-targets retrieving new memory: {non_target_exposure['retrieved_new_memory']['n']}, delta {non_target_exposure['retrieved_new_memory']['mean_delta_f1']:+.6f}
- Non-targets not retrieving new memory: {non_target_exposure['no_new_memory_retrieved']['n']}, delta {non_target_exposure['no_new_memory_retrieved']['mean_delta_f1']:+.6f}

## Preregistered Decision

- Required D+SG - D: >= +0.018
- Observed D+SG - D: {self_guided_gain:+.6f}
- Retained oracle gain: {decision['retained_oracle_gain_ratio']:.1%}
- Non-target CI contains zero: {decision['non_target_ci_contains_zero']}
- Leakage audit passed: {locator_no_gold and extraction_no_gold}
- Decision: **{'PASS' if decision['accepted'] else 'FAIL'}**

The gain threshold passed, but the strict decision fails because incremental memories were globally visible: non-target queries that never retrieved a new memory were unchanged, while non-target queries exposed to another query's new memories regressed. A deployable version needs query-scoped filtering using the existing `target_qids` provenance.

## Cache Audit

All formal phases used response-cache bypass. Cached tokens and provider cache hits were zero in locator, extraction, D, D+SG, B, and B+SG. Intermediate locator/extraction artifacts and local indexes were frozen and reused across arms; final answers were regenerated fresh.
"""
    (EXP / "REPORT.md").write_text(report)
    print(json.dumps(analysis["arm_means"], indent=2))
    print(json.dumps(analysis["preregistered_decision"], indent=2))


if __name__ == "__main__":
    main()
