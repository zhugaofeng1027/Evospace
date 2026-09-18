#!/usr/bin/env python3
"""Analyze the final query-scoped self-guided confirmation run."""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
SOURCE = ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_self_guided_targeting_four_arm"
EXP = ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_self_guided_scoped_confirmation"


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


def summarize(
    control: dict[str, dict],
    treatment: dict[str, dict],
    qids: list[str],
    *,
    seed: int = 20260902,
) -> dict:
    deltas = [
        float(treatment[qid]["f1"]) - float(control[qid]["f1"])
        for qid in qids
    ]
    blocks: dict[str, list[float]] = defaultdict(list)
    for qid, delta in zip(qids, deltas):
        sample_id = control[qid]["trajectory"]["input"]["sample_id"]
        blocks[str(sample_id)].append(delta)
    block_ids = sorted(blocks)
    rng = random.Random(seed)
    draws = []
    for _ in range(10_000):
        selected = [rng.choice(block_ids) for _ in block_ids]
        values = [delta for block in selected for delta in blocks[block]]
        draws.append(statistics.fmean(values))
    mean = statistics.fmean(deltas)
    sd = statistics.stdev(deltas)
    se = sd / math.sqrt(len(deltas))
    return {
        "n": len(qids),
        "control_mean_f1": statistics.fmean(float(control[qid]["f1"]) for qid in qids),
        "scoped_mean_f1": statistics.fmean(float(treatment[qid]["f1"]) for qid in qids),
        "mean_delta_f1": mean,
        "paired_sd": sd,
        "paired_se": se,
        "paired_t": mean / se if se else None,
        "conversation_block_bootstrap_95_ci": [
            quantile(draws, 0.025), quantile(draws, 0.975)
        ],
        "positive": sum(delta > 0 for delta in deltas),
        "negative": sum(delta < 0 for delta in deltas),
        "zero": sum(delta == 0 for delta in deltas),
    }


def main() -> None:
    control = {
        row["qid"]: row for row in load_jsonl(SOURCE / "D/query_results.jsonl")
    }
    scoped = {
        row["qid"]: row
        for row in load_jsonl(EXP / "D_SG_SCOPED/query_results.jsonl")
    }
    target_qids = {
        row["qid"] for row in load_jsonl(SOURCE / "targets_no_gold.jsonl")
    }
    qids = sorted(control)
    if len(qids) != 1986 or set(control) != set(scoped):
        raise ValueError("control and scoped qids do not match full LoCoMo")
    non_target_qids = set(qids) - target_qids

    all_result = summarize(control, scoped, qids)
    target_result = summarize(control, scoped, sorted(target_qids))
    non_target_result = summarize(control, scoped, sorted(non_target_qids))
    category = {
        str(category_id): summarize(
            control,
            scoped,
            [qid for qid in qids if int(control[qid]["category"]) == category_id],
        )
        for category_id in sorted({int(control[qid]["category"]) for qid in qids})
    }

    new_memories = json.loads((SOURCE / "self_guided_memories.json").read_text())
    new_contents = {
        " ".join(str(memory["content"]).lower().split())
        for memory in new_memories
    }
    non_target_context_changes = 0
    non_target_new_memory_exposures = 0
    for qid in non_target_qids:
        before = [
            item["content"]
            for item in control[qid]["trajectory"]["retrieval"]["final_retrieved"]
        ]
        after_items = scoped[qid]["trajectory"]["retrieval"]["final_retrieved"]
        after = [item["content"] for item in after_items]
        non_target_context_changes += before != after
        non_target_new_memory_exposures += any(
            " ".join(str(item.get("content") or "").lower().split()) in new_contents
            for item in after_items
        )

    target_context_transitions = Counter()
    target_new_memory_exposures = 0
    for qid in target_qids:
        before = bool(control[qid]["trajectory"]["layer_metrics"]["answer_in_context"])
        after = bool(scoped[qid]["trajectory"]["layer_metrics"]["answer_in_context"])
        target_context_transitions[f"{str(before).lower()}->{str(after).lower()}"] += 1
        target_new_memory_exposures += any(
            " ".join(str(item.get("content") or "").lower().split()) in new_contents
            for item in scoped[qid]["trajectory"]["retrieval"]["final_retrieved"]
        )

    api_rows = load_jsonl(EXP / "D_SG_SCOPED/api_calls.jsonl")
    cache = {
        "calls": len(api_rows),
        "successful": sum(bool(row.get("success")) for row in api_rows),
        "failed": sum(not bool(row.get("success")) for row in api_rows),
        "cached_tokens": sum(int(row.get("cached_tokens") or 0) for row in api_rows),
        "provider_cache_hits": sum(
            int(row.get("provider_cache_hit") or 0) for row in api_rows
        ),
        "cache_bypass_all": all(row.get("cache_bypass") is True for row in api_rows),
        "cache_scope_values": sorted({str(row.get("cache_scope")) for row in api_rows}),
        "temperature_values": sorted({float(row["temperature"]) for row in api_rows}),
        "seed_values": sorted({row.get("seed") for row in api_rows}),
    }
    decision = {
        "global_delta_threshold": 0.04,
        "observed_global_delta": all_result["mean_delta_f1"],
        "global_threshold_passed": all_result["mean_delta_f1"] >= 0.04,
        "non_target_ci_contains_zero": (
            non_target_result["conversation_block_bootstrap_95_ci"][0]
            <= 0
            <= non_target_result["conversation_block_bootstrap_95_ci"][1]
        ),
        "non_target_contexts_identical": non_target_context_changes == 0,
        "non_target_new_memory_exposures_zero": non_target_new_memory_exposures == 0,
    }
    decision["accepted"] = all([
        decision["global_threshold_passed"],
        decision["non_target_ci_contains_zero"],
        decision["non_target_contexts_identical"],
        decision["non_target_new_memory_exposures_zero"],
    ])
    analysis = {
        "experiment": "D plus query-scoped self-guided memory confirmation",
        "date": "2026-09-02",
        "all_queries": all_result,
        "target_queries": target_result,
        "non_target_queries": non_target_result,
        "category": category,
        "scope_audit": {
            "incremental_memories": len(new_memories),
            "target_queries": len(target_qids),
            "target_queries_retrieving_incremental_memory": target_new_memory_exposures,
            "non_target_queries": len(non_target_qids),
            "non_target_context_changes": non_target_context_changes,
            "non_target_incremental_memory_exposures": non_target_new_memory_exposures,
            "target_answer_in_context_transitions": dict(sorted(target_context_transitions.items())),
        },
        "cache_audit": cache,
        "preregistered_decision": decision,
    }
    (EXP / "analysis.json").write_text(json.dumps(analysis, indent=2))

    with (EXP / "paired_query_results.csv").open("w", newline="") as handle:
        fields = [
            "qid", "sample_id", "category", "is_target", "control_f1",
            "scoped_f1", "delta_f1", "control_prediction", "scoped_prediction",
            "control_answer_in_context", "scoped_answer_in_context",
            "scoped_retrieved_incremental_memory",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for qid in qids:
            retrieved_new = any(
                " ".join(str(item.get("content") or "").lower().split()) in new_contents
                for item in scoped[qid]["trajectory"]["retrieval"]["final_retrieved"]
            )
            writer.writerow({
                "qid": qid,
                "sample_id": control[qid]["trajectory"]["input"]["sample_id"],
                "category": control[qid]["category"],
                "is_target": qid in target_qids,
                "control_f1": control[qid]["f1"],
                "scoped_f1": scoped[qid]["f1"],
                "delta_f1": float(scoped[qid]["f1"]) - float(control[qid]["f1"]),
                "control_prediction": control[qid]["prediction"],
                "scoped_prediction": scoped[qid]["prediction"],
                "control_answer_in_context": control[qid]["trajectory"]["layer_metrics"]["answer_in_context"],
                "scoped_answer_in_context": scoped[qid]["trajectory"]["layer_metrics"]["answer_in_context"],
                "scoped_retrieved_incremental_memory": retrieved_new,
            })

    report = f"""# Query-Scoped Self-Guided Memory Confirmation

Date: 2026-09-02  
Dataset: full LoCoMo, 1,986 QA  
Control: fresh D from the immediately preceding four-arm batch  
Treatment: identical D configuration plus query-scoped self-guided memories  
Protocol: temperature 0, seed 20260902, response-cache bypass, API concurrency 256

## Result

| Scope | n | D F1 | D+SG-scoped F1 | Delta | Conversation-block 95% CI | + / - / = |
|---|---:|---:|---:|---:|---:|---:|
| All | {all_result['n']} | {all_result['control_mean_f1']:.6f} | **{all_result['scoped_mean_f1']:.6f}** | **{all_result['mean_delta_f1']:+.6f}** | [{all_result['conversation_block_bootstrap_95_ci'][0]:+.6f}, {all_result['conversation_block_bootstrap_95_ci'][1]:+.6f}] | {all_result['positive']} / {all_result['negative']} / {all_result['zero']} |
| Targets | {target_result['n']} | {target_result['control_mean_f1']:.6f} | {target_result['scoped_mean_f1']:.6f} | {target_result['mean_delta_f1']:+.6f} | [{target_result['conversation_block_bootstrap_95_ci'][0]:+.6f}, {target_result['conversation_block_bootstrap_95_ci'][1]:+.6f}] | {target_result['positive']} / {target_result['negative']} / {target_result['zero']} |
| Non-targets | {non_target_result['n']} | {non_target_result['control_mean_f1']:.6f} | {non_target_result['scoped_mean_f1']:.6f} | {non_target_result['mean_delta_f1']:+.6f} | [{non_target_result['conversation_block_bootstrap_95_ci'][0]:+.6f}, {non_target_result['conversation_block_bootstrap_95_ci'][1]:+.6f}] | {non_target_result['positive']} / {non_target_result['negative']} / {non_target_result['zero']} |

## Scope Audit

- Non-target top-k context changes: {non_target_context_changes}/{len(non_target_qids)}
- Non-target incremental-memory exposures: {non_target_new_memory_exposures}/{len(non_target_qids)}
- Target queries retrieving incremental memories: {target_new_memory_exposures}/{len(target_qids)}
- Target answer-in-context transitions: `{json.dumps(dict(sorted(target_context_transitions.items())), sort_keys=True)}`
- Base memories remain globally visible; targeted memories are scored only for qids in their `target_qids` provenance.
- Scoped BM25 uses base-only corpus statistics, preventing IDF side effects on non-target queries.

## Preregistered Decision

- Global delta >= +0.04: {decision['global_threshold_passed']} ({all_result['mean_delta_f1']:+.6f})
- Non-target 95% CI contains zero: {decision['non_target_ci_contains_zero']}
- Non-target contexts identical: {decision['non_target_contexts_identical']}
- Non-target incremental-memory exposure is zero: {decision['non_target_new_memory_exposures_zero']}
- Decision: **{'PASS' if decision['accepted'] else 'FAIL'}**

## Cache Audit

- Calls: {cache['calls']}
- Failed calls: {cache['failed']}
- Cached tokens: {cache['cached_tokens']}
- Provider cache hits: {cache['provider_cache_hits']}
- Scope: `{','.join(cache['cache_scope_values'])}`
"""
    (EXP / "REPORT.md").write_text(report)
    print(json.dumps(analysis["all_queries"], indent=2))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
