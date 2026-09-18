#!/usr/bin/env python3
"""Analyze the fresh paired D vs targeted-re-extraction experiment."""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
EXP = ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_targeted_extraction_paired"
sys.path.insert(0, str(ROOT))

from evolvemem.benchmarks import LoCoMoAdapter
from run_benchmark import _merge_samples_for_evolution


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (
        position - lower
    )


def block_bootstrap_ci(
    rows: list[dict], *, repeats: int = 10_000, seed: int = 20260902
) -> list[float]:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        groups[row["sample_id"]].append(float(row["delta_f1"]))
    group_ids = sorted(groups)
    rng = random.Random(seed)
    draws = []
    for _ in range(repeats):
        selected = [rng.choice(group_ids) for _ in group_ids]
        values = [delta for group_id in selected for delta in groups[group_id]]
        draws.append(statistics.fmean(values))
    return [quantile(draws, 0.025), quantile(draws, 0.975)]


def paired_summary(rows: list[dict]) -> dict:
    deltas = [float(row["delta_f1"]) for row in rows]
    mean = statistics.fmean(deltas)
    sd = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
    se = sd / math.sqrt(len(deltas)) if deltas else 0.0
    return {
        "n": len(rows),
        "control_mean_f1": statistics.fmean(
            float(row["control_f1"]) for row in rows
        ),
        "targeted_mean_f1": statistics.fmean(
            float(row["targeted_f1"]) for row in rows
        ),
        "mean_delta_f1": mean,
        "paired_sd": sd,
        "paired_se": se,
        "paired_t": mean / se if se else None,
        "conversation_block_bootstrap_95_ci": block_bootstrap_ci(rows),
        "positive": sum(delta > 0 for delta in deltas),
        "negative": sum(delta < 0 for delta in deltas),
        "zero": sum(delta == 0 for delta in deltas),
    }


def transition_counts(rows: list[dict], key: str) -> dict[str, int]:
    counts = Counter(
        f"{str(row['control_layer'][key]).lower()}->"
        f"{str(row['targeted_layer'][key]).lower()}"
        for row in rows
    )
    return dict(sorted(counts.items()))


def api_audit(path: Path) -> dict:
    rows = load_jsonl(path)
    successful = [row for row in rows if row.get("success")]
    cached_tokens = sum(int(row.get("cached_tokens") or 0) for row in rows)
    prompt_tokens = sum(int(row.get("prompt_tokens") or 0) for row in rows)
    return {
        "ledger": str(path),
        "calls": len(rows),
        "successful": len(successful),
        "failed": len(rows) - len(successful),
        "cache_bypass_all": all(bool(row.get("cache_bypass")) for row in rows),
        "cache_scopes": sorted({str(row.get("cache_scope")) for row in rows}),
        "cached_tokens": cached_tokens,
        "cached_token_rate": (
            cached_tokens / (cached_tokens + prompt_tokens)
            if cached_tokens + prompt_tokens
            else 0.0
        ),
        "provider_cache_hits": sum(
            int(row.get("provider_cache_hit") or 0) for row in rows
        ),
        "temperature_values": sorted(
            {float(row.get("temperature", 0.0)) for row in rows}
        ),
        "seed_values": sorted({row.get("seed") for row in rows}),
        "namespaces": sorted(
            {str(row.get("cache_bypass_namespace")) for row in rows}
        ),
    }


def main() -> None:
    control_rows = {row["qid"]: row for row in load_jsonl(
        EXP / "control_D/query_results.jsonl"
    )}
    targeted_rows = {row["qid"]: row for row in load_jsonl(
        EXP / "targeted_D/query_results.jsonl"
    )}
    target_qids = {row["qid"] for row in load_jsonl(EXP / "targets.jsonl")}
    if set(control_rows) != set(targeted_rows) or len(control_rows) != 1986:
        raise ValueError("paired arms do not contain identical full-LoCoMo qids")

    paired = []
    for qid in sorted(control_rows):
        control = control_rows[qid]
        targeted = targeted_rows[qid]
        control_layer = control["trajectory"]["layer_metrics"]
        targeted_layer = targeted["trajectory"]["layer_metrics"]
        paired.append({
            "qid": qid,
            "sample_id": control["trajectory"]["input"]["sample_id"],
            "category": int(control["category"]),
            "question": control["question"],
            "reference": control["reference"],
            "control_prediction": control["prediction"],
            "targeted_prediction": targeted["prediction"],
            "control_f1": float(control["f1"]),
            "targeted_f1": float(targeted["f1"]),
            "delta_f1": float(targeted["f1"]) - float(control["f1"]),
            "is_target": qid in target_qids,
            "control_layer": control_layer,
            "targeted_layer": targeted_layer,
        })

    target_rows = [row for row in paired if row["is_target"]]
    non_target_rows = [row for row in paired if not row["is_target"]]
    category = {
        str(category_id): paired_summary([
            row for row in paired if row["category"] == category_id
        ])
        for category_id in sorted({row["category"] for row in paired})
    }
    layer_keys = [
        "answer_in_memory",
        "answer_in_evidence_memory",
        "answer_in_context",
        "evidence_session_retrieved",
    ]
    target_transitions = {
        key: transition_counts(target_rows, key) for key in layer_keys
    }
    target_failure_transitions = dict(sorted(Counter(
        f"{row['control_layer']['failure_layer']}->"
        f"{row['targeted_layer']['failure_layer']}"
        for row in target_rows
    ).items()))

    targeted_memories = json.loads((EXP / "targeted_memories.json").read_text())
    samples = LoCoMoAdapter().load(str(ROOT / "data/locomo10.json"))
    sessions, _ = _merge_samples_for_evolution(samples)
    session_turns = {session_id: turns for session_id, _, turns in sessions}
    covered_qids = {
        str(qid)
        for memory in targeted_memories
        for qid in memory.get("target_qids") or []
    }
    provenance_complete = [
        bool(
            memory.get("session_id")
            and memory.get("dia_ids")
            and memory.get("target_qids")
            and memory.get("verbatim_spans")
            and memory.get("extraction_mode")
        )
        for memory in targeted_memories
    ]
    extraction_modes = Counter(
        str(memory.get("extraction_mode")) for memory in targeted_memories
    )
    exact_span_valid = []
    dia_id_valid = []
    for memory in targeted_memories:
        turns = session_turns.get(str(memory.get("session_id") or ""), [])
        source = "\n".join(str(turn.get("text") or "") for turn in turns)
        valid_ids = {
            str(turn.get("dia_id") or "").upper()
            for turn in turns
            if turn.get("dia_id")
        }
        exact_span_valid.append(bool(memory.get("verbatim_spans")) and all(
            span in source for span in memory.get("verbatim_spans") or []
        ))
        dia_id_valid.append(bool(memory.get("dia_ids")) and all(
            str(dia_id).upper() in valid_ids
            for dia_id in memory.get("dia_ids") or []
        ))

    cache = {
        "extraction_all_attempts": api_audit(
            EXP / "extraction/api_calls.jsonl"
        ),
        "control_D": api_audit(EXP / "control_D/api_calls.jsonl"),
        "targeted_D": api_audit(EXP / "targeted_D/api_calls.jsonl"),
        "interrupted_control_not_in_results": api_audit(
            EXP / "control_D/api_calls_interrupted.jsonl"
        ),
    }
    analysis = {
        "experiment": "fresh paired D vs D plus targeted evidence extraction",
        "date": "2026-09-02",
        "protocol": {
            "temperature": 0.0,
            "seed": 20260902,
            "cache_bypass": True,
            "api_concurrency": 256,
            "answer_coverage_threshold": 0.75,
            "gold_answer_in_extraction_prompt": False,
        },
        "all_queries": paired_summary(paired),
        "target_queries": paired_summary(target_rows),
        "non_target_queries": paired_summary(non_target_rows),
        "category": category,
        "target_layer_transitions": target_transitions,
        "target_failure_layer_transitions": target_failure_transitions,
        "targeted_memory_audit": {
            "target_queries": len(target_qids),
            "targeted_memories_after_dedup": len(targeted_memories),
            "target_qids_with_incremental_memory": len(target_qids & covered_qids),
            "target_qid_coverage_rate": len(target_qids & covered_qids) / len(target_qids),
            "provenance_complete": sum(provenance_complete),
            "provenance_complete_rate": (
                sum(provenance_complete) / len(provenance_complete)
            ),
            "exact_verbatim_span_valid": sum(exact_span_valid),
            "exact_verbatim_span_valid_rate": (
                sum(exact_span_valid) / len(exact_span_valid)
            ),
            "dia_id_valid": sum(dia_id_valid),
            "dia_id_valid_rate": sum(dia_id_valid) / len(dia_id_valid),
            "extraction_modes": dict(sorted(extraction_modes.items())),
        },
        "cache_audit": cache,
    }
    all_summary = analysis["all_queries"]
    context_flips = target_transitions["answer_in_context"].get(
        "false->true", 0
    )
    context_eligible = sum(
        count for transition, count in target_transitions["answer_in_context"].items()
        if transition.startswith("false->")
    )
    analysis["decision"] = {
        "answer_in_context_false_to_true": context_flips,
        "answer_in_context_flip_rate": (
            context_flips / context_eligible if context_eligible else 0.0
        ),
        "global_f1_non_degradation": (
            all_summary["targeted_mean_f1"] >= all_summary["control_mean_f1"]
        ),
        "global_delta_ci_excludes_zero": (
            all_summary["conversation_block_bootstrap_95_ci"][0] > 0
        ),
        "accepted": bool(
            context_flips > 0
            and all_summary["targeted_mean_f1"] >= all_summary["control_mean_f1"]
        ),
    }
    (EXP / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2)
    )

    csv_fields = [
        "qid", "sample_id", "category", "is_target", "question", "reference",
        "control_prediction", "targeted_prediction", "control_f1",
        "targeted_f1", "delta_f1", "control_failure_layer",
        "targeted_failure_layer", "control_answer_in_memory",
        "targeted_answer_in_memory", "control_answer_in_context",
        "targeted_answer_in_context", "control_answer_context_coverage",
        "targeted_answer_context_coverage",
    ]
    with (EXP / "paired_query_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in paired:
            writer.writerow({
                "qid": row["qid"],
                "sample_id": row["sample_id"],
                "category": row["category"],
                "is_target": row["is_target"],
                "question": row["question"],
                "reference": row["reference"],
                "control_prediction": row["control_prediction"],
                "targeted_prediction": row["targeted_prediction"],
                "control_f1": row["control_f1"],
                "targeted_f1": row["targeted_f1"],
                "delta_f1": row["delta_f1"],
                "control_failure_layer": row["control_layer"]["failure_layer"],
                "targeted_failure_layer": row["targeted_layer"]["failure_layer"],
                "control_answer_in_memory": row["control_layer"]["answer_in_memory"],
                "targeted_answer_in_memory": row["targeted_layer"]["answer_in_memory"],
                "control_answer_in_context": row["control_layer"]["answer_in_context"],
                "targeted_answer_in_context": row["targeted_layer"]["answer_in_context"],
                "control_answer_context_coverage": row["control_layer"]["answer_context_coverage"],
                "targeted_answer_context_coverage": row["targeted_layer"]["answer_context_coverage"],
            })

    report = f"""# Targeted Extraction Paired Fresh Experiment

Date: 2026-09-02  
Dataset: full LoCoMo, 1,986 QA  
Control: Arm D memories and Arm D category-conditioned configuration  
Treatment: identical configuration plus failure-driven targeted evidence memories  
Protocol: temperature 0, seed 20260902, cache bypass, API concurrency 256

## Primary Result

| Scope | n | Control F1 | Targeted F1 | Delta | Conversation-block 95% CI | + / - / = |
|---|---:|---:|---:|---:|---:|---:|
| All queries | {all_summary['n']} | {all_summary['control_mean_f1']:.6f} | {all_summary['targeted_mean_f1']:.6f} | {all_summary['mean_delta_f1']:+.6f} | [{all_summary['conversation_block_bootstrap_95_ci'][0]:+.6f}, {all_summary['conversation_block_bootstrap_95_ci'][1]:+.6f}] | {all_summary['positive']} / {all_summary['negative']} / {all_summary['zero']} |
| Target queries | {analysis['target_queries']['n']} | {analysis['target_queries']['control_mean_f1']:.6f} | {analysis['target_queries']['targeted_mean_f1']:.6f} | {analysis['target_queries']['mean_delta_f1']:+.6f} | [{analysis['target_queries']['conversation_block_bootstrap_95_ci'][0]:+.6f}, {analysis['target_queries']['conversation_block_bootstrap_95_ci'][1]:+.6f}] | {analysis['target_queries']['positive']} / {analysis['target_queries']['negative']} / {analysis['target_queries']['zero']} |
| Non-target queries | {analysis['non_target_queries']['n']} | {analysis['non_target_queries']['control_mean_f1']:.6f} | {analysis['non_target_queries']['targeted_mean_f1']:.6f} | {analysis['non_target_queries']['mean_delta_f1']:+.6f} | [{analysis['non_target_queries']['conversation_block_bootstrap_95_ci'][0]:+.6f}, {analysis['non_target_queries']['conversation_block_bootstrap_95_ci'][1]:+.6f}] | {analysis['non_target_queries']['positive']} / {analysis['non_target_queries']['negative']} / {analysis['non_target_queries']['zero']} |

## Layer-Metric Gate

- Target answer-in-context false->true: {context_flips}/{context_eligible} ({analysis['decision']['answer_in_context_flip_rate']:.1%})
- Target answer-in-memory transitions: `{json.dumps(target_transitions['answer_in_memory'], sort_keys=True)}`
- Target answer-in-evidence-memory transitions: `{json.dumps(target_transitions['answer_in_evidence_memory'], sort_keys=True)}`
- Target failure-layer transitions: `{json.dumps(target_failure_transitions, sort_keys=True)}`
- Global F1 non-degradation: {analysis['decision']['global_f1_non_degradation']}
- Global delta CI excludes zero: {analysis['decision']['global_delta_ci_excludes_zero']}
- Acceptance decision: **{'PASS' if analysis['decision']['accepted'] else 'FAIL'}**

## Incremental Memory Audit

- Target queries: {len(target_qids)}
- New memories after deduplication: {len(targeted_memories)}
- Targets with at least one incremental memory: {len(target_qids & covered_qids)}/{len(target_qids)} ({len(target_qids & covered_qids) / len(target_qids):.1%})
- Memories with complete provenance: {sum(provenance_complete)}/{len(provenance_complete)} ({sum(provenance_complete) / len(provenance_complete):.1%})
- Memories with exact source spans: {sum(exact_span_valid)}/{len(exact_span_valid)} ({sum(exact_span_valid) / len(exact_span_valid):.1%})
- Memories with valid source dialogue ids: {sum(dia_id_valid)}/{len(dia_id_valid)} ({sum(dia_id_valid) / len(dia_id_valid):.1%})
- Extraction modes: `{json.dumps(dict(sorted(extraction_modes.items())), sort_keys=True)}`
- Gold answer was not included in extraction prompts.

## Cache Audit

| Phase | Calls | Success | Failed | Cached tokens | Cached-token rate | Scope |
|---|---:|---:|---:|---:|---:|---|
| Extraction, all attempts | {cache['extraction_all_attempts']['calls']} | {cache['extraction_all_attempts']['successful']} | {cache['extraction_all_attempts']['failed']} | {cache['extraction_all_attempts']['cached_tokens']} | {cache['extraction_all_attempts']['cached_token_rate']:.2%} | {','.join(cache['extraction_all_attempts']['cache_scopes'])} |
| Control D | {cache['control_D']['calls']} | {cache['control_D']['successful']} | {cache['control_D']['failed']} | {cache['control_D']['cached_tokens']} | {cache['control_D']['cached_token_rate']:.2%} | {','.join(cache['control_D']['cache_scopes'])} |
| Targeted D | {cache['targeted_D']['calls']} | {cache['targeted_D']['successful']} | {cache['targeted_D']['failed']} | {cache['targeted_D']['cached_tokens']} | {cache['targeted_D']['cached_token_rate']:.2%} | {','.join(cache['targeted_D']['cache_scopes'])} |

The interrupted {cache['interrupted_control_not_in_results']['calls']}-call control attempt is preserved separately and is not included in either arm's scores.
"""
    (EXP / "REPORT.md").write_text(report)
    print(json.dumps(analysis["decision"], indent=2))
    print(json.dumps(analysis["all_queries"], indent=2))


if __name__ == "__main__":
    main()
