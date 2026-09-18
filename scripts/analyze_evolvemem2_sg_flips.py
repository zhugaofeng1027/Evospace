#!/usr/bin/env python3
"""Analyze per-query SG answer changes for one EvolveMem-2.0 seed."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
SEED_ROOT = ROOT / "exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260903"
MEMORY_ROOT = SEED_ROOT / "memory_evolution/EvolveMem2"
OUT = SEED_ROOT / "memory_evolution/sg_flip_analysis"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def index_jsonl(path: Path) -> dict[str, dict]:
    return {row["qid"]: row for row in load_jsonl(path)}


def memory_signature(memory: dict) -> tuple:
    return (
        memory.get("content"),
        memory.get("session_id"),
        tuple(memory.get("dia_ids") or []),
    )


def exact_value(row: dict) -> float:
    return float(row.get("metrics", {}).get("exact_match") or 0.0)


def layer_value(row: dict, key: str):
    return row.get("trajectory", {}).get("layer_metrics", {}).get(key)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    changed_rows: list[dict] = []
    round_summaries: list[dict] = []

    for round_id in range(1, 5):
        shadow = index_jsonl(
            MEMORY_ROOT / f"round_{round_id}_no_change_shadow/query_results.jsonl"
        )
        candidate = index_jsonl(
            MEMORY_ROOT / f"round_{round_id}_candidate/query_results.jsonl"
        )
        targets = {
            row["qid"]: row
            for row in load_jsonl(
                MEMORY_ROOT / f"round_{round_id}_sg_scoped/targets.jsonl"
            )
        }
        additions = json.loads(
            (MEMORY_ROOT / f"round_{round_id}_sg_scoped/new_memories.json").read_text()
        )
        additions_by_signature = {
            memory_signature(memory): memory for memory in additions
        }

        counts: dict[str, Counter] = defaultdict(Counter)
        category_counts: dict[str, Counter] = defaultdict(Counter)
        failure_layer_counts: dict[str, Counter] = defaultdict(Counter)

        for qid, before in shadow.items():
            after = candidate[qid]
            before_f1 = float(before["f1"])
            after_f1 = float(after["f1"])
            delta = after_f1 - before_f1
            before_exact = exact_value(before)
            after_exact = exact_value(after)
            is_target = qid in targets
            group = "target" if is_target else "non_target"
            direction = "up" if delta > 1e-12 else "down" if delta < -1e-12 else "same"
            not_exact_to_exact = before_exact < 1.0 and after_exact == 1.0
            exact_to_not_exact = before_exact == 1.0 and after_exact < 1.0
            zero_to_positive = before_f1 == 0.0 and after_f1 > 0.0
            positive_to_zero = before_f1 > 0.0 and after_f1 == 0.0

            retrieved = (
                after.get("trajectory", {})
                .get("retrieval", {})
                .get("final_retrieved", [])
            )
            matched = [
                additions_by_signature[memory_signature(memory)]
                for memory in retrieved
                if memory_signature(memory) in additions_by_signature
            ]
            got_new_memory = bool(matched)

            counts[group][direction] += 1
            if not_exact_to_exact:
                counts[group]["not_exact_to_exact"] += 1
            if exact_to_not_exact:
                counts[group]["exact_to_not_exact"] += 1
            if zero_to_positive:
                counts[group]["zero_to_positive"] += 1
            if positive_to_zero:
                counts[group]["positive_to_zero"] += 1
            if is_target:
                counts[group][f"new_memory_retrieved_{got_new_memory}"] += 1
                counts[group][f"new_memory_{got_new_memory}_{direction}"] += 1

            category = str(before["category"])
            category_counts[category][direction] += 1
            if not_exact_to_exact:
                category_counts[category]["not_exact_to_exact"] += 1
            if exact_to_not_exact:
                category_counts[category]["exact_to_not_exact"] += 1

            source_failure_layer = targets.get(qid, {}).get("source_failure_layer")
            if source_failure_layer:
                failure_layer_counts[source_failure_layer][direction] += 1
                if not_exact_to_exact:
                    failure_layer_counts[source_failure_layer]["not_exact_to_exact"] += 1
                if exact_to_not_exact:
                    failure_layer_counts[source_failure_layer]["exact_to_not_exact"] += 1

            if direction == "same" and not not_exact_to_exact and not exact_to_not_exact:
                continue
            changed_rows.append(
                {
                    "round": round_id,
                    "qid": qid,
                    "category": category,
                    "is_sg_target": is_target,
                    "source_failure_layer": source_failure_layer or "",
                    "question": before["question"],
                    "reference": before["reference"],
                    "shadow_answer": before["prediction"],
                    "candidate_answer": after["prediction"],
                    "shadow_f1": before_f1,
                    "candidate_f1": after_f1,
                    "delta_f1": delta,
                    "shadow_exact_match": before_exact,
                    "candidate_exact_match": after_exact,
                    "not_exact_to_exact": not_exact_to_exact,
                    "exact_to_not_exact": exact_to_not_exact,
                    "zero_to_positive": zero_to_positive,
                    "positive_to_zero": positive_to_zero,
                    "new_sg_memory_retrieved": got_new_memory,
                    "matched_new_memory_count": len(matched),
                    "matched_new_memory_contents": " || ".join(
                        memory.get("content", "") for memory in matched
                    ),
                    "matched_verbatim_spans": " || ".join(
                        span
                        for memory in matched
                        for span in memory.get("verbatim_spans") or []
                    ),
                    "shadow_answer_in_memory": layer_value(before, "answer_in_memory"),
                    "candidate_answer_in_memory": layer_value(after, "answer_in_memory"),
                    "shadow_answer_in_context": layer_value(before, "answer_in_context"),
                    "candidate_answer_in_context": layer_value(after, "answer_in_context"),
                    "shadow_failure_layer": layer_value(before, "failure_layer"),
                    "candidate_failure_layer": layer_value(after, "failure_layer"),
                }
            )

        round_summaries.append(
            {
                "round": round_id,
                "target_queries": len(targets),
                "new_memories": len(additions),
                "counts": {key: dict(value) for key, value in counts.items()},
                "category_counts": {
                    key: dict(value) for key, value in sorted(category_counts.items())
                },
                "target_failure_layer_counts": {
                    key: dict(value)
                    for key, value in sorted(failure_layer_counts.items())
                },
            }
        )

    not_exact_to_exact = [row for row in changed_rows if row["not_exact_to_exact"]]
    exact_to_not_exact = [row for row in changed_rows if row["exact_to_not_exact"]]
    write_csv(OUT / "all_round_pair_changes.csv", changed_rows)
    write_csv(OUT / "not_exact_to_exact_questions.csv", not_exact_to_exact)
    write_csv(OUT / "exact_to_not_exact_questions.csv", exact_to_not_exact)
    write_csv(
        OUT / "sg_target_not_exact_to_exact_questions.csv",
        [row for row in not_exact_to_exact if row["is_sg_target"]],
    )
    write_csv(
        OUT / "sg_target_exact_to_not_exact_questions.csv",
        [row for row in exact_to_not_exact if row["is_sg_target"]],
    )

    baseline = index_jsonl(
        MEMORY_ROOT / "round_0_frozen_config_baseline/query_results.jsonl"
    )
    terminal = index_jsonl(MEMORY_ROOT / "round_5_no_op_fresh/query_results.jsonl")
    endpoint_rows: list[dict] = []
    endpoint_counts = Counter()
    for qid, before in baseline.items():
        after = terminal[qid]
        before_f1 = float(before["f1"])
        after_f1 = float(after["f1"])
        before_exact = exact_value(before)
        after_exact = exact_value(after)
        delta = after_f1 - before_f1
        direction = "up" if delta > 1e-12 else "down" if delta < -1e-12 else "same"
        endpoint_counts[direction] += 1
        endpoint_not_exact_to_exact = before_exact < 1.0 and after_exact == 1.0
        endpoint_exact_to_not_exact = before_exact == 1.0 and after_exact < 1.0
        if endpoint_not_exact_to_exact:
            endpoint_counts["not_exact_to_exact"] += 1
        if endpoint_exact_to_not_exact:
            endpoint_counts["exact_to_not_exact"] += 1
        if (
            direction == "same"
            and not endpoint_not_exact_to_exact
            and not endpoint_exact_to_not_exact
        ):
            continue
        endpoint_rows.append(
            {
                "qid": qid,
                "category": before["category"],
                "question": before["question"],
                "reference": before["reference"],
                "baseline_answer": before["prediction"],
                "terminal_answer": after["prediction"],
                "baseline_f1": before_f1,
                "terminal_f1": after_f1,
                "delta_f1": delta,
                "baseline_exact_match": before_exact,
                "terminal_exact_match": after_exact,
                "not_exact_to_exact": endpoint_not_exact_to_exact,
                "exact_to_not_exact": endpoint_exact_to_not_exact,
            }
        )
    write_csv(OUT / "baseline_to_terminal_changes.csv", endpoint_rows)
    write_csv(
        OUT / "baseline_to_terminal_not_exact_to_exact.csv",
        [row for row in endpoint_rows if row["not_exact_to_exact"]],
    )
    write_csv(
        OUT / "baseline_to_terminal_exact_to_not_exact.csv",
        [row for row in endpoint_rows if row["exact_to_not_exact"]],
    )

    target_rows = [row for row in changed_rows if row["is_sg_target"]]
    target_up = [row for row in target_rows if row["delta_f1"] > 0]
    target_down = [row for row in target_rows if row["delta_f1"] < 0]
    target_exact_up = [row for row in target_rows if row["not_exact_to_exact"]]
    target_exact_down = [row for row in target_rows if row["exact_to_not_exact"]]
    summary = {
        "definition": {
            "not_exact_to_exact": "same-round exact_match < 1 to exact_match = 1",
            "exact_to_not_exact": "same-round exact_match = 1 to exact_match < 1",
            "up_or_down": "positive or negative Token-F1 delta",
        },
        "rounds": round_summaries,
        "target_event_totals": {
            "f1_up": len(target_up),
            "f1_down": len(target_down),
            "not_exact_to_exact": len(target_exact_up),
            "exact_to_not_exact": len(target_exact_down),
            "f1_up_with_new_memory_retrieved": sum(
                bool(row["new_sg_memory_retrieved"]) for row in target_up
            ),
            "f1_down_with_new_memory_retrieved": sum(
                bool(row["new_sg_memory_retrieved"]) for row in target_down
            ),
            "not_exact_to_exact_with_new_memory_retrieved": sum(
                bool(row["new_sg_memory_retrieved"]) for row in target_exact_up
            ),
            "exact_to_not_exact_with_new_memory_retrieved": sum(
                bool(row["new_sg_memory_retrieved"]) for row in target_exact_down
            ),
        },
        "all_round_event_totals": {
            "not_exact_to_exact": len(not_exact_to_exact),
            "exact_to_not_exact": len(exact_to_not_exact),
            "unique_not_exact_to_exact_qids": len(
                {row["qid"] for row in not_exact_to_exact}
            ),
            "unique_exact_to_not_exact_qids": len(
                {row["qid"] for row in exact_to_not_exact}
            ),
        },
        "baseline_to_terminal": dict(endpoint_counts),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    report = f"""# EvolveMem-2.0 SG Question Flip Analysis

## Definitions

- Exact correction: same-round `exact_match < 1` to `exact_match = 1`.
- Exact regression: same-round `exact_match = 1` to `exact_match < 1`.
- Token-F1 changes are reported separately because LoCoMo's main metric is continuous.

## Direct SG Target Events Across R1-R4

| Event | Count | With current-round SG memory retrieved |
|---|---:|---:|
| Token-F1 increased | {len(target_up)} | {sum(bool(row['new_sg_memory_retrieved']) for row in target_up)} |
| Token-F1 decreased | {len(target_down)} | {sum(bool(row['new_sg_memory_retrieved']) for row in target_down)} |
| Not exact to exact | {len(target_exact_up)} | {sum(bool(row['new_sg_memory_retrieved']) for row in target_exact_up)} |
| Exact to not exact | {len(target_exact_down)} | {sum(bool(row['new_sg_memory_retrieved']) for row in target_exact_down)} |

The full per-question lists include question, reference, both answers, F1, failure layer,
answer-in-context state, and matched new memory/verbatim spans.

## Endpoint Description

Frozen baseline to R5 no-op terminal: {endpoint_counts['up']} F1 increases,
{endpoint_counts['down']} decreases, {endpoint_counts['same']} unchanged;
{endpoint_counts['not_exact_to_exact']} exact corrections and
{endpoint_counts['exact_to_not_exact']} exact regressions. This endpoint view includes
cross-pass generation drift and is descriptive rather than a same-round causal estimate.
"""
    (OUT / "REPORT.md").write_text(report)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote analysis to {OUT}")


if __name__ == "__main__":
    main()
