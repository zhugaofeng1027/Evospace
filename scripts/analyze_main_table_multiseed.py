#!/usr/bin/env python3
"""Analyze the paired three-seed A/D/D+SG-scoped main-table experiment."""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
EXP = ROOT / "exp/main result/locomo/qwen3.6-flash/evolvemem_main_table_multiseed"
SEEDS = (20260903, 20260904, 20260905)
ARMS = ("A", "D", "D_SG_SCOPED")
COMPARISONS = (
    ("D_minus_A", "D", "A"),
    ("D_SG_SCOPED_minus_D", "D_SG_SCOPED", "D"),
    ("D_SG_SCOPED_minus_A", "D_SG_SCOPED", "A"),
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip()]


def quantile(values: list[float], q: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def paired_summary(deltas: list[float]) -> dict[str, Any]:
    mean = statistics.fmean(deltas)
    sd = statistics.stdev(deltas)
    se = sd / math.sqrt(len(deltas))
    return {
        "n": len(deltas),
        "mean_delta_f1": mean,
        "paired_sd": sd,
        "paired_se": se,
        "paired_t": mean / se if se else None,
        "positive": sum(delta > 0 for delta in deltas),
        "negative": sum(delta < 0 for delta in deltas),
        "zero": sum(delta == 0 for delta in deltas),
    }


def hierarchical_bootstrap_ci(
    deltas_by_seed_block: dict[int, dict[str, list[float]]],
    *,
    seed: int = 20260902,
    draws: int = 10_000,
) -> list[float]:
    rng = random.Random(seed)
    seed_ids = sorted(deltas_by_seed_block)
    means = []
    for _ in range(draws):
        sampled_seeds = [rng.choice(seed_ids) for _ in seed_ids]
        seed_means = []
        for sampled_seed in sampled_seeds:
            blocks = deltas_by_seed_block[sampled_seed]
            block_ids = sorted(blocks)
            sampled_blocks = [rng.choice(block_ids) for _ in block_ids]
            values = [
                delta
                for block_id in sampled_blocks
                for delta in blocks[block_id]
            ]
            seed_means.append(statistics.fmean(values))
        means.append(statistics.fmean(seed_means))
    return [quantile(means, 0.025), quantile(means, 0.975)]


def main() -> None:
    rows: dict[int, dict[str, dict[str, dict[str, Any]]]] = {}
    summaries: dict[int, dict[str, dict[str, Any]]] = {}
    expected_qids: set[str] | None = None
    validity = {
        "passes": 0,
        "all_passes_have_1986_unique_qids": True,
        "all_api_calls_successful": True,
        "all_api_completions_nonempty": True,
        "all_ledger_seeds_match_directory": True,
        "all_temperatures_zero": True,
        "all_cache_bypass_false": True,
        "all_cache_scope_explicit_prefix": True,
    }
    cache_by_arm: dict[str, dict[str, int]] = {
        arm: defaultdict(int) for arm in ARMS
    }
    request_hashes_by_seed: dict[int, set[str]] = {
        seed: set() for seed in SEEDS
    }

    for seed in SEEDS:
        rows[seed] = {}
        summaries[seed] = {}
        for arm in ARMS:
            arm_dir = EXP / f"seed_{seed}" / arm
            query_rows = load_jsonl(arm_dir / "query_results.jsonl")
            by_qid = {str(row["qid"]): row for row in query_rows}
            if len(query_rows) != 1986 or len(by_qid) != 1986:
                validity["all_passes_have_1986_unique_qids"] = False
            if expected_qids is None:
                expected_qids = set(by_qid)
            elif set(by_qid) != expected_qids:
                raise ValueError(f"qid mismatch for seed={seed} arm={arm}")
            rows[seed][arm] = by_qid

            summary = json.loads((arm_dir / "summary.json").read_text())
            summaries[seed][arm] = summary
            api_rows = load_jsonl(arm_dir / "api_calls.jsonl")
            request_hashes_by_seed[seed].update(
                str(row["request_sha256"]) for row in api_rows
            )
            validity["passes"] += 1
            validity["all_api_calls_successful"] &= all(
                row.get("success") is True for row in api_rows
            )
            validity["all_api_completions_nonempty"] &= all(
                not bool(row.get("empty_content")) for row in api_rows
            )
            validity["all_ledger_seeds_match_directory"] &= all(
                int(row.get("seed")) == seed for row in api_rows
            )
            validity["all_temperatures_zero"] &= all(
                float(row.get("temperature")) == 0.0 for row in api_rows
            )
            validity["all_cache_bypass_false"] &= all(
                row.get("cache_bypass") is False for row in api_rows
            )
            validity["all_cache_scope_explicit_prefix"] &= all(
                row.get("cache_scope") == "explicit_prefix" for row in api_rows
            )
            for key in (
                "logical_calls",
                "provider_attempts",
                "successful_responses",
                "failed_calls",
                "empty_responses",
                "cache_control_applied_successes",
                "provider_cache_hits",
                "cached_tokens",
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "cache_creation_input_tokens",
            ):
                cache_by_arm[arm][key] += int(summary["api_cache"].get(key) or 0)

    assert expected_qids is not None
    validity["accepted"] = all(
        value is True for key, value in validity.items()
        if key not in {"passes", "accepted"}
    ) and validity["passes"] == 9

    cross_seed_hash_intersections = {
        f"{left}_{right}": len(
            request_hashes_by_seed[left] & request_hashes_by_seed[right]
        )
        for index, left in enumerate(SEEDS)
        for right in SEEDS[index + 1:]
    }
    rollout_independence = {
        "cross_seed_request_hash_intersections": cross_seed_hash_intersections,
        "cross_seed_request_hash_intersections_zero": all(
            count == 0 for count in cross_seed_hash_intersections.values()
        ),
        "per_arm_qids_with_prediction_variation_across_seeds": {},
        "per_arm_qids_with_f1_variation_across_seeds": {},
    }
    for arm in ARMS:
        rollout_independence[
            "per_arm_qids_with_prediction_variation_across_seeds"
        ][arm] = sum(
            len({str(rows[seed][arm][qid]["prediction"]) for seed in SEEDS}) > 1
            for qid in expected_qids
        )
        rollout_independence[
            "per_arm_qids_with_f1_variation_across_seeds"
        ][arm] = sum(
            len({float(rows[seed][arm][qid]["f1"]) for seed in SEEDS}) > 1
            for qid in expected_qids
        )
    validity["cross_seed_request_hash_intersections_zero"] = (
        rollout_independence["cross_seed_request_hash_intersections_zero"]
    )
    validity["accepted"] &= validity[
        "cross_seed_request_hash_intersections_zero"
    ]

    arm_results = {}
    for arm in ARMS:
        seed_means = [float(summaries[seed][arm]["mean_f1"]) for seed in SEEDS]
        arm_results[arm] = {
            "seed_mean_f1": dict(zip(map(str, SEEDS), seed_means)),
            "mean_f1": statistics.fmean(seed_means),
            "std_f1_across_seeds": statistics.stdev(seed_means),
        }

    comparison_results = {}
    for name, treatment, control in COMPARISONS:
        per_seed = {}
        deltas_by_seed_block: dict[int, dict[str, list[float]]] = {}
        seed_mean_deltas = []
        all_deltas = []
        for seed in SEEDS:
            blocks: dict[str, list[float]] = defaultdict(list)
            deltas = []
            for qid in sorted(expected_qids):
                delta = (
                    float(rows[seed][treatment][qid]["f1"])
                    - float(rows[seed][control][qid]["f1"])
                )
                deltas.append(delta)
                sample_id = str(
                    rows[seed][control][qid]["trajectory"]["input"]["sample_id"]
                )
                blocks[sample_id].append(delta)
            summary = paired_summary(deltas)
            per_seed[str(seed)] = summary
            seed_mean_deltas.append(summary["mean_delta_f1"])
            all_deltas.extend(deltas)
            deltas_by_seed_block[seed] = blocks
        pooled = paired_summary(all_deltas)
        pooled["hierarchical_seed_conversation_bootstrap_95_ci"] = (
            hierarchical_bootstrap_ci(deltas_by_seed_block)
        )
        comparison_results[name] = {
            "treatment": treatment,
            "control": control,
            "per_seed": per_seed,
            "mean_delta_across_seeds": statistics.fmean(seed_mean_deltas),
            "std_delta_across_seeds": statistics.stdev(seed_mean_deltas),
            "pooled_query_seed_pairs": pooled,
        }

    category_results = {}
    categories = sorted({
        int(rows[SEEDS[0]]["A"][qid]["category"])
        for qid in expected_qids
    })
    for category in categories:
        category_qids = [
            qid for qid in expected_qids
            if int(rows[SEEDS[0]]["A"][qid]["category"]) == category
        ]
        category_results[str(category)] = {"n": len(category_qids)}
        for arm in ARMS:
            seed_means = [
                statistics.fmean(
                    float(rows[seed][arm][qid]["f1"])
                    for qid in category_qids
                )
                for seed in SEEDS
            ]
            category_results[str(category)][arm] = {
                "mean_f1": statistics.fmean(seed_means),
                "std_f1_across_seeds": statistics.stdev(seed_means),
            }
        category_results[str(category)]["D_SG_SCOPED_minus_D"] = (
            category_results[str(category)]["D_SG_SCOPED"]["mean_f1"]
            - category_results[str(category)]["D"]["mean_f1"]
        )

    cache_results = {}
    aggregate_cache: dict[str, int] = defaultdict(int)
    for arm, counts in cache_by_arm.items():
        eligible = counts["cache_control_applied_successes"]
        prompt_tokens = counts["prompt_tokens"]
        cache_results[arm] = dict(counts) | {
            "provider_cache_hit_rate": (
                counts["provider_cache_hits"] / eligible if eligible else None
            ),
            "cached_token_rate": (
                counts["cached_tokens"] / prompt_tokens if prompt_tokens else None
            ),
        }
        for key, value in counts.items():
            aggregate_cache[key] += value
    cache_results["ALL"] = dict(aggregate_cache) | {
        "provider_cache_hit_rate": (
            aggregate_cache["provider_cache_hits"]
            / aggregate_cache["cache_control_applied_successes"]
        ),
        "cached_token_rate": (
            aggregate_cache["cached_tokens"] / aggregate_cache["prompt_tokens"]
        ),
    }

    analysis = {
        "experiment": "A/D/D+SG-scoped full-LoCoMo three-seed main table",
        "date": "2026-09-02",
        "seeds": list(SEEDS),
        "queries_per_pass": len(expected_qids),
        "arm_results": arm_results,
        "comparisons": comparison_results,
        "category_results": category_results,
        "cache_audit": cache_results,
        "rollout_independence_audit": rollout_independence,
        "validity_audit": validity,
    }
    (EXP / "analysis.json").write_text(json.dumps(analysis, indent=2))

    with (EXP / "paired_query_results.csv").open("w", newline="") as handle:
        fields = [
            "seed", "qid", "sample_id", "category", "a_f1", "d_f1",
            "d_sg_scoped_f1", "d_minus_a", "d_sg_scoped_minus_d",
            "d_sg_scoped_minus_a",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for seed in SEEDS:
            for qid in sorted(expected_qids):
                a = float(rows[seed]["A"][qid]["f1"])
                d = float(rows[seed]["D"][qid]["f1"])
                sg = float(rows[seed]["D_SG_SCOPED"][qid]["f1"])
                writer.writerow({
                    "seed": seed,
                    "qid": qid,
                    "sample_id": rows[seed]["A"][qid]["trajectory"]["input"]["sample_id"],
                    "category": rows[seed]["A"][qid]["category"],
                    "a_f1": a,
                    "d_f1": d,
                    "d_sg_scoped_f1": sg,
                    "d_minus_a": d - a,
                    "d_sg_scoped_minus_d": sg - d,
                    "d_sg_scoped_minus_a": sg - a,
                })

    with (EXP / "main_table.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["arm", "mean_f1", "std_f1_across_seeds", *map(str, SEEDS)],
        )
        writer.writeheader()
        for arm in ARMS:
            result = arm_results[arm]
            writer.writerow({
                "arm": arm,
                "mean_f1": result["mean_f1"],
                "std_f1_across_seeds": result["std_f1_across_seeds"],
                **result["seed_mean_f1"],
            })

    def fmt_arm(arm: str) -> str:
        result = arm_results[arm]
        return f"{result['mean_f1']:.6f} +/- {result['std_f1_across_seeds']:.6f}"

    report = f"""# Three-Seed Main Table: A vs D vs D+SG-Scoped

Date: 2026-09-02  
Dataset: full LoCoMo, 1,986 QA per pass  
Seeds: {', '.join(map(str, SEEDS))}  
Protocol: temperature 0, paired seed within each arm, provider prompt-prefix cache enabled, API concurrency 256

## Main Result

| System | Seed 20260903 | Seed 20260904 | Seed 20260905 | Mean +/- SD |
|---|---:|---:|---:|---:|
| A | {arm_results['A']['seed_mean_f1']['20260903']:.6f} | {arm_results['A']['seed_mean_f1']['20260904']:.6f} | {arm_results['A']['seed_mean_f1']['20260905']:.6f} | {fmt_arm('A')} |
| D | {arm_results['D']['seed_mean_f1']['20260903']:.6f} | {arm_results['D']['seed_mean_f1']['20260904']:.6f} | {arm_results['D']['seed_mean_f1']['20260905']:.6f} | {fmt_arm('D')} |
| **D+SG-scoped** | {arm_results['D_SG_SCOPED']['seed_mean_f1']['20260903']:.6f} | {arm_results['D_SG_SCOPED']['seed_mean_f1']['20260904']:.6f} | {arm_results['D_SG_SCOPED']['seed_mean_f1']['20260905']:.6f} | **{fmt_arm('D_SG_SCOPED')}** |

## Paired Improvements

| Comparison | Mean delta +/- SD across seeds | Hierarchical 95% CI |
|---|---:|---:|
| D - A | {comparison_results['D_minus_A']['mean_delta_across_seeds']:+.6f} +/- {comparison_results['D_minus_A']['std_delta_across_seeds']:.6f} | [{comparison_results['D_minus_A']['pooled_query_seed_pairs']['hierarchical_seed_conversation_bootstrap_95_ci'][0]:+.6f}, {comparison_results['D_minus_A']['pooled_query_seed_pairs']['hierarchical_seed_conversation_bootstrap_95_ci'][1]:+.6f}] |
| D+SG-scoped - D | **{comparison_results['D_SG_SCOPED_minus_D']['mean_delta_across_seeds']:+.6f} +/- {comparison_results['D_SG_SCOPED_minus_D']['std_delta_across_seeds']:.6f}** | **[{comparison_results['D_SG_SCOPED_minus_D']['pooled_query_seed_pairs']['hierarchical_seed_conversation_bootstrap_95_ci'][0]:+.6f}, {comparison_results['D_SG_SCOPED_minus_D']['pooled_query_seed_pairs']['hierarchical_seed_conversation_bootstrap_95_ci'][1]:+.6f}]** |
| D+SG-scoped - A | **{comparison_results['D_SG_SCOPED_minus_A']['mean_delta_across_seeds']:+.6f} +/- {comparison_results['D_SG_SCOPED_minus_A']['std_delta_across_seeds']:.6f}** | **[{comparison_results['D_SG_SCOPED_minus_A']['pooled_query_seed_pairs']['hierarchical_seed_conversation_bootstrap_95_ci'][0]:+.6f}, {comparison_results['D_SG_SCOPED_minus_A']['pooled_query_seed_pairs']['hierarchical_seed_conversation_bootstrap_95_ci'][1]:+.6f}]** |

## Cache Audit

- Successful API calls: {cache_results['ALL']['successful_responses']}
- Failed API calls in formal passes: {cache_results['ALL']['failed_calls']}
- Empty completions: {cache_results['ALL']['empty_responses']}
- Provider prompt-cache hits: {cache_results['ALL']['provider_cache_hits']}/{cache_results['ALL']['cache_control_applied_successes']} ({100 * cache_results['ALL']['provider_cache_hit_rate']:.2f}%)
- Cached input-token rate: {100 * cache_results['ALL']['cached_token_rate']:.2f}%
- Cache scope: explicit prompt prefix only; completions were regenerated for every successful call.

## Rollout Independence Audit

- Cross-seed request-hash intersections: `{json.dumps(cross_seed_hash_intersections, sort_keys=True)}`
- Qids whose prediction changed across seeds: A={rollout_independence['per_arm_qids_with_prediction_variation_across_seeds']['A']}, D={rollout_independence['per_arm_qids_with_prediction_variation_across_seeds']['D']}, D+SG-scoped={rollout_independence['per_arm_qids_with_prediction_variation_across_seeds']['D_SG_SCOPED']}
- Qids whose F1 changed across seeds: A={rollout_independence['per_arm_qids_with_f1_variation_across_seeds']['A']}, D={rollout_independence['per_arm_qids_with_f1_variation_across_seeds']['D']}, D+SG-scoped={rollout_independence['per_arm_qids_with_f1_variation_across_seeds']['D_SG_SCOPED']}
- High cache hit rate reflects cached input-prefix tokens, not reused completions.

## Category Results

| Category | n | A | D | D+SG-scoped | D+SG-scoped - D |
|---|---:|---:|---:|---:|---:|
| Cat1 | {category_results['1']['n']} | {category_results['1']['A']['mean_f1']:.6f} | {category_results['1']['D']['mean_f1']:.6f} | {category_results['1']['D_SG_SCOPED']['mean_f1']:.6f} | {category_results['1']['D_SG_SCOPED_minus_D']:+.6f} |
| Cat2 | {category_results['2']['n']} | {category_results['2']['A']['mean_f1']:.6f} | {category_results['2']['D']['mean_f1']:.6f} | {category_results['2']['D_SG_SCOPED']['mean_f1']:.6f} | {category_results['2']['D_SG_SCOPED_minus_D']:+.6f} |
| Cat3 | {category_results['3']['n']} | {category_results['3']['A']['mean_f1']:.6f} | {category_results['3']['D']['mean_f1']:.6f} | {category_results['3']['D_SG_SCOPED']['mean_f1']:.6f} | {category_results['3']['D_SG_SCOPED_minus_D']:+.6f} |
| Cat4 | {category_results['4']['n']} | {category_results['4']['A']['mean_f1']:.6f} | {category_results['4']['D']['mean_f1']:.6f} | {category_results['4']['D_SG_SCOPED']['mean_f1']:.6f} | {category_results['4']['D_SG_SCOPED_minus_D']:+.6f} |
| Cat5 | {category_results['5']['n']} | {category_results['5']['A']['mean_f1']:.6f} | {category_results['5']['D']['mean_f1']:.6f} | {category_results['5']['D_SG_SCOPED']['mean_f1']:.6f} | {category_results['5']['D_SG_SCOPED_minus_D']:+.6f} |

## Validity Audit

- Nine complete passes: {validity['passes'] == 9}
- Every pass has 1,986 unique aligned qids: {validity['all_passes_have_1986_unique_qids']}
- All formal API calls succeeded: {validity['all_api_calls_successful']}
- No empty completions: {validity['all_api_completions_nonempty']}
- Ledger seed matches each run directory: {validity['all_ledger_seeds_match_directory']}
- Cross-seed request hashes are disjoint: {validity['cross_seed_request_hash_intersections_zero']}
- Temperature is zero throughout: {validity['all_temperatures_zero']}
- Response-cache bypass is not used; explicit provider prompt cache is enabled: {validity['all_cache_bypass_false']}
- Formal batch accepted: **{validity['accepted']}**

The rejected seed-20260904 connection-failure attempt is preserved outside this formal directory and is not included in any statistic above.
"""
    (EXP / "REPORT.md").write_text(report)
    print(json.dumps({
        "arm_results": arm_results,
        "mean_deltas": {
            name: result["mean_delta_across_seeds"]
            for name, result in comparison_results.items()
        },
        "cache": cache_results["ALL"],
        "validity": validity,
    }, indent=2))


if __name__ == "__main__":
    main()
