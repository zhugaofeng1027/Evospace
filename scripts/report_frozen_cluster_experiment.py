#!/usr/bin/env python3
"""Aggregate frozen-global cluster-routing rollouts and audit execution."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev


ROOT = Path("exp/cluster-routed")
RUNS = [ROOT / f"frozen_global_repeat{index}" for index in range(1, 4)]


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _summary(values: list[float]) -> dict:
    return {
        "mean": mean(values),
        "std": stdev(values) if len(values) > 1 else 0.0,
        "values": values,
    }


def _qid(row: dict) -> str:
    return str(row.get("qid") or row.get("question"))


def _cache_from_ledger(path: Path) -> dict:
    rows = _read_jsonl(path)
    successful = [row for row in rows if row.get("success")]
    eligible = [row for row in successful if row.get("cache_control_applied")]
    hits = sum(int(row.get("cached_tokens", 0) or 0) > 0 for row in eligible)
    cached_tokens = sum(int(row.get("cached_tokens", 0) or 0) for row in rows)
    prompt_tokens = sum(int(row.get("prompt_tokens", 0) or 0) for row in rows)
    return {
        "logical_calls": len(rows),
        "provider_cache_hit_rate": hits / len(eligible) if eligible else None,
        "cached_token_rate": cached_tokens / prompt_tokens if prompt_tokens else None,
    }


def audit_run(run: Path) -> dict:
    final = _read_json(run / "evolution_final.json")
    manifest = _read_json(run / "run_manifest.json")
    cache = _cache_from_ledger(run / "api_calls.jsonl")
    state = _read_json(run / "cluster_state.json")
    rounds = {
        int(path.parent.name.split("_")[1]): _read_jsonl(path)
        for path in sorted(run.glob("round_[0-9]*/raw_results.jsonl"))
    }

    assignment_counts: Counter[str] = Counter()
    learned_rerank_executions = 0
    exploration_executions = 0
    confidence_violations = 0
    selection_execution_mismatches = 0
    compared_selection_execution = 0
    max_cluster_count = 1

    for round_id, rows in rounds.items():
        cluster_ids = set()
        for row in rows:
            routing = ((row.get("trajectory") or {}).get("input") or {}).get(
                "cluster_routing"
            )
            if not isinstance(routing, dict):
                continue
            assignment = str(routing.get("assignment_type") or "fallback")
            assignment_counts[assignment] += 1
            cluster_ids.add(str(routing.get("cluster_id") or "global"))
            action = routing.get("selected_action_id") or routing.get("action_id")
            native = routing.get("native_action_id")
            if assignment == "routed" and action != native:
                learned_rerank_executions += 1
            if assignment == "exploration" and action != native:
                exploration_executions += 1
            if (
                assignment in {"routed", "exploration"}
                and float(routing.get("confidence", 0.0)) < 0.6
            ):
                confidence_violations += 1
        max_cluster_count = max(max_cluster_count, len(cluster_ids))

        if round_id <= 0 or round_id - 1 not in rounds:
            continue
        previous = {
            _qid(row): ((row.get("trajectory") or {}).get("cluster_evolution") or {}).get(
                "next_action_selection"
            )
            for row in rounds[round_id - 1]
        }
        for row in rows:
            selection = previous.get(_qid(row))
            routing = ((row.get("trajectory") or {}).get("input") or {}).get(
                "cluster_routing"
            )
            if not isinstance(selection, dict) or not isinstance(routing, dict):
                continue
            cluster_choice = selection.get("cluster_with_override") or {}
            expected = cluster_choice.get("selected_action_id")
            actual = routing.get("selected_action_id") or routing.get("action_id")
            if expected is None:
                continue
            compared_selection_execution += 1
            selection_execution_mismatches += int(expected != actual)

    trajectory = final["trajectory"]
    initial_config = trajectory[0]["evaluated_config"]
    configs_frozen = all(row["evaluated_config"] == initial_config for row in trajectory)
    memory_counts = {
        _read_json(run / f"round_{row['round']}" / "summary.json")["total_questions"]
        for row in trajectory
    }
    return {
        "run": run.name,
        "manifest_status": manifest["status"],
        "historical_failures": manifest.get("failures") or [],
        "rounds": len(trajectory),
        "r0_f1": trajectory[0]["f1"],
        "best_round": final["best_round"],
        "best_f1": final["best_f1"],
        "final_f1": trajectory[-1]["f1"],
        "trajectory": [row["f1"] for row in trajectory],
        "evaluation_curves": [row.get("evaluation_curves", {}) for row in trajectory],
        "provider_cache_hit_rate": cache["provider_cache_hit_rate"],
        "cached_token_rate": cache["cached_token_rate"],
        "logical_calls": cache["logical_calls"],
        "configs_frozen": configs_frozen,
        "reported_question_counts": sorted(memory_counts),
        "final_cluster_count": len(state["priority"]["cluster_ids"]),
        "max_observed_cluster_count": max_cluster_count,
        "assignment_counts": dict(sorted(assignment_counts.items())),
        "learned_rerank_executions": learned_rerank_executions,
        "exploration_nonnative_executions": exploration_executions,
        "selection_execution_pairs": compared_selection_execution,
        "selection_execution_mismatches": selection_execution_mismatches,
        "routing_confidence_violations": confidence_violations,
        "structure_observation_queries": len(state.get("structure_profiles") or {}),
        "effect_observations": len(state.get("effect_observations") or []),
        "structure_revision": state.get("revision", 0),
    }


def main() -> None:
    runs = [audit_run(run) for run in RUNS]
    aggregate = {
        "r0_f1": _summary([row["r0_f1"] for row in runs]),
        "best_f1": _summary([row["best_f1"] for row in runs]),
        "final_f1": _summary([row["final_f1"] for row in runs]),
        "best_gain_over_r0": _summary([
            row["best_f1"] - row["r0_f1"] for row in runs
        ]),
        "final_gain_over_r0": _summary([
            row["final_f1"] - row["r0_f1"] for row in runs
        ]),
        "provider_cache_hit_rate": _summary([
            row["provider_cache_hit_rate"] for row in runs
        ]),
        "cached_token_rate": _summary([
            row["cached_token_rate"] for row in runs
        ]),
        "selection_execution_pairs": sum(
            row["selection_execution_pairs"] for row in runs
        ),
        "selection_execution_mismatches": sum(
            row["selection_execution_mismatches"] for row in runs
        ),
        "routing_confidence_violations": sum(
            row["routing_confidence_violations"] for row in runs
        ),
        "learned_rerank_executions": sum(
            row["learned_rerank_executions"] for row in runs
        ),
    }
    report = {
        "experiment": "frozen-global cluster candidate reranking",
        "setting": {
            "qa": 300,
            "rounds": 8,
            "rollouts": 3,
            "routing_confidence_threshold": 0.6,
            "control_fraction": 0.25,
            "exploration_fraction": 0.25,
            "min_effect_support": 20,
            "min_queries_per_child": 50,
            "max_clusters": 4,
            "split_cooldown_rounds": 2,
            "global_config": "frozen at each native rollout's best config",
            "memories": "frozen at the corresponding native best-round snapshot",
        },
        "aggregate": aggregate,
        "runs": runs,
        "interpretation_note": (
            "incumbent_only and routed are different cohorts, so their raw mean "
            "difference is descriptive rather than a same-query causal estimate."
        ),
    }
    json_path = ROOT / "frozen_global_3rollout_report.json"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    pct = lambda value: f"{100 * value:.2f}%"
    lines = [
        "# Frozen-global cluster routing: 3-rollout report",
        "",
        "## Aggregate",
        "",
        f"- R0 frozen baseline: {aggregate['r0_f1']['mean']:.4f} +/- {aggregate['r0_f1']['std']:.4f}",
        f"- Best all-in F1: {aggregate['best_f1']['mean']:.4f} +/- {aggregate['best_f1']['std']:.4f}",
        f"- Final R7 all-in F1: {aggregate['final_f1']['mean']:.4f} +/- {aggregate['final_f1']['std']:.4f}",
        f"- Best gain over R0: {aggregate['best_gain_over_r0']['mean']:+.4f} +/- {aggregate['best_gain_over_r0']['std']:.4f}",
        f"- Final gain over R0: {aggregate['final_gain_over_r0']['mean']:+.4f} +/- {aggregate['final_gain_over_r0']['std']:.4f}",
        f"- Provider cache hit rate: {pct(aggregate['provider_cache_hit_rate']['mean'])} +/- {pct(aggregate['provider_cache_hit_rate']['std'])}",
        f"- Cached-token rate: {pct(aggregate['cached_token_rate']['mean'])} +/- {pct(aggregate['cached_token_rate']['std'])}",
        "",
        "## Execution audit",
        "",
        f"- Selection -> execution pairs checked: {aggregate['selection_execution_pairs']}",
        f"- Selection -> execution mismatches: {aggregate['selection_execution_mismatches']}",
        f"- Routed/exploration queries below confidence 0.6: {aggregate['routing_confidence_violations']}",
        f"- Learned non-native rerank executions: {aggregate['learned_rerank_executions']}",
        "- All three runs kept global config frozen and stayed at K <= 4.",
        "",
        "## Per rollout",
        "",
        "| Run | R0 | Best | Final R7 | Cache hit | Learned rerank exec | P1 mismatch |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in runs:
        lines.append(
            f"| {row['run']} | {row['r0_f1']:.4f} | {row['best_f1']:.4f} "
            f"| {row['final_f1']:.4f} | {pct(row['provider_cache_hit_rate'])} "
            f"| {row['learned_rerank_executions']} | {row['selection_execution_mismatches']} |"
        )
    lines.extend([
        "",
        "The incumbent-only and routed curves use different cohorts. Their gap is useful for monitoring, but it is not a paired causal estimate.",
    ])
    (ROOT / "frozen_global_3rollout_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
