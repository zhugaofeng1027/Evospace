#!/usr/bin/env python3
"""Analyze Scaffold-evolution outputs with paired future-query statistics."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolvemem.scaffold_evolution import write_json


def _quantile(values: list[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def paired_bootstrap(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    seed: int = 0,
    rounds: int = 2000,
) -> dict[str, Any]:
    candidate_rows = {str(row["qid"]): row for row in candidate["evaluations"]["future_test"]["per_query"]}
    baseline_rows = {str(row["qid"]): row for row in baseline["evaluations"]["future_test"]["per_query"]}
    common = sorted(set(candidate_rows) & set(baseline_rows))
    deltas = [float(candidate_rows[qid]["score"]) - float(baseline_rows[qid]["score"]) for qid in common]
    if not deltas:
        return {"n": 0, "mean_delta": 0.0, "ci95": [0.0, 0.0], "qids": []}
    rng = random.Random(seed)
    samples = []
    for _ in range(max(1, rounds)):
        samples.append(mean(rng.choice(deltas) for _ in deltas))
    return {
        "n": len(deltas),
        "mean_delta": mean(deltas),
        "ci95": [_quantile(samples, 0.025), _quantile(samples, 0.975)],
        "qids": common,
        "positive_fraction": sum(delta > 0 for delta in deltas) / len(deltas),
        "harm_fraction": sum(delta < 0 for delta in deltas) / len(deltas),
    }


def _load_results(directory: Path) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.glob("*.json")):
        if path.name in {"run_manifest.json", "analysis.json"}:
            continue
        payload = json.loads(path.read_text())
        strategy = payload.get("strategy")
        if strategy:
            results[str(strategy)] = payload
    if not results:
        raise SystemExit(f"no strategy JSON files found in {directory}")
    return results


def analyze(results: dict[str, dict[str, Any]], *, baseline_name: str, seed: int, bootstrap_rounds: int) -> dict[str, Any]:
    if baseline_name not in results:
        raise SystemExit(f"baseline strategy {baseline_name!r} not found; available={sorted(results)}")
    baseline = results[baseline_name]
    strategies: dict[str, Any] = {}
    for name, result in sorted(results.items()):
        future = result["evaluations"]["future_test"]
        strategies[name] = {
            "future": {
                key: future[key]
                for key in ("n", "mean_score", "baseline_mean", "gain", "harm_rate", "total_cost", "mean_cost", "route_usage")
            },
            "counts": result["counts"],
            "final_scaffold": [route["route_key"] for route in result["final_scaffold"]],
            "rejected_routes": result.get("rejected_routes", []),
        }
    comparisons = {}
    for name, result in sorted(results.items()):
        if name == baseline_name:
            continue
        comparisons[f"{name}_vs_{baseline_name}"] = paired_bootstrap(
            result,
            baseline,
            seed=seed,
            rounds=bootstrap_rounds,
        )
    # The central causal question is whether autonomous promotion adds value
    # beyond manually making the positive route available at time zero.
    if "dynamic" in results and "fixed_ours" in results:
        comparisons["dynamic_vs_fixed_ours"] = paired_bootstrap(
            results["dynamic"],
            results["fixed_ours"],
            seed=seed + 1,
            rounds=bootstrap_rounds,
        )
    return {
        "schema_version": 1,
        "protocol": "scaffold_evolution_v1",
        "baseline": baseline_name,
        "strategies": strategies,
        "comparisons": comparisons,
        "notes": [
            "Intervals are paired bootstrap intervals over untouched future-test qids.",
            "A positive dynamic-vs-fixed-EM delta shows route value; dynamic-vs-fixed-ours isolates discovery/promotion value.",
            "Promotion counts and rejected routes are process evidence, not performance metrics.",
        ],
    }


def _write_csv(path: Path, report: dict[str, Any]) -> None:
    fields = ["comparison", "n", "mean_delta", "ci95_low", "ci95_high", "positive_fraction", "harm_fraction"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, row in sorted(report["comparisons"].items()):
            ci = row.get("ci95", [0.0, 0.0])
            writer.writerow({
                "comparison": name,
                "n": row.get("n", 0),
                "mean_delta": row.get("mean_delta", 0.0),
                "ci95_low": ci[0],
                "ci95_high": ci[1],
                "positive_fraction": row.get("positive_fraction", 0.0),
                "harm_fraction": row.get("harm_fraction", 0.0),
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--baseline", default="fixed_em")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap-rounds", type=int, default=2000)
    args = parser.parse_args()
    results = _load_results(args.results_dir)
    report = analyze(
        results,
        baseline_name=args.baseline,
        seed=args.seed,
        bootstrap_rounds=args.bootstrap_rounds,
    )
    output_dir = args.output_dir or args.results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "analysis.json", report)
    _write_csv(output_dir / "analysis.csv", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
