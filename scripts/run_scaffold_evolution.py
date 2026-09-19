#!/usr/bin/env python3
"""Run the provider-free Fixed-EM/Fixed-Ours/Dynamic/Random protocol.

The input is a frozen JSONL/JSON table of per-query route outcomes.  It may be
produced by a real evaluator later, but the runner itself never calls an API.
Use ``--demo`` for a deterministic sanity run.

Example:

    python scripts/run_scaffold_evolution.py --demo \
        --output-dir experiments/scaffold_evolution_smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolvemem.scaffold_evolution import (
    EVOLVE_MEM_ROUTES,
    OURS_ROUTES,
    STRATEGIES,
    ScaffoldExperimentRunner,
    ScaffoldRoute,
    candidate_registry,
    demo_records,
    load_query_records,
    run_all_strategies,
    write_json,
)


def _parse_route(value: str) -> ScaffoldRoute:
    value = value.strip()
    if value.startswith("{"):
        return ScaffoldRoute.from_dict(json.loads(value))
    scope, mechanism = value.replace("/", ":").split(":", 1)
    return ScaffoldRoute(scope, mechanism, provenance="cli_candidate")


def _write_summary_csv(path: Path, results: dict[str, dict]) -> None:
    fields = [
        "strategy",
        "future_n",
        "future_mean_score",
        "future_baseline_mean",
        "future_gain",
        "future_harm_rate",
        "future_total_cost",
        "promoted",
        "rejected",
        "final_scaffold",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for strategy in STRATEGIES:
            result = results[strategy]
            future = result["evaluations"]["future_test"]
            writer.writerow({
                "strategy": strategy,
                "future_n": future["n"],
                "future_mean_score": future["mean_score"],
                "future_baseline_mean": future["baseline_mean"],
                "future_gain": future["gain"],
                "future_harm_rate": future["harm_rate"],
                "future_total_cost": future["total_cost"],
                "promoted": result["counts"]["promoted"],
                "rejected": result["counts"]["rejected"],
                "final_scaffold": ";".join(route["route_key"] for route in result["final_scaffold"]),
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSONL/JSON frozen route-outcome table")
    parser.add_argument("--demo", action="store_true", help="use a deterministic local fixture")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--strategy", choices=("all", *STRATEGIES), default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--promotion-threshold", type=float, default=0.0)
    parser.add_argument("--max-harm-rate", type=float, default=0.25)
    parser.add_argument("--min-validation-support", type=int, default=1)
    parser.add_argument("--max-proposals", type=int, default=1)
    parser.add_argument("--cost-budget", type=float, default=None)
    parser.add_argument("--candidate-set", choices=("bounded", "diagonal", "full"), default="bounded")
    parser.add_argument(
        "--experience-mode",
        choices=("diagnosis", "raw_history", "empty", "registry_priority"),
        default="diagnosis",
        help="proposal experience source; empty is the no-experience ablation",
    )
    parser.add_argument("--no-experience", action="store_true", help="alias for --experience-mode empty")
    parser.add_argument("--disable-guard", action="store_true", help="do not enforce the harm-rate gate (ablation)")
    parser.add_argument("--candidate", action="append", type=_parse_route, help="route key or JSON route object; repeatable")
    args = parser.parse_args()

    if args.demo:
        records = demo_records(seed=args.seed)
        input_label = "demo"
    elif args.input is not None:
        records = load_query_records(args.input)
        input_label = str(args.input.resolve())
    else:
        parser.error("provide --input or --demo")

    candidates = tuple(args.candidate or candidate_registry(args.candidate_set))
    experience_mode = "empty" if args.no_experience else args.experience_mode
    if args.strategy == "all":
        results = run_all_strategies(
            records,
            seed=args.seed,
            promotion_threshold=args.promotion_threshold,
            max_harm_rate=args.max_harm_rate,
            min_validation_support=args.min_validation_support,
            max_proposals=args.max_proposals,
            cost_budget=args.cost_budget,
            experience_mode=experience_mode,
            guard_enabled=not args.disable_guard,
            candidate_routes=candidates,
        )
    else:
        initial = {
            "fixed_em": EVOLVE_MEM_ROUTES,
            "fixed_ours": OURS_ROUTES,
            "dynamic": EVOLVE_MEM_ROUTES,
            "random": EVOLVE_MEM_ROUTES,
        }[args.strategy]
        results = {
            args.strategy: ScaffoldExperimentRunner(
                strategy=args.strategy,
                initial_routes=initial,
                candidate_routes=candidates,
                seed=args.seed,
                promotion_threshold=args.promotion_threshold,
                max_harm_rate=args.max_harm_rate,
                min_validation_support=args.min_validation_support,
                max_proposals=args.max_proposals,
                cost_budget=args.cost_budget,
                experience_mode=experience_mode,
                guard_enabled=not args.disable_guard,
            ).run(records)
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for strategy, result in results.items():
        write_json(args.output_dir / f"{strategy}.json", result)
        events_path = args.output_dir / f"{strategy}.events.jsonl"
        events_path.write_text(
            "".join(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n" for event in result["registry"]["events"])
        )
    write_json(
        args.output_dir / "run_manifest.json",
        {
            "schema_version": 1,
            "protocol": "scaffold_evolution_v1",
            "input": input_label,
            "seed": args.seed,
            "strategies": list(results),
            "candidate_routes": [route.to_dict() for route in candidates],
            "settings": {
                "promotion_threshold": args.promotion_threshold,
                "max_harm_rate": args.max_harm_rate,
                "min_validation_support": args.min_validation_support,
                "max_proposals": args.max_proposals,
                "cost_budget": args.cost_budget,
                "candidate_set": args.candidate_set,
                "experience_mode": experience_mode,
                "guard_enabled": not args.disable_guard,
            },
            "note": "Provider-free protocol runner; no API calls were made.",
        },
    )
    # The analyzer accepts this compact CSV directly and can also consume the
    # per-strategy JSON files for paired bootstrap intervals.
    if args.strategy == "all":
        _write_summary_csv(args.output_dir / "summary.csv", results)
    print(json.dumps({
        strategy: {
            "future_gain": result["evaluations"]["future_test"]["gain"],
            "promoted": result["counts"]["promoted"],
            "rejected": result["counts"]["rejected"],
            "final_scaffold": [route["route_key"] for route in result["final_scaffold"]],
        }
        for strategy, result in results.items()
    }, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
