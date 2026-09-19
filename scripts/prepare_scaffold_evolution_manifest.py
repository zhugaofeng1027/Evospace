#!/usr/bin/env python3
"""Freeze the protocol manifest for the Scaffold-evolution experiment.

This command is provider-free.  It records the route registry, temporal split
counts, candidate routes, budget/gate settings, and input hash before any
evaluation is launched.  It intentionally does not copy datasets or experiment
outputs into the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolvemem.scaffold_evolution import (
    EVOLVE_MEM_ROUTES,
    OURS_ROUTES,
    QueryRecord,
    ScaffoldRoute,
    candidate_registry,
    demo_records,
    load_query_records,
    write_json,
)


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    for child in sorted(path.rglob("*")):
        if not child.is_file() or child.is_symlink():
            continue
        digest.update(str(child.relative_to(path)).encode("utf-8"))
        digest.update(b"\0")
        with child.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _load_input(path: Path | None, use_demo: bool, seed: int) -> tuple[list[QueryRecord], str | None]:
    if use_demo:
        return demo_records(seed=seed), None
    if path is None:
        raise SystemExit("provide --input or --demo")
    return load_query_records(path), _sha256(path)


def _routes(initial: str) -> tuple[ScaffoldRoute, ...]:
    if initial == "evolvemem":
        return EVOLVE_MEM_ROUTES
    if initial == "ours":
        return OURS_ROUTES
    raise ValueError(initial)


def _parse_candidate(value: str) -> ScaffoldRoute:
    """Parse ``scope:mechanism`` or a JSON route object."""

    value = value.strip()
    if value.startswith("{"):
        return ScaffoldRoute.from_dict(json.loads(value))
    scope, mechanism = value.replace("/", ":").split(":", 1)
    return ScaffoldRoute(scope, mechanism, provenance="manifest_candidate")


def build_manifest(args: argparse.Namespace) -> dict:
    records, input_hash = _load_input(args.input, args.demo, args.seed)
    initial = _routes(args.initial_scaffold)
    candidates = tuple(args.candidate or candidate_registry(args.candidate_set))
    split_counts = Counter(record.split for record in records)
    return {
        "schema_version": 1,
        "protocol": "scaffold_evolution_v1",
        "code_commit": _git_commit(),
        "input": {
            "path": str(args.input.resolve()) if args.input else None,
            "sha256": input_hash,
            "record_count": len(records),
            "split_counts": dict(sorted(split_counts.items())),
        },
        "initial_scaffold_name": args.initial_scaffold,
        "initial_scaffold": [route.to_dict() for route in initial],
        "candidate_routes": [route.to_dict() for route in candidates],
        "strategies": ["fixed_em", "fixed_ours", "dynamic", "random"],
        "temporal_protocol": {
            "evolution_train": "proposal and router fitting only",
            "promotion_validation": "independent route acceptance gate",
            "future_test": "untouched final evaluation",
        },
        "gates": {
            "promotion_threshold": args.promotion_threshold,
            "max_harm_rate": args.max_harm_rate,
            "min_validation_support": args.min_validation_support,
            "max_proposals": args.max_proposals,
            "cost_budget": args.cost_budget,
            "experience_mode": "empty" if args.no_experience else args.experience_mode,
            "guard_enabled": not args.disable_guard,
        },
        "candidate_set": args.candidate_set,
        "seed": args.seed,
        "notes": [
            "A route is a typed (scope, mechanism) pair.",
            "Dynamic proposals read diagnosis signals but never future scores.",
            "Fixed-ours is the manual route-addition positive control.",
            "Random expansion is budget- and gate-matched to dynamic expansion.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSONL/JSON query outcome table")
    parser.add_argument("--demo", action="store_true", help="use a deterministic provider-free fixture")
    parser.add_argument("--output", type=Path, required=True, help="manifest JSON path")
    parser.add_argument("--initial-scaffold", choices=("evolvemem", "ours"), default="evolvemem")
    parser.add_argument("--candidate-set", choices=("bounded", "diagonal", "full"), default="bounded")
    parser.add_argument(
        "--experience-mode",
        choices=("diagnosis", "raw_history", "empty", "registry_priority"),
        default="diagnosis",
    )
    parser.add_argument("--candidate", action="append", type=_parse_candidate, help="route key or JSON route object; repeatable")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--promotion-threshold", type=float, default=0.0)
    parser.add_argument("--max-harm-rate", type=float, default=0.25)
    parser.add_argument("--min-validation-support", type=int, default=1)
    parser.add_argument("--max-proposals", type=int, default=1)
    parser.add_argument("--cost-budget", type=float, default=None)
    parser.add_argument("--no-experience", action="store_true", help="ignore diagnosis suggestions (ablation)")
    parser.add_argument("--disable-guard", action="store_true", help="do not enforce the harm-rate gate (ablation)")
    args = parser.parse_args()
    manifest = build_manifest(args)
    write_json(args.output, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
