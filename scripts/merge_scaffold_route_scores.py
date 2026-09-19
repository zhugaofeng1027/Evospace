#!/usr/bin/env python3
"""Merge per-route frozen evaluator outputs into the Scaffold score table.

The script is intentionally format-tolerant at the edge (``score``, ``f1``,
``primary``, or ``accuracy`` are accepted) but strict about query identity:
duplicate qids and missing route rows are errors.  It does not run a model and
does not copy the source files into the output.

Example:

    python scripts/merge_scaffold_route_scores.py \
      --baseline baseline.jsonl \
      --route query:memory=query_memory.jsonl \
      --route query:retrieval=query_retrieval.jsonl \
      --output frozen_scores.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolvemem.scaffold_evolution import normalize_route_key, write_json


def _rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        loaded = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        payload = json.loads(path.read_text())
        loaded = payload.get("records", payload) if isinstance(payload, dict) else payload
    if not isinstance(loaded, list):
        raise TypeError(f"{path} must contain a JSON list or JSONL rows")
    return [dict(row) for row in loaded]


def _qid(row: dict[str, Any], path: Path) -> str:
    value = row.get("qid") or row.get("query_id") or row.get("id")
    if value is None or not str(value).strip():
        raise ValueError(f"{path}: row has no qid/query_id/id")
    return str(value)


def _score(row: dict[str, Any], path: Path) -> float:
    for key in ("score", "baseline_score", "primary", "f1", "accuracy", "value"):
        if key in row and row[key] is not None:
            return float(row[key])
    raise ValueError(
        f"{path}: row {_qid(row, path)} has no score/baseline_score/primary/f1/accuracy"
    )


def _index(path: Path) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in _rows(path):
        qid = _qid(row, path)
        if qid in indexed:
            raise ValueError(f"{path}: duplicate qid {qid}")
        indexed[qid] = row
    return indexed


def merge_records(
    baseline_rows: Sequence[Mapping[str, Any]],
    route_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    costs: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Merge qid-aligned route outcomes without dropping baseline metadata.

    ``baseline_rows`` may already contain scores for the fixed incumbent
    routes.  Explicit ``route_rows`` are an overlay: this makes it possible to
    evaluate only newly added routes while retaining the incumbent score table.
    The function is kept pure so adapters and tests can use the same strict
    qid contract as the command-line entry point.
    """

    baseline: dict[str, Mapping[str, Any]] = {}
    for row in baseline_rows:
        qid = _qid(dict(row), Path("<baseline>"))
        if qid in baseline:
            raise ValueError(f"<baseline>: duplicate qid {qid}")
        baseline[qid] = row

    indexed_routes: dict[str, dict[str, Mapping[str, Any]]] = {}
    for raw_route, rows in route_rows.items():
        route = normalize_route_key(raw_route)
        if route in indexed_routes:
            raise ValueError(f"duplicate route argument: {route}")
        indexed: dict[str, Mapping[str, Any]] = {}
        for row in rows:
            qid = _qid(dict(row), Path(f"<{route}>"))
            if qid in indexed:
                raise ValueError(f"<{route}>: duplicate qid {qid}")
            indexed[qid] = row
        missing = sorted(set(baseline) - set(indexed))
        extra = sorted(set(indexed) - set(baseline))
        if missing or extra:
            raise ValueError(f"{route}: qid mismatch; missing={missing[:5]} extra={extra[:5]}")
        indexed_routes[route] = indexed

    merged: list[dict[str, Any]] = []
    normalized_costs: dict[str, float] = {}
    for raw_route, raw_cost in (costs or {}).items():
        route = normalize_route_key(raw_route)
        value = float(raw_cost)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"cost for {route} must be finite and non-negative")
        normalized_costs[route] = value

    for qid in sorted(baseline):
        base = baseline[qid]
        existing_scores = dict(base.get("route_scores") or base.get("scores") or {})
        route_scores: dict[str, float] = {}
        for raw_route, raw_score in existing_scores.items():
            route = normalize_route_key(raw_route)
            route_scores[route] = float(raw_score)
        for route, indexed in indexed_routes.items():
            route_scores[route] = _score(dict(indexed[qid]), Path(f"<{route}>"))

        existing_costs = dict(base.get("route_costs") or base.get("costs") or {})
        route_costs: dict[str, float] = {}
        for raw_route, raw_cost in existing_costs.items():
            route = normalize_route_key(raw_route)
            value = float(raw_cost)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"cost for {route} must be finite and non-negative")
            route_costs[route] = value
        route_costs.update(normalized_costs)

        merged.append({
            "qid": qid,
            "split": base.get("split") or base.get("partition") or "",
            "category": base.get("category") or base.get("category_id") or "",
            "failure_type": base.get("failure_type") or base.get("error_type") or "",
            "baseline_score": _score(dict(base), Path("<baseline>")),
            "route_scores": dict(sorted(route_scores.items())),
            "route_costs": dict(sorted(route_costs.items())),
            "diagnosis": dict(base.get("diagnosis") or {}),
            "metadata": dict(base.get("metadata") or {}),
        })
    return merged


def _parse_route(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("route must be <scope:mechanism>=<json/jsonl path>")
    route, path = value.split("=", 1)
    try:
        route = normalize_route_key(route)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return route, Path(path).expanduser()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--route", action="append", type=_parse_route, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cost", action="append", default=[], help="optional route=number cost metadata")
    args = parser.parse_args()

    baseline = _index(args.baseline)
    route_indexes: dict[str, dict[str, dict[str, Any]]] = {}
    for route, path in args.route:
        if route in route_indexes:
            raise SystemExit(f"duplicate route argument: {route}")
        route_indexes[route] = _index(path)
        missing = sorted(set(baseline) - set(route_indexes[route]))
        extra = sorted(set(route_indexes[route]) - set(baseline))
        if missing or extra:
            raise SystemExit(
                f"{route}: qid mismatch; missing={missing[:5]} extra={extra[:5]}"
            )

    costs: dict[str, float] = {}
    for item in args.cost:
        if "=" not in item:
            raise SystemExit(f"invalid --cost {item!r}; expected route=number")
        route, value = item.split("=", 1)
        costs[normalize_route_key(route)] = float(value)

    merged = merge_records(
        list(baseline.values()),
        {
            route: [route_indexes[route][qid] for qid in sorted(route_indexes[route])]
            for route in sorted(route_indexes)
        },
        costs=costs,
    )

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in merged))
    write_json(
        output.with_suffix(output.suffix + ".manifest.json"),
        {
            "schema_version": 1,
            "protocol": "scaffold_evolution_v1",
            "baseline": str(args.baseline.resolve()),
            "routes": {route: str(path.resolve()) for route, path in args.route},
            "qid_count": len(merged),
            "costs": costs,
        },
    )
    print(json.dumps({"output": str(output), "qid_count": len(merged), "routes": sorted(route_indexes)}, indent=2))


if __name__ == "__main__":
    main()
