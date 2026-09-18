"""Stable serializers for evolution results and per-round artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read non-empty JSON objects from a JSONL artifact."""
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def compact_result(
    result: Any,
    results_dir: str | Path,
    scope: str,
    unit: str,
) -> dict[str, Any]:
    """Serialize an evolution result without depending on an experiment runner."""
    results_path = Path(results_dir)
    best_rows = read_jsonl(
        results_path / f"round_{int(result.best_round)}" / "raw_results.jsonl"
    )
    return {
        "scope": scope,
        "unit": unit,
        "best_round": int(result.best_round),
        "best_f1": float(result.best_f1),
        "final_config": result.final_config,
        "total_duration": float(result.total_duration),
        "trajectory": [
            {
                "round": int(round_result.round_id),
                "f1": float(round_result.f1),
                "category_f1": {
                    str(key): float(value)
                    for key, value in round_result.category_f1.items()
                },
                "memory_count": int(round_result.memory_count),
                "retrieval_config": round_result.retrieval_config,
                "improvements": round_result.improvements_applied,
                "evaluated_config": getattr(round_result, "evaluated_config", None),
                "proposed_next_config": getattr(
                    round_result, "proposed_next_config", None
                ),
                "executed_action": getattr(round_result, "executed_action", None),
                "incumbent_before": getattr(round_result, "incumbent_before", None),
                "incumbent_after": getattr(round_result, "incumbent_after", None),
                "gate_passed": getattr(round_result, "gate_passed", None),
                "state_committed": getattr(round_result, "state_committed", None),
                "promotion_label": getattr(round_result, "promotion_label", None),
                "evaluation_curves": getattr(round_result, "evaluation_curves", {}),
            }
            for round_result in result.rounds
        ],
        "best_rows": best_rows,
    }
