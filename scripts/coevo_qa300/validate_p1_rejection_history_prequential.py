#!/usr/bin/env python3
"""P1-C prequential validation of the frozen rejection-history feature.

No outcome from the row being predicted is used to construct its feature.  At
each episode the calibration pool consists of the other seeds plus earlier
episodes from the held-out seed.  This is intentionally separate from the
post-hoc rejection-aware addendum, which remains hypothesis generation.
"""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/coevo_qa300/experience_book_offline_20260914"
OUT = ROOT / "experiments/p0_p1_completion_20260915/rejection_history"
EPISODES = EXP / "episodes.jsonl"
PREREG = ROOT / "experiments/p0_p1_completion_20260915/PREREGISTRATION.md"


def load_rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def gain(row: dict) -> float:
    return float((row.get("reward") or {}).get("gain_pp", 0.0))


def components(row: dict) -> set[str]:
    return set(row.get("action_components") or [])


def base_prediction(target: dict, calibration: list[dict]) -> tuple[float, str, int]:
    sig = target.get("action_signature")
    exact = [gain(x) for x in calibration if x.get("action_signature") == sig]
    if exact:
        return statistics.fmean(exact), "exact_signature", len(exact)
    dim = target.get("dimension")
    family = [gain(x) for x in calibration if x.get("dimension") == dim]
    if family:
        return statistics.fmean(family), "dimension_fallback", len(family)
    return 0.0, "cold_start_zero", 0


def rejection_adjustment(target: dict, history: list[dict], prediction: float) -> tuple[float, dict]:
    """Apply the preregistered feature using history available before target."""
    target_components = components(target)
    prior = []
    for old in history:
        if old.get("phase") != "theta" or old.get("accepted", False):
            continue
        overlap = len(target_components & components(old)) / max(1, len(target_components))
        if overlap >= 0.5 and gain(old) <= -0.3:
            prior.append({"episode_id": old.get("episode_id"), "gain_pp": gain(old), "overlap": overlap})
    if not prior:
        return prediction, {"active": False, "prior": []}
    mean_rejected = statistics.fmean(x["gain_pp"] for x in prior)
    adjusted = min(prediction, mean_rejected)
    return adjusted, {"active": True, "prior": prior, "mean_rejected_gain_pp": mean_rejected}


def main() -> None:
    episodes = load_rows(EPISODES)
    # The frozen book contains mixed datasets; this validation is restricted to
    # the same full-LoCoMo episodes used by the LOO predictions.
    episodes = [x for x in episodes if x.get("dataset") == "locomo_full"]
    seeds = sorted({str(x.get("seed")) for x in episodes})
    rows = []
    for heldout in seeds:
        ordered = sorted([x for x in episodes if str(x.get("seed")) == heldout], key=lambda x: (int(x.get("round", 0)), x.get("episode_id", "")))
        history: list[dict] = []
        for target in ordered:
            calibration = [x for x in episodes if str(x.get("seed")) != heldout] + list(history)
            base, source, n = base_prediction(target, calibration)
            adjusted, feature = rejection_adjustment(target, history, base)
            actual = gain(target)
            rows.append({
                "held_out_seed": heldout, "episode_id": target.get("episode_id"),
                "round": target.get("round"), "action_signature": target.get("action_signature"),
                "base_prediction_pp": base, "adjusted_prediction_pp": adjusted,
                "prediction_source": source, "training_examples": n,
                "actual_gain_pp": actual, "base_direction_correct": (base > 0) == (actual > 0),
                "adjusted_direction_correct": (adjusted > 0) == (actual > 0),
                "base_absolute_error_pp": abs(base - actual),
                "adjusted_absolute_error_pp": abs(adjusted - actual),
                "feature": feature,
            })
            history.append(target)

    def summary(key: str) -> dict:
        vals = [x for x in rows]
        return {
            "direction_correct": sum(x[f"{key}_direction_correct"] for x in vals),
            "n": len(vals),
            "accuracy": sum(x[f"{key}_direction_correct"] for x in vals) / max(1, len(vals)),
            "mae_pp": statistics.fmean(x[f"{key}_absolute_error_pp"] for x in vals),
        }

    changed = [x for x in rows if x["base_prediction_pp"] != x["adjusted_prediction_pp"]]
    report = {
        "status": "completed", "experiment": "p1_c_rejection_history_prequential",
        "provider_calls": 0, "protocol": "prequential; feature fixed before each held-out outcome",
        "rule": {
            "exact_signature_blacklist_after_one_substantive_reject": True,
            "overlap_fraction": 0.5, "rejected_gain_threshold_pp": -0.3,
            "adjustment": "min(base_prediction, mean prior overlapping rejected gain)",
        },
        "base": summary("base"), "rejection_aware": summary("adjusted"),
        "changed_rows": len(changed),
        "wrong_to_correct": sum((not x["base_direction_correct"]) and x["adjusted_direction_correct"] for x in rows),
        "correct_to_wrong": sum(x["base_direction_correct"] and (not x["adjusted_direction_correct"]) for x in rows),
        "claim_boundary": "Prequential validation only; no online policy or counterfactual optimality claim.",
        "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "freeze_manifest.json").write_text(json.dumps({
        "experiment": "p1_c_rejection_history_prequential", "provider_calls_before_run": 0,
        "files": {"episodes": str(EPISODES.relative_to(ROOT)), "episodes_sha256": __import__("hashlib").sha256(EPISODES.read_bytes()).hexdigest(),
                   "preregistration": str(PREREG.relative_to(ROOT)), "preregistration_sha256": __import__("hashlib").sha256(PREREG.read_bytes()).hexdigest()},
    }, indent=2) + "\n")
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# P1-C rejection-history prequential validation", "", "Provider calls: **0**", "", "| Predictor | Correct direction | N | Accuracy | MAE (pp) |", "|---|---:|---:|---:|---:|"]
    for label, key in (("Base", "base"), ("Rejection-aware", "adjusted")):
        s = report["base" if key == "base" else "rejection_aware"]
        lines.append(f"| {label} | {s['direction_correct']} | {s['n']} | {100*s['accuracy']:.1f}% | {s['mae_pp']:.2f} |")
    lines += ["", f"Changed rows: {len(changed)}; wrong→correct: {report['wrong_to_correct']}; correct→wrong: {report['correct_to_wrong']}.", "", report["claim_boundary"]]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: report[k] for k in ("base", "rejection_aware", "changed_rows", "wrong_to_correct", "correct_to_wrong")}, indent=2))


if __name__ == "__main__":
    main()
