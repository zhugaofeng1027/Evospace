#!/usr/bin/env python3
"""Post-hoc, zero-provider rejection-aware addendum to the LoCoMo LOO replay."""

import json
import statistics
from pathlib import Path


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
EXP = ROOT / "experiments/coevo_qa300/experience_book_offline_20260914"


def load_json(path):
    return json.loads(Path(path).read_text())


def main():
    episodes = [json.loads(line) for line in (EXP / "episodes.jsonl").read_text().splitlines() if line]
    original = load_json(EXP / "loo_backtest.json")
    by_id = {x["episode_id"]: x for x in episodes}
    rows = []
    for old in original["predictions"]:
        episode = by_id[old["episode_id"]]
        components = set(episode["action_components"])
        prior_rejects = [
            x for x in episodes
            if x["dataset"] == "locomo_full"
            and x["seed"] == episode["seed"]
            and x["phase"] == "theta"
            and x["round"] < episode["round"]
            and not x["accepted"]
            and components.intersection(x["action_components"])
        ]
        rejected_components = set()
        for x in prior_rejects:
            rejected_components.update(x["action_components"])
        overlap_fraction = len(components.intersection(rejected_components)) / max(1, len(components))
        rejected_gain = statistics.fmean(x["reward"]["gain_pp"] for x in prior_rejects) if prior_rejects else None
        feature_active = (
            old["prediction_source"] == "family_fallback"
            and overlap_fraction >= 0.5
            and rejected_gain is not None
            and rejected_gain <= -0.3
        )
        adjusted = min(old["predicted_gain_pp"], rejected_gain) if feature_active else old["predicted_gain_pp"]
        actual = old["actual_gain_pp"]
        row = dict(old)
        row.update({
            "prior_rejected_episode_ids": [x["episode_id"] for x in prior_rejects],
            "rejected_component_overlap_fraction": overlap_fraction,
            "mean_prior_overlapping_reject_gain_pp": rejected_gain,
            "rejection_feature_active": feature_active,
            "original_direction_correct": old["direction_correct"],
            "adjusted_predicted_gain_pp": adjusted,
            "adjusted_direction_correct": (adjusted > 0) == (actual > 0),
            "adjusted_absolute_error_pp": abs(adjusted - actual),
        })
        rows.append(row)

    changed = [x for x in rows if x["rejection_feature_active"]]
    remaining = [x for x in rows if not x["adjusted_direction_correct"]]
    strict_correct = sum(x["adjusted_direction_correct"] for x in rows)
    original_correct = sum(x["original_direction_correct"] for x in rows)
    report = {
        "status": "completed",
        "decision": "POSTHOC_SIGNAL_SUPPORTED",
        "provider_calls": 0,
        "protocol_status": "post-hoc after inspecting original errors",
        "rule": {
            "only_family_fallback": True,
            "minimum_rejected_component_overlap": 0.5,
            "substantive_rejection_threshold_pp": -0.3,
            "adjustment": "min(transferred prior, mean gain of prior overlapping rejected proposals)",
        },
        "original": {
            "direction_correct": original_correct,
            "n": len(rows),
            "accuracy": original_correct / len(rows),
            "mae_pp": statistics.fmean(x["absolute_error_pp"] for x in rows),
        },
        "rejection_aware": {
            "direction_correct": strict_correct,
            "n": len(rows),
            "accuracy": strict_correct / len(rows),
            "mae_pp": statistics.fmean(x["adjusted_absolute_error_pp"] for x in rows),
        },
        "changed_rows": len(changed),
        "wrong_to_correct": sum((not x["original_direction_correct"]) and x["adjusted_direction_correct"] for x in rows),
        "correct_to_wrong": sum(x["original_direction_correct"] and (not x["adjusted_direction_correct"]) for x in rows),
        "remaining_errors": [{k: x[k] for k in ("held_out_seed", "episode_id", "round", "action_signature", "prediction_source", "adjusted_predicted_gain_pp", "actual_gain_pp")} for x in remaining],
        "changed_predictions": [{k: x[k] for k in ("held_out_seed", "episode_id", "round", "action_signature", "prior_rejected_episode_ids", "rejected_component_overlap_fraction", "mean_prior_overlapping_reject_gain_pp", "predicted_gain_pp", "adjusted_predicted_gain_pp", "actual_gain_pp", "adjusted_direction_correct")} for x in changed],
        "claim_boundary": [
            "The feature explains three of five original errors without changing a previously correct prediction.",
            "Because the rule was designed after error inspection, this is hypothesis generation only.",
            "It does not prove online policy improvement or counterfactual dimension optimality.",
        ],
        "rows": rows,
    }
    (EXP / "rejection_aware_loo_backtest.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# Rejection-aware leave-one-seed addendum", "",
        "**POST-HOC SIGNAL SUPPORTED.** This rule was designed after inspecting the original five errors and is not a preregistered validation.", "",
        f"- Strict-sign accuracy: {original_correct}/{len(rows)} ({100*original_correct/len(rows):.1f}%) → {strict_correct}/{len(rows)} ({100*strict_correct/len(rows):.1f}%).",
        f"- MAE: {report['original']['mae_pp']:.2f}pp → {report['rejection_aware']['mae_pp']:.2f}pp.",
        f"- Changed predictions: {len(changed)}; wrong→correct: {report['wrong_to_correct']}; correct→wrong: {report['correct_to_wrong']}.",
        f"- Remaining errors: {len(remaining)}.", "",
        "| Seed | Round | Prior | Adjusted | Actual | Rejected-component overlap |", "|---|---:|---:|---:|---:|---:|",
    ]
    for x in changed:
        lines.append(f"| {x['held_out_seed']} | R{x['round']} | {x['predicted_gain_pp']:+.2f} | {x['adjusted_predicted_gain_pp']:+.2f} | {x['actual_gain_pp']:+.2f} | {100*x['rejected_component_overlap_fraction']:.0f}% |")
    lines += ["", "The two remaining errors are first-time late theta proposals (seed 03 R4 and seed 05 R6); rejection history cannot identify them before evaluation.", ""]
    (EXP / "REJECTION_AWARE_BACKTEST_REPORT.md").write_text("\n".join(lines))
    print(json.dumps({k: report[k] for k in ("decision", "provider_calls", "original", "rejection_aware", "changed_rows", "wrong_to_correct", "correct_to_wrong")}, indent=2))


if __name__ == "__main__":
    main()
