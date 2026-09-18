#!/usr/bin/env python3
"""Zero-call, prequential replay for the three-setting scheduler proposal.

This is deliberately an observational replay.  It never fabricates a
counterfactual F1 for an action that was not logged.  E0 is a state-only
policy; E1 adds only outcome history (rejections and zero-hit memory steps)
from earlier rounds of the same rollout.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


NOISE_FLOOR_PP = 1.4
LAYER_PRIORITY = ("retrieval_gap", "answer_gap", "extraction_gap")
CLASS_PRIORITY = ("theta_global", "harness_category", "memory_question")


def load_json(path: Path):
    return json.loads(path.read_text())


def load_rows(run_dir: Path, round_no: int):
    path = run_dir / "rounds" / f"r{round_no}" / "eval.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def failure_state(rows):
    zero = [row for row in rows if float(row.get("f1", 0) or 0) <= 0.0]
    layers = Counter()
    categories = Counter()
    for row in zero:
        trajectory = row.get("trajectory") or {}
        lm = trajectory.get("layer_metrics") or {}
        layer = lm.get("failure_layer") or "unknown"
        layers[layer] += 1
        categories[str(row.get("category") or row.get("qtype") or "unknown")] += 1
    total = sum(layers.values())
    layer_counts = {key: int(layers.get(key, 0)) for key in LAYER_PRIORITY}
    if total:
        layer_shares = {key: value / total for key, value in layer_counts.items()}
    else:
        layer_shares = {key: 0.0 for key in LAYER_PRIORITY}
    dominant_layer = max(
        LAYER_PRIORITY,
        key=lambda key: (layer_counts[key], -LAYER_PRIORITY.index(key)),
    )
    category_total = sum(categories.values())
    dominant_category, dominant_category_count = (categories.most_common(1)[0]
                                                   if categories else (None, 0))
    return {
        "zero_n": total,
        "layer_counts": layer_counts,
        "layer_shares": layer_shares,
        "dominant_layer": dominant_layer if total else None,
        "category_counts": dict(categories),
        "dominant_category": dominant_category,
        "dominant_category_share": (dominant_category_count / category_total
                                     if category_total else 0.0),
    }


def classify_action(summary):
    action = summary.get("action")
    components = list(summary.get("components") or [])
    if action == "memory":
        return "memory_question"
    category = [x for x in components if x.startswith("locomo_cat")]
    global_components = [x for x in components if x not in category]
    if category and not global_components:
        return "harness_category"
    if global_components and not category:
        return "theta_global"
    if category and global_components:
        return "mixed_theta_harness"
    return "theta_global"


def state_only_choice(state):
    if not state.get("zero_n"):
        return "theta_global"
    mapping = {
        "retrieval_gap": "theta_global",
        "answer_gap": "harness_category",
        "extraction_gap": "memory_question",
    }
    return mapping.get(state.get("dominant_layer"), "theta_global")


class OnlineExperience:
    """Small, auditable history used by E1.

    The replay only uses facts available before the current round.  A rejected
    action creates a class veto with a fixed noise-floor penalty.  A memory
    action with zero newly improved questions creates a memory veto.  Accepted
    class gains are retained as fallback evidence.
    """

    def __init__(self):
        self.rows = []
        self.rejected_classes = Counter()
        self.rejected_signatures = Counter()
        self.memory_zero_hit = False
        self.accepted_gain = defaultdict(list)

    def update(self, summary):
        cls = classify_action(summary)
        signature = summary.get("signature") or ""
        accepted = bool(summary.get("accepted"))
        gain = float(summary.get("realized_gain_pp") or 0.0)
        if accepted:
            self.accepted_gain[cls].append(gain)
        else:
            self.rejected_classes[cls] += 1
            self.rejected_signatures[signature] += 1
        if cls == "memory_question" and gain <= 0.0:
            self.memory_zero_hit = True
        self.rows.append({
            "round": summary.get("round"),
            "class": cls,
            "signature": signature,
            "accepted": accepted,
            "gain_pp": gain,
        })

    def choose(self, state):
        base = state_only_choice(state)
        # Experience changes the state-only choice only when the chosen class
        # has an observed failure.  This keeps E0/E1 identical before the
        # first informative event and avoids a free, preloaded prior.
        vetoed = (self.rejected_classes.get(base, 0) > 0 or
                  (base == "memory_question" and self.memory_zero_hit))
        if not vetoed:
            return base, "state_only"
        candidates = [c for c in CLASS_PRIORITY if c != base]
        usable = [c for c in candidates
                  if not (c == "memory_question" and self.memory_zero_hit)]
        if not usable:
            return base, "all_alternatives_vetoed"
        ranked = sorted(
            usable,
            key=lambda c: (
                sum(self.accepted_gain.get(c, [])) / max(1, len(self.accepted_gain.get(c, []))),
                -CLASS_PRIORITY.index(c),
            ),
            reverse=True,
        )
        return ranked[0], "rejection_history"


def replay_one(run_dir: Path):
    summaries = {}
    states = {}
    for r in range(1, 8):
        path = run_dir / "rounds" / f"r{r}" / "summary.json"
        if path.exists():
            summaries[r] = load_json(path)
        rows = load_rows(run_dir, r - 1)
        if rows:
            states[r] = failure_state(rows)

    exp = OnlineExperience()
    events = []
    for r in sorted(summaries):
        state = states.get(r, {})
        actual = classify_action(summaries[r])
        e0 = state_only_choice(state)
        e1, reason = exp.choose(state)
        events.append({
            "round": r,
            "state": state,
            "actual_class": actual,
            "actual_signature": summaries[r].get("signature"),
            "actual_accepted": bool(summaries[r].get("accepted")),
            "actual_gain_pp": float(summaries[r].get("realized_gain_pp") or 0.0),
            "e0_choice": e0,
            "e1_choice": e1,
            "e1_reason": reason,
            "e0_matches_logged": e0 == actual,
            "e1_matches_logged": e1 == actual,
        })
        # Update only after making the current decision.
        exp.update(summaries[r])

    return {
        "run": run_dir.name,
        "events": events,
        "e0_matches": sum(x["e0_matches_logged"] for x in events),
        "e1_matches": sum(x["e1_matches_logged"] for x in events),
        "n_events": len(events),
        "experience_rows": exp.rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    run_dirs = [
        args.root / "experience_agent_online_20260914",
        args.root / "experience_agent_rollout_v2_seed_20260911",
        args.root / "experience_agent_rollout_v2_seed_20260912",
    ]
    reports = [replay_one(path) for path in run_dirs if path.exists()]
    summary = {
        "status": "completed",
        "provider_calls": 0,
        "protocol": {
            "e0": "state-only; experience read/write disabled",
            "e1": "empty table; prequential rejection and zero-hit updates",
            "layer_to_class": {
                "retrieval_gap": "theta_global",
                "answer_gap": "harness_category",
                "extraction_gap": "memory_question",
            },
            "noise_floor_pp": NOISE_FLOOR_PP,
            "observational_warning": "a match is policy agreement with a logged action, not a counterfactual F1 result",
        },
        "runs": reports,
        "totals": {
            "events": sum(x["n_events"] for x in reports),
            "e0_matches": sum(x["e0_matches"] for x in reports),
            "e1_matches": sum(x["e1_matches"] for x in reports),
        },
    }
    summary["totals"]["e0_match_rate"] = summary["totals"]["e0_matches"] / max(1, summary["totals"]["events"])
    summary["totals"]["e1_match_rate"] = summary["totals"]["e1_matches"] / max(1, summary["totals"]["events"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "REPORT.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# QA300 experience-setting prequential replay",
        "",
        "Provider calls: **0**.",
        "",
        f"- E0 logged-action agreement: {summary['totals']['e0_matches']}/{summary['totals']['events']} ({100*summary['totals']['e0_match_rate']:.1f}%).",
        f"- E1 logged-action agreement: {summary['totals']['e1_matches']}/{summary['totals']['events']} ({100*summary['totals']['e1_match_rate']:.1f}%).",
        "- These are observational policy-agreement numbers; no counterfactual F1 is inferred.",
        "",
        "| Run | R | dominant layer | actual | E0 | E1 | actual gain (pp) | accepted |",
        "|---|---:|---|---|---|---|---:|---|",
    ]
    for report in reports:
        for event in report["events"]:
            layer = event["state"].get("dominant_layer") or "-"
            lines.append(
                f"|{report['run']}|R{event['round']}|{layer}|{event['actual_class']}|"
                f"{event['e0_choice']}|{event['e1_choice']}|{event['actual_gain_pp']:+.2f}|"
                f"{'yes' if event['actual_accepted'] else 'no'}|"
            )
    (args.out / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary["totals"], indent=2))


if __name__ == "__main__":
    main()
