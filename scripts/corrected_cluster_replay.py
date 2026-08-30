#!/usr/bin/env python3
"""Leakage-aware replay for cluster-routed snapshot headroom.

The historical feedback logs contain adjacent-round responses, so this script
never sums action deltas as if actions were independently composable. It uses
the per-query cumulative score observed under each saved configuration snapshot.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean


def load_rounds(run: Path):
    rows = {}
    for p in sorted(run.glob("round_[0-9]*/raw_results.jsonl")):
        rid = int(p.parent.name.split("_")[1])
        with p.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                d = json.loads(line)
                qid = str(d.get("qid") or d.get("question"))
                rows.setdefault(qid, {})[rid] = float(d.get("primary", 0.0))
    return rows


def load_clusters(run: Path):
    state = json.loads((run / "cluster_state.json").read_text())
    priority = state.get("priority", {})
    post = priority.get("query_posteriors", {})
    return {str(q): max((dict(p) or {"global": 1.0}).items(), key=lambda x: x[1])[0]
            for q, p in post.items()}


def snapshot_headroom(rows, selected, train, test):
    # Select one *configuration snapshot* (round) per cluster on train, then
    # evaluate that fixed snapshot on held-out queries. This is executable: a
    # router chooses among complete saved configs, not isolated deltas.
    chosen = {}
    all_rounds = sorted({r for q in rows.values() for r in q})
    for c in sorted(set(selected.values())):
        members = [q for q in train if selected.get(q) == c and q in rows]
        if not members:
            chosen[c] = all_rounds[-1]
            continue
        chosen[c] = max(all_rounds, key=lambda r: mean(rows[q].get(r, 0.0) for q in members))
    vals = []
    baseline = []
    by_cluster = {}
    for q in test:
        c = selected.get(q, "global")
        r = chosen.get(c, all_rounds[-1])
        routed = rows[q].get(r, 0.0)
        final = rows[q].get(all_rounds[-1], 0.0)
        vals.append(routed); baseline.append(final)
        by_cluster.setdefault(c, []).append(routed - final)
    return {
        "chosen_round_by_cluster": chosen,
        "mean_routed": mean(vals) if vals else 0.0,
        "mean_final": mean(baseline) if baseline else 0.0,
        "headroom": mean(vals) - mean(baseline) if vals else 0.0,
        "by_cluster": {c: {"n": len(v), "headroom": mean(v)} for c, v in by_cluster.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-fraction", type=float, default=0.5)
    args = ap.parse_args()
    rows = load_rounds(args.run)
    clusters = load_clusters(args.run)
    qids = sorted(rows)
    rng = random.Random(args.seed); rng.shuffle(qids)
    cut = max(1, min(len(qids)-1, int(len(qids) * (1.0 - args.test_fraction))))
    train, test = qids[:cut], qids[cut:]
    result = snapshot_headroom(rows, clusters, train, test)
    result.update({
        "run": str(args.run), "n_queries": len(qids),
        "train_n": len(train), "test_n": len(test), "seed": args.seed,
        "note": "Snapshot replay; no adjacent-round delta composition. Cluster labels are loaded from the online state for diagnostic comparison.",
    })
    out = args.run / "corrected_snapshot_replay.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
