#!/usr/bin/env python3
"""Prepare P0-C conversation-held-out transfer without provider calls."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
OUT = ROOT / "experiments/p0_p1_completion_20260915/transfer"
QA = ROOT / "refine-logs/subset_ablation_20260910_v3/locomo_qa.json"
SESSIONS = ROOT / "refine-logs/subset_ablation_20260910_v3/locomo_sessions.json"
PREREG = ROOT / "experiments/p0_p1_completion_20260915/PREREGISTRATION.md"
BOOK = ROOT / "experiments/coevo_qa300/experience_book_offline_20260914/experience_book.json"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def qid(x: dict) -> str:
    return str((x.get("meta") or {}).get("qid") or x.get("qid") or "")


def conv(x: dict) -> str:
    return qid(x).rsplit("-", 1)[0]


def main() -> None:
    qa = json.loads(QA.read_text())
    conversations = sorted({conv(x) for x in qa})
    # Deterministic conversation split; no question-level random split.
    heldout_conversations = {c for i, c in enumerate(conversations) if i % 5 == 0}
    adaptation = [qid(x) for x in qa if conv(x) not in heldout_conversations]
    heldout = [qid(x) for x in qa if conv(x) in heldout_conversations]
    cat_adapt = Counter(str(x.get("category")) for x in qa if qid(x) in set(adaptation))
    cat_hold = Counter(str(x.get("category")) for x in qa if qid(x) in set(heldout))
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "p0_c_conversation_heldout_transfer", "provider_calls_before_prepare": 0,
        "split_rule": "sorted conversation IDs, every fifth conversation held out",
        "adaptation_conversations": sorted(set(conversations) - heldout_conversations),
        "heldout_conversations": sorted(heldout_conversations),
        "adaptation_n": len(adaptation), "heldout_n": len(heldout),
        "adaptation_category_counts": dict(cat_adapt), "heldout_category_counts": dict(cat_hold),
        "files": {str(p.relative_to(ROOT)): sha(p) for p in (QA, SESSIONS, PREREG, BOOK)},
        "policy_freeze": "No policy/book update may read held-out qids or held-out outcomes.",
    }
    (OUT / "freeze_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (OUT / "adaptation_qids.json").write_text(json.dumps(adaptation, indent=2) + "\n")
    (OUT / "heldout_qids.json").write_text(json.dumps(heldout, indent=2) + "\n")
    report = {"status": "PREPARED_NOT_RUN", "provider_calls": 0, "manifest": str(OUT / "freeze_manifest.json"),
              "reason": "A provider runner must adapt only on adaptation_qids before held-out evaluation; existing full-population rollouts are not valid transfer evidence."}
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "REPORT.md").write_text("# P0-C conversation-held-out transfer\n\n**PREPARED_NOT_RUN**\n\n" + report["reason"] + "\n")
    print(json.dumps({"status": report["status"], "adaptation_n": len(adaptation), "heldout_n": len(heldout), "provider_calls": 0}, indent=2))


if __name__ == "__main__": main()
