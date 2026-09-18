#!/usr/bin/env python3
"""P1-A order-swap semantic judge audit.

The underlying judge implementation is the already-audited S1 evaluator.  This
driver makes the P1 output self-contained, freezes the exact two answer files
and the judge protocol before a call, and emits a deterministic 50-question
manual-audit packet (labels intentionally left blank).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
S1 = ROOT / "experiments/scope_spectrum_20260913"
OUT = ROOT / "experiments/p0_p1_completion_20260915/judge_swap"
SCRIPT = ROOT / "scripts/run_scope_spectrum_judge.py"
PREREG = ROOT / "experiments/p0_p1_completion_20260915/PREREGISTRATION.md"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare() -> None:
    required = [PREREG, SCRIPT, S1 / "freeze_manifest.json",
                S1 / "scope1_question/eval.jsonl", S1 / "scope2_evidence/eval.jsonl",
                S1 / "judge_evidence/results.jsonl"]
    missing = [str(x) for x in required if not x.exists()]
    if missing:
        raise FileNotFoundError("missing frozen input(s): " + ", ".join(missing))
    manifest = {
        "experiment": "p1_a_judge_ab_swap", "provider_calls_before_prepare": 0,
        "judge_model": "gpt-5.6-luna", "temperature": 0.0, "affected_n": 494,
        "files": {str(x.relative_to(ROOT)): sha(x) for x in required},
        "manual_packet_seed": 20260915, "manual_packet_n": 50,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "freeze_manifest.json", manifest)
    existing = [json.loads(x) for x in (S1 / "judge_evidence/results.jsonl").read_text().splitlines() if x.strip()]
    rng = random.Random(20260915)
    packet = sorted(rng.sample(existing, min(50, len(existing))), key=lambda x: str(x.get("qid")))
    (OUT / "manual_audit_packet.jsonl").write_text("".join(json.dumps({
        "qid": x.get("qid"), "question": x.get("question"), "reference": x.get("reference"),
        "answer_question": x.get("answer_question"), "answer_evidence": x.get("answer_evidence"),
        "human_label_question": None, "human_label_evidence": None,
    }, ensure_ascii=False) + "\n" for x in packet))
    print(json.dumps({"status": "prepared", "provider_calls": 0, "manual_packet_n": len(packet)}, indent=2))


def verify() -> None:
    manifest = json.loads((OUT / "freeze_manifest.json").read_text())
    for rel, expected in manifest["files"].items():
        if sha(ROOT / rel) != expected:
            raise RuntimeError("freeze mismatch: " + rel)


def run() -> None:
    verify()
    import run_scope_spectrum_judge as judge
    judge.OUT = OUT / "swapped"
    existing_results = judge.OUT / "results.jsonl"
    if existing_results.exists() and sum(1 for line in existing_results.read_text().splitlines() if line.strip()) == 494:
        # The previous complete run is immutable input.  Avoid asking the
        # evaluator to reconstruct a usage ledger for a cache-only replay.
        report_path = judge.OUT / "REPORT.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
    else:
        judge.run(concurrency=64, swap=True)
        report = json.loads((judge.OUT / "REPORT.json").read_text())
    # Keep the pre-existing unswapped transcript as an order-specific reference;
    # it is hashed in the manifest and is never overwritten.
    if not report:
        report = json.loads((judge.OUT / "REPORT.json").read_text())
    original_path = S1 / "judge_evidence/results.jsonl"
    order_bias = None
    if original_path.exists() and (judge.OUT / "results.jsonl").exists():
        old = {x["qid"]: x for x in (json.loads(line) for line in original_path.read_text().splitlines() if line.strip())}
        new = {x["qid"]: x for x in (json.loads(line) for line in (judge.OUT / "results.jsonl").read_text().splitlines() if line.strip())}
        order_bias = {}
        for key in ("question_score", "evidence_score"):
            deltas = [float(new[q][key]) - float(old[q][key]) for q in old if q in new]
            order_bias[key] = {"mean_swap_minus_original": sum(deltas) / len(deltas), "changed_n": sum(x != 0 for x in deltas), "n": len(deltas)}
    save(OUT / "REPORT.json", {
        "experiment": "p1_a_judge_ab_swap", "swapped": report,
        "unswapped_reference": str(S1 / "judge_evidence/results.jsonl"),
        "manual_packet": str(OUT / "manual_audit_packet.jsonl"),
        "manual_labels_present": False,
        "order_bias": order_bias,
        "claim_boundary": "LLM-judge order audit; no human-validation claim without labels.",
    })
    (OUT / "REPORT.md").write_text("# P1-A judge A/B order swap\n\n" + json.dumps(json.loads((OUT / "REPORT.json").read_text()), ensure_ascii=False, indent=2) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("command", choices=["prepare", "run"]); a = p.parse_args()
    if a.command == "prepare": prepare()
    else: run()


if __name__ == "__main__": main()
