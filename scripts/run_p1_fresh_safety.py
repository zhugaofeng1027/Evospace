#!/usr/bin/env python3
"""P1-B fresh-safety audit for the S1 evidence-scoped intervention.

S1's endpoint protocol inherited unchanged non-target answers.  This runner
re-evaluates the complete 1,986-question population at the same post-update
memory state, then compares every fresh answer with the incumbent question-
scoped row.  It is deliberately separate from the S1 endpoint report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
S1 = ROOT / "experiments/scope_spectrum_20260913"
OUT = ROOT / "experiments/p0_p1_completion_20260915/fresh_safety_v2"
SCRIPT = ROOT / "scripts/run_frozen_memory_mechanism_ablation.py"
PREREG = ROOT / "experiments/p0_p1_completion_20260915/PREREGISTRATION.md"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path):
    return json.loads(path.read_text())


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def qa_qid(item: dict) -> str:
    return str((item.get("meta") or {}).get("qid") or item.get("qid") or "")


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def prepare() -> None:
    required = [PREREG, SCRIPT, S1 / "freeze_manifest.json", S1 / "scope2_expanded_memories.json",
                ROOT / "data/Users/zhugaofeng/project/EvolveMemory-cluster/data/extracted_memories.json",
                S1 / "scope1_question/eval.jsonl", S1 / "scope2_evidence/eval.jsonl"]
    missing = [str(x) for x in required if not x.exists()]
    if missing:
        raise FileNotFoundError("missing frozen input(s): " + ", ".join(missing))
    qa = rows(S1 / "scope1_question/eval.jsonl")
    manifest = {
        "experiment": "p1_b_fresh_safety", "provider_calls_before_prepare": 0,
        "model": "qwen3.6-flash", "temperature": 0.0,
        "population_n": len(qa), "intervention": "S1 evidence-scope scoped memories",
        "files": {str(x.relative_to(ROOT)): sha(x) for x in required},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "freeze_manifest.json", manifest)
    save(OUT / "status.json", {"status": "prepared", "provider_calls": 0})
    print(json.dumps({"status": "prepared", "provider_calls": 0, "population_n": len(qa)}, indent=2))


def verify() -> dict:
    manifest = load(OUT / "freeze_manifest.json")
    for rel, expected in manifest["files"].items():
        if sha(ROOT / rel) != expected:
            raise RuntimeError("freeze mismatch: " + rel)
    return manifest


def run(concurrency: int) -> None:
    verify()
    import run_frozen_memory_mechanism_ablation as ml
    from evolvemem.benchmarks import LoCoMoAdapter
    from run_benchmark import _merge_samples_for_evolution
    from sentence_transformers import SentenceTransformer

    _, qa = _merge_samples_for_evolution(LoCoMoAdapter().load(str(ml.DATA)))
    incumbent = {str(x["qid"]): x for x in rows(S1 / "scope1_question/eval.jsonl")}
    expanded = load(S1 / "scope2_expanded_memories.json")
    base_memories = load(ml.MEMORIES)
    if len(base_memories) != 5149:
        raise RuntimeError(f"unexpected base memory count: {len(base_memories)}")
    # The S1 report stores the frozen post-update global configuration in the
    # source manifest; use the exact config that generated scope2.
    source_manifest = load(S1 / "freeze_manifest.json")
    source_report = load(S1 / "REPORT.json")
    # Reconstruct the config from one incumbent row's effective retrieval config
    # rather than inventing a new setting.
    sample = next(x for x in incumbent.values() if (x.get("trajectory") or {}).get("execution", {}).get("effective_retrieval_config"))
    config = (sample.get("trajectory") or {}).get("execution", {}).get("effective_retrieval_config")
    if not config:
        config = (sample.get("trajectory") or {}).get("retrieval", {}).get("steps", [{}])[0].get("config")
    if not config:
        raise RuntimeError("could not recover frozen S1 retrieval config")
    qconfigs = {qa_qid(x): config for x in qa}
    ml.OUT = OUT
    ml.SEED = 20260903
    ml.NAMESPACE = "p1-b-fresh-safety-20260915"
    embed = SentenceTransformer(str(ml.EMBED), device="cpu")
    save(OUT / "status.json", {"status": "running", "population_n": len(qa)})
    fresh = ml.evaluate(arm="evidence_scope", round_id=1, label="fresh_all", memories=base_memories + expanded,
                        qa_items=qa, configs=qconfigs, embedder=embed, concurrency=concurrency,
                        query_scoped=True)
    by = {str(x["qid"]): x for x in fresh}
    if set(by) != set(incumbent):
        raise RuntimeError("fresh and incumbent qid sets differ")
    deltas = []
    changed = []
    category = {}
    for qid, old in incumbent.items():
        new = by[qid]
        delta = float(new.get("f1", 0.0)) - float(old.get("f1", 0.0))
        deltas.append(delta)
        cat = str(new.get("category"))
        category.setdefault(cat, []).append(delta)
        if new.get("prediction") != old.get("prediction") or delta != 0.0:
            changed.append({"qid": qid, "category": cat, "old_prediction": old.get("prediction"),
                            "new_prediction": new.get("prediction"), "old_f1": old.get("f1"),
                            "new_f1": new.get("f1"), "delta_f1": delta})
    result = {
        "status": "completed", "experiment": "p1_b_fresh_safety", "population_n": len(fresh),
        "changed_n": len(changed), "improved_n": sum(x > 0 for x in deltas),
        "harmed_n": sum(x < 0 for x in deltas), "unchanged_n": sum(x == 0 for x in deltas),
        "mean_delta_f1_pp": 100 * statistics.fmean(deltas),
        "category_delta_f1_pp": {k: 100 * statistics.fmean(v) for k, v in category.items()},
        "fresh_f1_percent": 100 * statistics.fmean(float(x["f1"]) for x in fresh),
        "incumbent_f1_percent": 100 * statistics.fmean(float(x["f1"]) for x in incumbent.values()),
        "changed_rows": changed,
        "claim_boundary": "Fresh safety of the selected S1 evidence-scope intervention; not a scheduler effect.",
    }
    save(OUT / "REPORT.json", result)
    save(OUT / "changed_rows.json", changed)
    lines = ["# P1-B fresh safety", "", f"Fresh answers: {result['population_n']}",
             f"Changed: {result['changed_n']} (improved {result['improved_n']}, harmed {result['harmed_n']}, unchanged {result['unchanged_n']})",
             f"Incumbent F1: {result['incumbent_f1_percent']:.2f}%", f"Fresh F1: {result['fresh_f1_percent']:.2f}%", f"Mean paired delta: {result['mean_delta_f1_pp']:+.3f} pp", "",
             "| Category | Mean fresh−incumbent Δ (pp) |", "|---:|---:|"]
    lines += [f"| {k} | {v:+.3f} |" for k, v in sorted(result["category_delta_f1_pp"].items())]
    lines += ["", result["claim_boundary"]]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    save(OUT / "status.json", {"status": "completed", "population_n": len(fresh)})
    print(json.dumps({k: result[k] for k in ("population_n", "changed_n", "improved_n", "harmed_n", "mean_delta_f1_pp")}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("command", choices=["prepare", "run"]); p.add_argument("--concurrency", type=int, default=128); a = p.parse_args()
    if a.command == "prepare": prepare()
    else: run(a.concurrency)


if __name__ == "__main__": main()
