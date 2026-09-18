#!/usr/bin/env python3
"""Run and analyze three identical-config MemBench-504 Qwen evaluations."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
OUT = ROOT / "exp/membench504_qwen_calibration_k3"
DATA = ROOT / "data/membench/lowlevel504/MemData"
MEMORIES = ROOT / "data/membench/extracted_memories_lowlevel504.json"
MODEL = "qwen3.6-flash"
SEED = 20260906
REPS = (1, 2, 3)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def block_key(qid: str) -> str:
    _, _, topic, tid = qid.split("/", 3)
    return f"{topic}/{tid}"


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def validate_rep(rep: int) -> tuple[list[dict], dict]:
    run = OUT / f"rep{rep}"
    rows = load_jsonl(run / "round_0/raw_results.jsonl")
    summary = json.loads((run / "api_cache_summary.json").read_text())
    if len(rows) != 504 or len({str(row["qid"]) for row in rows}) != 504:
        raise RuntimeError(f"rep{rep} is not a complete 504-query evaluation")
    if summary.get("failed_calls", 0) or summary.get("empty_responses", 0):
        raise RuntimeError(f"rep{rep} has failed or empty API responses: {summary}")
    if int(summary.get("successful_responses", 0)) < 504:
        raise RuntimeError(f"rep{rep} has too few successful API responses: {summary}")
    return rows, summary


def run_rep(rep: int, concurrency: int) -> tuple[list[dict], dict]:
    run = OUT / f"rep{rep}"
    raw = run / "round_0/raw_results.jsonl"
    summary = run / "api_cache_summary.json"
    if raw.exists() and summary.exists():
        return validate_rep(rep)
    command = [
        sys.executable,
        str(ROOT / "run_benchmark.py"),
        "membench",
        "--data", str(DATA),
        "--agent", "FirstAgent",
        "--initial", "weak",
        "--static",
        "--freeze-memories",
        "--cache", str(MEMORIES),
        "--answer-model", MODEL,
        "--no-embeddings",
        "--api-concurrency", str(concurrency),
        "--llm-temperature", "0",
        "--llm-seed", str(SEED),
        "--membench-category-hints",
        "--key-file", str(ROOT / "openai_key.yaml"),
        "--output-root", str(OUT),
        "--run-id", f"rep{rep}",
        "--verbose",
    ]
    log_path = OUT / f"rep{rep}.log"
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\nCOMMAND: {' '.join(command)}\n")
        log.flush()
        result = subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(f"rep{rep} failed with {result.returncode}; see {log_path}")
    return validate_rep(rep)


def analyze(replicates: list[list[dict]], api_summaries: list[dict]) -> dict:
    indexed = [{str(row["qid"]): row for row in rows} for rows in replicates]
    qids = sorted(indexed[0])
    if any(sorted(rows) != qids for rows in indexed[1:]):
        raise RuntimeError("replicate qid sets differ")
    accuracies = [
        statistics.fmean(float(row["primary"]) for row in rows.values())
        for rows in indexed
    ]
    pairwise = []
    discordances = []
    for left in range(len(indexed)):
        for right in range(left + 1, len(indexed)):
            correctness_diff = [
                float(indexed[left][qid]["primary"])
                != float(indexed[right][qid]["primary"])
                for qid in qids
            ]
            prediction_diff = [
                str(indexed[left][qid]["prediction"]).strip().upper()
                != str(indexed[right][qid]["prediction"]).strip().upper()
                for qid in qids
            ]
            discordance = statistics.fmean(correctness_diff)
            discordances.append(discordance)
            pairwise.append({
                "left_rep": left + 1,
                "right_rep": right + 1,
                "accuracy_disagreement_rate": discordance,
                "prediction_disagreement_rate": statistics.fmean(prediction_diff),
            })
    unstable_correctness = sum(
        len({float(rows[qid]["primary"]) for rows in indexed}) > 1 for qid in qids
    )
    unstable_prediction = sum(
        len({str(rows[qid]["prediction"]).strip().upper() for rows in indexed}) > 1
        for qid in qids
    )
    categories: dict[str, list[float]] = defaultdict(list)
    for rows in indexed:
        grouped: dict[str, list[float]] = defaultdict(list)
        for row in rows.values():
            grouped[str(row.get("qtype") or row.get("subcategory"))].append(
                float(row["primary"])
            )
        for category, scores in grouped.items():
            categories[category].append(statistics.fmean(scores))

    mean_discordance = statistics.fmean(discordances)
    z_alpha_plus_power = 1.96 + 0.84
    mde_query = z_alpha_plus_power * math.sqrt(mean_discordance / 504)
    mde_block = z_alpha_plus_power * math.sqrt(mean_discordance / 420)
    sigma_round = statistics.stdev(accuracies)
    threshold = max(2 * sigma_round, 1 / 504)

    api = {
        key: sum(int(summary.get(key, 0) or 0) for summary in api_summaries)
        for key in (
            "logical_calls",
            "successful_responses",
            "failed_calls",
            "empty_responses",
            "provider_cache_hits",
            "cached_tokens",
            "prompt_tokens",
        )
    }
    api["provider_cache_hit_rate"] = (
        api["provider_cache_hits"] / api["successful_responses"]
    )
    api["cached_token_rate"] = api["cached_tokens"] / api["prompt_tokens"]

    return {
        "benchmark": "MemBench FirstAgent LowLevel-504",
        "model": MODEL,
        "configuration": "EvolveMem weak initial BM25-only configuration",
        "temperature": 0,
        "fixed_seed": SEED,
        "category_hints": True,
        "local_answer_replay": False,
        "provider_prefix_cache_allowed": True,
        "memory_file": str(MEMORIES),
        "memory_sha256": sha256(MEMORIES),
        "query_count": 504,
        "conservative_block_count": 420,
        "replicate_accuracy": accuracies,
        "mean_accuracy": statistics.fmean(accuracies),
        "sigma_round": sigma_round,
        "pairwise": pairwise,
        "mean_pairwise_correctness_disagreement": mean_discordance,
        "unstable_correctness_queries": unstable_correctness,
        "unstable_prediction_queries": unstable_prediction,
        "mde_80pct_power_query_independent": mde_query,
        "mde_80pct_power_conservative_420_blocks": mde_block,
        "registered_minimum_gain_threshold": threshold,
        "category_accuracy_by_rep": dict(sorted(categories.items())),
        "api": api,
    }


def write_preregistration(analysis: dict) -> None:
    threshold = analysis["registered_minimum_gain_threshold"]
    mde = analysis["mde_80pct_power_conservative_420_blocks"]
    text = f"""# MemBench-504 Qwen Pre-registration

Date: 2026-09-04

## Frozen protocol

- Dataset: FirstAgent LowLevel-504, 7 categories x 72 questions.
- Block: category-stripped `(topic, tid)`, 420 conservative blocks.
- Model: `{MODEL}`, temperature 0, fixed seed {SEED}.
- Memory: frozen 91,190-memory extraction, SHA-256 `{analysis['memory_sha256']}`.
- Category hints: enabled and recorded explicitly.
- Provider prefix cache is allowed; local answer replay is prohibited.
- Every reported pass must contain 504 unique qids and zero failed/empty responses.

## Calibration

- Replicate accuracies: {', '.join(f'{value:.6f}' for value in analysis['replicate_accuracy'])}.
- Round-level sigma: {analysis['sigma_round']:.6f}.
- Mean pairwise correctness disagreement: {analysis['mean_pairwise_correctness_disagreement']:.6f}.
- Conservative 80% power MDE: {mde:.6f}.
- Minimum practical gain threshold: max(2 sigma, 1/504) = {threshold:.6f}.

## Admission criteria

A candidate action/system is admitted only if all four conditions hold:

1. Paired overall accuracy gain is at least {threshold:.6f}.
2. Conversation/topic-block bootstrap 95% CI excludes zero.
3. Its targeted layer metric improves in the registered direction (for SG/U1: answer-in-context false-to-true exceeds true-to-false).
4. Non-target safety holds: no cross-sample/scoped-memory exposure and the non-target paired CI contains zero.

## Falsifiable predictions

1. The extraction-gap bucket is smaller than on LoCoMo, so SG contributes less than its LoCoMo gain.
2. Comparative, aggregative, and conditional questions activate multi-evidence retrieval/reasoning actions more often than simple questions.
3. Knowledge-update questions benefit disproportionately from recency-aware retrieval or latest-fact selection.

Single-category n=72 results are directional only; significance claims use the full 504 set and 420-block bootstrap.
"""
    (OUT / "PREREGISTRATION.md").write_text(text, encoding="utf-8")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "status.json", {
        "status": "RUNNING",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "completed_reps": [],
    })
    replicates = []
    summaries = []
    for rep in REPS:
        print(f"MemBench-504 calibration rep {rep}/3 starting", flush=True)
        rows, summary = run_rep(rep, args.concurrency)
        replicates.append(rows)
        summaries.append(summary)
        write_json(OUT / "status.json", {
            "status": "RUNNING",
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "completed_reps": list(REPS[:rep]),
        })
        print(f"MemBench-504 calibration rep {rep}/3 complete", flush=True)
    analysis = analyze(replicates, summaries)
    write_json(OUT / "analysis.json", analysis)
    write_preregistration(analysis)
    write_json(OUT / "status.json", {
        "status": "COMPLETE",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "completed_reps": list(REPS),
        "mean_accuracy": analysis["mean_accuracy"],
        "sigma_round": analysis["sigma_round"],
        "minimum_gain_threshold": analysis["registered_minimum_gain_threshold"],
    })
    print(json.dumps(analysis, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
