#!/usr/bin/env python3
"""Run EvoSpace on LoCoMo or MemBench FirstAgent LowLevel-504."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import statistics
from pathlib import Path

from evospace.benchmarks import LoCoMoAdapter, MemBenchAdapter
from evospace.inputs import _load_key_config, _merge_samples_for_evolution
from evospace.pipeline import config_phase, memory_phase
from evospace.repair import RepairRun, qid_of, write_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("benchmark", choices=("locomo", "membench"))
    p.add_argument("--model", default="qwen3.6-flash", help="Provider model identifier")
    p.add_argument("--key-file", default="openai_key.yaml")
    p.add_argument("--data", type=Path, help="LoCoMo JSON or MemBench MemData directory")
    p.add_argument("--base-memories", type=Path, help="Extracted memory JSON")
    p.add_argument(
        "--embed-model", default="BAAI/bge-base-en-v1.5", help="Encoder path or model ID"
    )
    p.add_argument("--seeds", type=int, nargs="+", help="Space-separated rollout seeds")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--memory-rounds", type=int, default=3)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--dry-run", action="store_true", help="Check data and memory alignment offline")
    args = p.parse_args()
    if min(args.concurrency, args.memory_rounds) < 1:
        p.error("concurrency and memory-rounds must be positive")
    mb = args.benchmark == "membench"
    gpt = args.model.lower().split("/")[-1].startswith("gpt")
    args.data = args.data or Path(
        "data/membench/lowlevel504/MemData" if mb else "data/locomo10.json"
    )
    args.base_memories = args.base_memories or Path(
        "data/membench/extracted_memories_lowlevel504.json"
        if mb
        else "data/extracted_memories.json"
    )
    args.seeds = args.seeds or (
        [20260915]
        if gpt
        else list(range(20260906, 20260909))
        if mb
        else list(range(20260903, 20260906))
    )
    if len(set(args.seeds)) != len(args.seeds):
        p.error("seeds must be unique")
    args.output_dir = args.output_dir or Path("outputs") / args.benchmark / args.model.replace(
        "/", "_"
    )
    args.use_shadow = not (mb and gpt)
    args.patience = 8 if mb and not gpt else 5
    return args


def load_inputs(args):
    mb = args.benchmark == "membench"
    adapter = MemBenchAdapter(category_hints=True) if mb else LoCoMoAdapter()
    samples = adapter.load(str(args.data), **({"agent": "FirstAgent"} if mb else {}))
    sessions, questions = _merge_samples_for_evolution(samples)
    expected = 504 if mb else 1986
    qids = {qid_of(q) for q in questions}
    if len(questions) != expected or len(qids) != expected or "" in qids:
        raise ValueError(f"Expected {expected} distinct questions for {args.benchmark}")
    memories = json.loads(args.base_memories.read_text())
    sample_ids = {q["_sample_id"] for q in questions}
    if {m["session_id"].split("::", 1)[0] for m in memories} != sample_ids:
        raise ValueError("Memory and QA sample IDs do not match")
    if {m["session_id"] for m in memories} - {s[0] for s in sessions}:
        raise ValueError("Memory refers to a session outside the supplied data")
    return adapter, sessions, questions, memories


def main():
    args = parse_args()
    adapter, sessions, questions, memories = load_inputs(args)
    plan = {
        "method": "EvoSpace",
        "benchmark": args.benchmark,
        "model": args.model,
        "seeds": args.seeds,
        "sessions": len(sessions),
        "questions": len(questions),
        "memories": len(memories),
        "embed_model": args.embed_model,
        "config_rounds": 8,
        "patience": args.patience,
        "memory_rounds": args.memory_rounds,
        "shadow": args.use_shadow,
        "metric": adapter.primary_metric,
        "data_sha256": hashlib.sha256(
            json.dumps([sessions, questions], sort_keys=True).encode()
        ).hexdigest(),
        "memory_sha256": hashlib.sha256(args.base_memories.read_bytes()).hexdigest(),
    }
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return
    manifest = args.output_dir / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        raise ValueError("The run settings or inputs changed. Choose another --output-dir.")
    provider = dict(_load_key_config(args.key_file), model=args.model)
    logging.basicConfig(level=logging.INFO)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(args.embed_model, device="cpu")
    write_json(manifest, plan)
    scores = []
    for seed in args.seeds:
        folder = args.output_dir / f"seed_{seed}"
        common = dict(
            seed=seed,
            sessions=sessions,
            qa_items=questions,
            embedder=embedder,
            concurrency=args.concurrency,
        )
        config = config_phase(
            output=folder / "config_evolution",
            adapter=adapter,
            memories=memories,
            provider=provider,
            patience=args.patience,
            **common,
        )
        run = RepairRun(folder / "memory_evolution", provider, seed, args.benchmark)
        status = memory_phase(
            run=run,
            final_config=config["final_config"],
            config_summary=config,
            base_memories=memories,
            max_memory_rounds=args.memory_rounds,
            locator_concurrency=args.concurrency,
            extraction_concurrency=args.concurrency,
            extraction_batch_size=8,
            use_shadow=args.use_shadow,
            **common,
        )
        scores.append(status["terminal_score"])
    summary = {
        "metric": adapter.primary_metric,
        "seeds": args.seeds,
        "scores": scores,
        "mean": statistics.fmean(scores),
    }
    write_json(args.output_dir / "status.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
