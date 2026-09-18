#!/usr/bin/env python3
"""Run the SG memory phase after LowLevel-504 Qwen config evolution."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_evolvemem2_multiseed as full_system
import run_frozen_memory_mechanism_ablation as memory_loop
import run_membench28_qwen_sg as membench_sg
from evolvemem.benchmarks import MemBenchAdapter
from evolvemem.multi_retriever import RetrievalConfig
from run_benchmark import _merge_samples_for_evolution


DATA = ROOT / "data/membench/lowlevel504/MemData"
BASE_MEMORIES = ROOT / "data/membench/extracted_memories_lowlevel504.json"
DEFAULT_OUT = ROOT / "exp/main result/membench/qwen3.6-flash/lowlevel504/membench_lowlevel504_qwen_evolvemem2_rollout1"
MODEL = "qwen3.6-flash"
SEED = 20260906


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def wait_for_config(summary_path: Path, poll_seconds: int) -> dict:
    while not summary_path.exists():
        print(f"Waiting for configuration evolution: {summary_path}", flush=True)
        time.sleep(poll_seconds)
    return json.loads(summary_path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--locator-concurrency", type=int, default=256)
    parser.add_argument("--extraction-concurrency", type=int, default=256)
    parser.add_argument("--extraction-batch-size", type=int, default=8)
    parser.add_argument("--memory-rounds", type=int, default=3)
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()

    out = args.output_dir.expanduser().resolve()
    config_summary_path = out / "native_config_loop/evolution_summary.json"
    config_summary = wait_for_config(config_summary_path, args.poll_seconds)
    allowed = set(RetrievalConfig.__dataclass_fields__)
    final_config = {
        key: value
        for key, value in config_summary["final_config"].items()
        if key in allowed
    }
    RetrievalConfig(**final_config)

    samples = MemBenchAdapter(category_hints=True).load(
        str(DATA), agent="FirstAgent"
    )
    sessions, qa_items = _merge_samples_for_evolution(samples)
    if len(samples) != 504 or len(qa_items) != 504:
        raise RuntimeError(
            f"formal LowLevel-504 changed: samples={len(samples)}, qa={len(qa_items)}"
        )
    base_memories = json.loads(BASE_MEMORIES.read_text())
    memory_sample_ids = {
        str(memory.get("session_id") or "").split("::", 1)[0]
        for memory in base_memories
    }
    qa_sample_ids = {str(qa["_sample_id"]) for qa in qa_items}
    if memory_sample_ids != qa_sample_ids:
        raise RuntimeError("LowLevel-504 memory/sample isolation groups do not match")

    memory_loop.SEED = args.seed
    memory_loop.NAMESPACE = (
        f"membench-lowlevel504-qwen-evolvemem2-seed-{args.seed}"
    )
    memory_loop.MODEL = MODEL
    memory_loop.KEY_FILE = ROOT / "openai_key.yaml"
    memory_loop.REASONING_EFFORT = None
    memory_loop.evaluate = membench_sg.evaluate_membench
    membench_sg.SEED = args.seed
    full_system.OUT = out

    embedder = SentenceTransformer(str(ROOT / "model/embedding"), device="cpu")
    status = full_system.memory_phase(
        seed=args.seed,
        final_config=final_config,
        config_summary=config_summary,
        qa_items=qa_items,
        sessions=sessions,
        base_memories=base_memories,
        embedder=embedder,
        concurrency=args.concurrency,
        locator_concurrency=args.locator_concurrency,
        extraction_concurrency=args.extraction_concurrency,
        extraction_batch_size=args.extraction_batch_size,
        max_memory_rounds=args.memory_rounds,
        model=MODEL,
        key_file=ROOT / "openai_key.yaml",
        reasoning_effort=None,
    )
    write_json(out / "status.json", status)
    print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
