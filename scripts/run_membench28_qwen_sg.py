#!/usr/bin/env python3
"""Run the SG memory phase after the LowLevel-28 Qwen config evolution."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from sentence_transformers import SentenceTransformer


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_frozen_memory_mechanism_ablation as memory_loop
import run_three_arm_fresh_reeval as shared
from evolvemem.api_cache import APICacheTracker, make_tracked_llm_call
from evolvemem.benchmarks import MemBenchAdapter
from evolvemem.evolution import (
    EvolutionConfig,
    EvolutionEngine,
    _build_membench_indices,
)
from evolvemem.multi_retriever import RetrievalConfig
from run_benchmark import _merge_samples_for_evolution


DATA = ROOT / "data/membench/lowlevel28/MemData"
BASE_MEMORIES = ROOT / "data/membench/extracted_memories_lowlevel28_qwen36flash.json"
DEFAULT_OUT = ROOT / "exp/main result/membench/qwen3.6-flash/lowlevel28/membench_lowlevel28_qwen_evolvemem2_rollout1"
MODEL = "qwen3.6-flash"
SEED = 20260906


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def evaluate_membench(
    *,
    arm: str,
    round_id: int,
    label: str,
    memories: list[dict[str, Any]],
    qa_items: list[dict[str, Any]],
    configs: dict[str, dict[str, Any]],
    embedder: Any,
    concurrency: int,
    query_scoped: bool,
    prebuilt_indices: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    round_dir = memory_loop.OUT / arm / f"round_{round_id}_{label}"
    output_path = round_dir / "query_results.jsonl"
    existing = memory_loop.load_jsonl(output_path)
    completed_qids = {str(row["qid"]) for row in existing}
    if len(completed_qids) != len(existing):
        raise RuntimeError(f"duplicate qids in partial evaluation: {output_path}")

    round_dir.mkdir(parents=True, exist_ok=True)
    tracker = APICacheTracker(
        ledger_path=round_dir / "api_calls.jsonl",
        summary_path=round_dir / "api_cache_summary.json",
    )
    tracker.load_existing_ledger()
    if len(existing) == len(qa_items):
        existing.sort(key=lambda row: str(row["qid"]))
        required_calls = memory_loop.required_answer_generation_calls(existing)
        cache_summary = memory_loop.write_cache_summary(
            tracker,
            f"{arm}:round{round_id}:{label}:evaluation",
            minimum_successful_responses=required_calls,
        )
        summary_path = round_dir / "summary.json"
        if not summary_path.exists():
            write_json(
                summary_path,
                {
                    "arm": arm,
                    "round": round_id,
                    "label": label,
                    "queries": len(existing),
                    "mean_accuracy": statistics.fmean(
                        float(row["f1"]) for row in existing
                    ),
                    "memory_count": len(memories),
                    "isolated_sample_indices": len({
                        memory_loop.sample_id_of(row) for row in existing
                    }),
                    "query_scoped_targeting": query_scoped,
                    "funnel": memory_loop.funnel(existing),
                    "duration_seconds": 0.0,
                    "resumed_from_complete_results": True,
                    "seed": SEED,
                    "temperature": 0.0,
                    "api_concurrency": concurrency,
                    "cache_bypass": False,
                    "logical_calls": cache_summary["logical_calls"],
                    "successful_responses": cache_summary["successful_responses"],
                    "failed_responses": cache_summary.get("failed_calls", 0),
                    "empty_responses": cache_summary.get("empty_responses", 0),
                    "provider_cache_hits": cache_summary["provider_cache_hits"],
                    "overall_provider_hit_rate": cache_summary[
                        "overall_provider_hit_rate"
                    ],
                    "cached_tokens": cache_summary["cached_tokens"],
                    "cached_token_rate": cache_summary["cached_token_rate"],
                    "required_answer_generation_calls": required_calls,
                    "no_context_short_circuits": len(existing) - required_calls,
                },
            )
        return existing
    llm = make_tracked_llm_call(
        memory_loop.key_config(
            f"{arm}:round{round_id}:{label}:evaluation", temperature=0.0
        ),
        tracker,
    )
    engine = EvolutionEngine(
        llm_call=llm,
        embedder=embedder,
        config=EvolutionConfig(
            max_rounds=1,
            api_concurrency=concurrency,
            cache_dir=str(round_dir / "cache"),
            results_dir=str(round_dir),
        ),
        adapter=MemBenchAdapter(category_hints=True),
        llm_call_factory=lambda _: llm,
    )
    # Frozen transfer evaluators may provide a sample-isolated index built
    # from one batched semantic-encoding pass.  The historical fallback is
    # retained for the native SG runners, but repeatedly encoding each of the
    # 504 sample pools is needlessly expensive for a frozen 90k-memory state.
    indices = prebuilt_indices if prebuilt_indices is not None else _build_membench_indices(
        memories,
        embedder,
        query_scoped_targeting=query_scoped,
    )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    config_table: dict[str, dict[str, Any]] = {}
    for qa in qa_items:
        qid = memory_loop.qid_of(qa)
        config = configs[qid]
        config_id = shared.config_key(config)
        config_table[config_id] = config
        grouped[config_id].append(qa)

    rows = list(existing)
    started = time.time()
    with output_path.open("a", encoding="utf-8") as output:
        for group_number, (config_id, group) in enumerate(grouped.items(), 1):
            pending = [qa for qa in group if memory_loop.qid_of(qa) not in completed_qids]
            if not pending:
                continue
            results = engine._evaluate_qa(
                indices,
                pending,
                RetrievalConfig(**config_table[config_id]),
            )
            new_rows = [
                shared.serialize_result(result, arm, config_id) for result in results
            ]
            for row in new_rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                completed_qids.add(str(row["qid"]))
            rows.extend(new_rows)
            print(
                f"{arm} R{round_id} {label}: group {group_number}/{len(grouped)}, "
                f"completed={len(completed_qids)}/{len(qa_items)}",
                flush=True,
            )

    if len(rows) != len(qa_items):
        raise RuntimeError(
            f"incomplete evaluation {arm} R{round_id}: {len(rows)}/{len(qa_items)}"
        )
    rows.sort(key=lambda row: str(row["qid"]))
    memory_loop.write_jsonl(output_path, rows)
    required_calls = memory_loop.required_answer_generation_calls(rows)
    cache_summary = memory_loop.write_cache_summary(
        tracker,
        f"{arm}:round{round_id}:{label}:evaluation",
        minimum_successful_responses=required_calls,
    )
    write_json(
        round_dir / "summary.json",
        {
            "arm": arm,
            "round": round_id,
            "label": label,
            "queries": len(rows),
            "mean_accuracy": statistics.fmean(float(row["f1"]) for row in rows),
            "memory_count": len(memories),
            "isolated_sample_indices": len(indices),
            "query_scoped_targeting": query_scoped,
            "funnel": memory_loop.funnel(rows),
            "duration_seconds": time.time() - started,
            "seed": SEED,
            "temperature": 0.0,
            "api_concurrency": concurrency,
            "cache_bypass": False,
            "logical_calls": cache_summary["logical_calls"],
            "successful_responses": cache_summary["successful_responses"],
            "failed_responses": cache_summary.get("failed_responses", 0),
            "empty_responses": cache_summary.get("empty_responses", 0),
            "provider_cache_hits": cache_summary["provider_cache_hits"],
            "overall_provider_hit_rate": cache_summary["overall_provider_hit_rate"],
            "cached_tokens": cache_summary["cached_tokens"],
            "cached_token_rate": cache_summary["cached_token_rate"],
            "required_answer_generation_calls": required_calls,
            "no_context_short_circuits": len(rows) - required_calls,
        },
    )
    return rows


def wait_for_config(summary_path: Path, poll_seconds: int) -> dict[str, Any]:
    while not summary_path.exists():
        print(f"Waiting for configuration evolution: {summary_path}", flush=True)
        time.sleep(poll_seconds)
    return json.loads(summary_path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--locator-concurrency", type=int, default=32)
    parser.add_argument("--extraction-concurrency", type=int, default=32)
    parser.add_argument("--extraction-batch-size", type=int, default=8)
    parser.add_argument("--memory-rounds", type=int, default=3)
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()

    out = args.output_dir.expanduser().resolve()
    config_summary_path = out / "native_config_loop/evolution_summary.json"
    config_summary = wait_for_config(config_summary_path, args.poll_seconds)
    final_config = config_summary["final_config"]
    allowed = set(RetrievalConfig.__dataclass_fields__)
    final_config = {key: value for key, value in final_config.items() if key in allowed}
    RetrievalConfig(**final_config)

    adapter = MemBenchAdapter(category_hints=True)
    samples = adapter.load(str(DATA), agent="FirstAgent")
    sessions, qa_items = _merge_samples_for_evolution(samples)
    if len(samples) != 28 or len(qa_items) != 28:
        raise RuntimeError(f"formal LowLevel-28 changed: samples={len(samples)}, qa={len(qa_items)}")
    base_memories = json.loads(BASE_MEMORIES.read_text())

    memory_loop.OUT = out / "memory_evolution"
    memory_loop.SEED = SEED
    memory_loop.NAMESPACE = "membench-lowlevel28-qwen-evolvemem2-rollout1"
    memory_loop.MODEL = MODEL
    memory_loop.KEY_FILE = ROOT / "openai_key.yaml"
    memory_loop.REASONING_EFFORT = None
    memory_loop.evaluate = evaluate_membench

    import run_evolvemem2_multiseed as full_system

    full_system.OUT = out
    embedder = SentenceTransformer(str(ROOT / "model/embedding"))
    status = full_system.memory_phase(
        seed=SEED,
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
