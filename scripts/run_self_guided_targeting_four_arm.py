#!/usr/bin/env python3
"""Fresh four-arm evaluation of gold-free self-guided memory repair."""
from __future__ import annotations

import argparse
import json
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_three_arm_fresh_reeval as shared
from evolvemem.api_cache import APICacheTracker, make_tracked_llm_call
from evolvemem.benchmarks import LoCoMoAdapter
from evolvemem.extractor import ExtractionConfig, MemoryExtractor
from evolvemem.multi_retriever import MultiViewIndex
from evolvemem.self_guided_targeting import (
    build_session_catalog,
    locate_sessions,
)
from run_benchmark import _load_key_config, _merge_samples_for_evolution


SOURCE_CONTROL = (
    ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_targeted_extraction_paired/control_D/query_results.jsonl"
)
D_MANIFEST = ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_arm_d_fresh_reeval/manifest.json"
OUT = ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_self_guided_targeting_four_arm"
NAMESPACE = "self-guided-targeting-four-arm-full-locomo-20260902-v2"
SEED = 20260902


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def normalized_content(memory: dict) -> str:
    return " ".join(str(memory.get("content") or "").lower().split())


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--locator-concurrency", type=int, default=64)
    parser.add_argument("--extraction-concurrency", type=int, default=64)
    parser.add_argument("--extraction-batch-size", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    existing = [path for path in OUT.rglob("*") if path.is_file()]
    if existing and not args.resume:
        raise FileExistsError(f"output is not empty: {OUT}; use --resume")
    OUT.mkdir(parents=True, exist_ok=True)

    samples = LoCoMoAdapter().load(str(shared.DATA))
    sessions, qa_items = _merge_samples_for_evolution(samples)
    session_map = {
        session_id: (date_str, turns)
        for session_id, date_str, turns in sessions
    }
    qa_by_qid = {shared.qid_of(qa): qa for qa in qa_items}
    memories = json.loads(shared.MEMORIES.read_text())
    source_rows = load_jsonl(SOURCE_CONTROL)
    if len(qa_items) != 1986 or len(memories) != 5149:
        raise ValueError("full-LoCoMo inputs do not match expected counts")
    if len(source_rows) != 1986:
        raise ValueError("source control must contain 1986 fresh query results")

    targets = []
    for row in source_rows:
        if float(row["f1"]) != 0.0:
            continue
        input_data = row["trajectory"]["input"]
        targets.append({
            "qid": str(row["qid"]),
            "question": str(row["question"]),
            "sample_id": str(input_data["sample_id"]),
            "category": int(row["category"]),
            "source_f1": float(row["f1"]),
        })
    if len(targets) != 464:
        raise ValueError(f"expected 464 zero-F1 targets, got {len(targets)}")
    write_jsonl(OUT / "targets_no_gold.jsonl", targets)

    key_cfg = dict(_load_key_config(str(ROOT / "openai_key.yaml")))
    key_cfg.update({
        "temperature": 0.0,
        "seed": SEED,
        "cache_bypass": True,
        "cache_bypass_namespace": NAMESPACE,
    })

    catalogs = {
        sample_id: build_session_catalog(memories, sample_id)
        for sample_id in sorted({target["sample_id"] for target in targets})
    }
    for target in targets:
        if not catalogs[target["sample_id"]]:
            raise ValueError(f"empty catalog for {target['sample_id']}")

    locator_dir = OUT / "locator"
    locator_dir.mkdir(parents=True, exist_ok=True)
    locator_log = locator_dir / "results.jsonl"
    completed_locations = {}
    if args.resume and locator_log.exists():
        completed_locations = {
            row["qid"]: row for row in load_jsonl(locator_log)
        }
    locator_tracker = APICacheTracker(
        ledger_path=locator_dir / "api_calls.jsonl",
        summary_path=locator_dir / "api_cache_summary.json",
    )
    if args.resume:
        locator_tracker.load_existing_ledger()
    locator_llm = make_tracked_llm_call(key_cfg, locator_tracker)
    locator_lock = threading.Lock()

    def locate_one(target: dict) -> dict:
        result = locate_sessions(
            llm_call=locator_llm,
            qid=target["qid"],
            question=target["question"],
            session_catalog=catalogs[target["sample_id"]],
            top_k=2,
        )
        result.update({
            "sample_id": target["sample_id"],
            "category": target["category"],
            "source_f1": target["source_f1"],
            "gold_fields_present": False,
        })
        with locator_lock:
            with locator_log.open("a") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        return result

    pending_targets = [
        target for target in targets if target["qid"] not in completed_locations
    ]
    with ThreadPoolExecutor(
        max_workers=min(args.locator_concurrency, len(pending_targets) or 1)
    ) as pool:
        futures = [pool.submit(locate_one, target) for target in pending_targets]
        for completed, future in enumerate(as_completed(futures), 1):
            row = future.result()
            completed_locations[row["qid"]] = row
            if completed % 50 == 0 or completed == len(futures):
                print(
                    f"locator: {completed}/{len(futures)} pending "
                    f"({len(targets) - len(pending_targets)} reused)",
                    flush=True,
                )
    locator_tracker.write_summary()
    location_rows = [completed_locations[target["qid"]] for target in targets]
    write_jsonl(locator_log, location_rows)

    prohibited = {"reference", "answer", "evidence", "evidence_ids"}
    for row in location_rows:
        if prohibited & set(row["request_payload"]):
            raise ValueError(f"gold field leaked into locator for {row['qid']}")
        if len(row["selected_session_ids"]) != 2:
            raise ValueError(f"locator did not return top-2 for {row['qid']}")
        if any(session_id not in session_map for session_id in row["selected_session_ids"]):
            raise ValueError(f"unknown session selected for {row['qid']}")

    targets_by_session: dict[str, list[dict]] = defaultdict(list)
    for row in location_rows:
        for session_id in row["selected_session_ids"]:
            targets_by_session[session_id].append({
                "qid": row["qid"],
                "question": row["question"],
                "evidence_ids": [],
            })
    extraction_tasks = []
    for session_id, session_targets in sorted(targets_by_session.items()):
        for start in range(0, len(session_targets), args.extraction_batch_size):
            batch = session_targets[start:start + args.extraction_batch_size]
            extraction_tasks.append({
                "task_id": f"{session_id}::batch_{start // args.extraction_batch_size:03d}",
                "session_id": session_id,
                "targets": batch,
            })

    extraction_dir = OUT / "extraction"
    extraction_dir.mkdir(parents=True, exist_ok=True)
    extraction_log = extraction_dir / "batch_results.jsonl"
    completed_extractions = {}
    if args.resume and extraction_log.exists():
        completed_extractions = {
            row["task_id"]: row for row in load_jsonl(extraction_log)
            if row.get("success")
        }
    extraction_tracker = APICacheTracker(
        ledger_path=extraction_dir / "api_calls.jsonl",
        summary_path=extraction_dir / "api_cache_summary.json",
    )
    if args.resume:
        extraction_tracker.load_existing_ledger()
    extraction_llm = make_tracked_llm_call(key_cfg, extraction_tracker)
    extractor = MemoryExtractor(
        extraction_llm,
        ExtractionConfig(
            max_retries=3,
            llm_max_tokens=4096,
            llm_temperature=0.0,
            min_restatement_words=3,
        ),
    )
    extraction_lock = threading.Lock()

    def extract_one(task: dict) -> dict:
        date_str, turns = session_map[task["session_id"]]
        result = extractor.extract_targeted_evidence(
            turns=turns,
            session_id=task["session_id"],
            date_str=date_str,
            targets=task["targets"],
        )
        row = {
            "task_id": task["task_id"],
            "session_id": task["session_id"],
            "target_qids": sorted({target["qid"] for target in task["targets"]}),
            "target_count": len(task["targets"]),
            "success": result.success,
            "error": result.error,
            "memories": result.memories,
            "gold_fields_present": False,
        }
        with extraction_lock:
            with extraction_log.open("a") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    pending_extractions = [
        task for task in extraction_tasks
        if task["task_id"] not in completed_extractions
    ]
    with ThreadPoolExecutor(
        max_workers=min(args.extraction_concurrency, len(pending_extractions) or 1)
    ) as pool:
        futures = [pool.submit(extract_one, task) for task in pending_extractions]
        for completed, future in enumerate(as_completed(futures), 1):
            row = future.result()
            completed_extractions[row["task_id"]] = row
            if completed % 20 == 0 or completed == len(futures):
                print(
                    f"extraction: {completed}/{len(futures)} pending batches "
                    f"({len(extraction_tasks) - len(pending_extractions)} reused)",
                    flush=True,
                )
    extraction_tracker.write_summary()
    extraction_rows = [
        completed_extractions.get(task["task_id"])
        or next(
            row for row in load_jsonl(extraction_log)
            if row["task_id"] == task["task_id"]
        )
        for task in extraction_tasks
    ]
    write_jsonl(extraction_log, extraction_rows)

    existing_contents = {normalized_content(memory) for memory in memories}
    self_guided_memories = []
    for result in extraction_rows:
        for memory in result.get("memories") or []:
            key = normalized_content(memory)
            if key and key not in existing_contents:
                existing_contents.add(key)
                self_guided_memories.append(memory)
    augmented_memories = memories + self_guided_memories
    (OUT / "self_guided_memories.json").write_text(
        json.dumps(self_guided_memories, ensure_ascii=False, indent=2)
    )
    (OUT / "augmented_memories.json").write_text(
        json.dumps(augmented_memories, ensure_ascii=False)
    )

    d_manifest = json.loads(D_MANIFEST.read_text())
    d_base = d_manifest["simplified_global_config"]
    d_cat5 = d_manifest["cat5_exception_config"]
    d_configs = {
        shared.qid_of(qa): d_cat5 if int(qa.get("category", 0)) == 5 else d_base
        for qa in qa_items
    }
    _, b_configs, _ = shared.load_configs()
    qids = {shared.qid_of(qa) for qa in qa_items}
    if set(b_configs) != qids:
        raise ValueError("B per-query configuration map does not match QA set")

    embedder = shared.SentenceTransformer(str(shared.EMBED), device="cpu")
    base_index = MultiViewIndex(memories, embedder)
    augmented_index = MultiViewIndex(augmented_memories, embedder)
    shared.OUT = OUT
    shared.NAMESPACE = NAMESPACE
    arms = [
        ("D", d_configs, base_index),
        ("D_SG", d_configs, augmented_index),
        ("B", b_configs, base_index),
        ("B_SG", b_configs, augmented_index),
    ]
    for arm, configs, index in arms:
        shared.run_arm(
            arm, qa_items, configs, index, embedder, key_cfg, args.concurrency,
        )

    manifest = {
        "experiment": "gold-free self-guided targeted extraction four-arm fresh evaluation",
        "date": "2026-09-02",
        "queries": len(qa_items),
        "target_definition": "source fresh D f1 == 0 only",
        "target_queries": len(targets),
        "locator_top_k": 2,
        "locator_input_fields": ["qid", "question", "session_catalog", "top_k"],
        "locator_uses_gold_answer": False,
        "locator_uses_gold_evidence": False,
        "extraction_uses_gold_answer": False,
        "extraction_uses_gold_evidence": False,
        "locator_assignment_counts": dict(Counter(
            row["assignment_type"] for row in location_rows
        )),
        "selected_session_assignments": sum(
            len(row["selected_session_ids"]) for row in location_rows
        ),
        "extraction_batches": len(extraction_tasks),
        "successful_extraction_batches": sum(
            bool(row.get("success")) for row in extraction_rows
        ),
        "new_self_guided_memories": len(self_guided_memories),
        "base_memories": len(memories),
        "augmented_memories": len(augmented_memories),
        "arms": {
            "D": "Arm D config with base memories",
            "D_SG": "Arm D config with self-guided augmented memories",
            "B": "per-query B configs with base memories",
            "B_SG": "per-query B configs with self-guided augmented memories",
        },
        "namespace": NAMESPACE,
        "seed": SEED,
        "temperature": 0.0,
        "cache_bypass": True,
        "api_concurrency": args.concurrency,
        "locator_concurrency": args.locator_concurrency,
        "extraction_concurrency": args.extraction_concurrency,
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
