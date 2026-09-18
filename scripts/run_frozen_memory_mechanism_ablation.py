#!/usr/bin/env python3
"""Frozen-D iterative ablation of native coverage and SG-scoped repair."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from sentence_transformers import SentenceTransformer

import run_three_arm_fresh_reeval as shared
from evolvemem.api_cache import APICacheTracker, make_tracked_llm_call
from evolvemem.benchmarks import LoCoMoAdapter
from evolvemem.diagnosis import _STOP
from evolvemem.evolution import EvolutionConfig, EvolutionEngine
from evolvemem.extractor import ExtractionConfig, MemoryExtractor
from evolvemem.multi_retriever import MultiViewIndex, RetrievalConfig
from evolvemem.self_guided_targeting import build_session_catalog, locate_sessions
from run_benchmark import _load_key_config, _merge_samples_for_evolution


torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


DATA = ROOT / "data/locomo10.json"
MEMORIES = shared.MEMORIES
EMBED = ROOT / "model/embedding"
D_MANIFEST = ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_arm_d_fresh_reeval/manifest.json"
OUT = ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_frozen_memory_mechanism_ablation"
SEED = 20260903
NAMESPACE = "frozen-d-memory-mechanism-ablation-20260903-v1"
KEY_FILE = ROOT / "openai_key.yaml"
MODEL = "qwen3.6-flash"
REASONING_EFFORT: str | None = None
ARMS = ("Arm0", "ArmN", "Arm1", "Arm2")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_cache_summary(
    tracker: APICacheTracker,
    stage: str,
    *,
    minimum_successful_responses: int = 0,
    require_all_logical_successes: bool = False,
) -> dict[str, Any]:
    summary = tracker.write_summary()
    successful = int(summary.get("successful_responses") or 0)
    if successful < minimum_successful_responses:
        raise RuntimeError(
            f"API execution audit failed in {stage}: "
            f"successful_responses={successful}, "
            f"required={minimum_successful_responses}"
        )
    if require_all_logical_successes:
        logical = int(summary.get("logical_calls") or 0)
        failed = int(summary.get("failed_calls") or 0)
        empty = int(summary.get("empty_responses") or 0)
        if successful != logical or failed or empty:
            raise RuntimeError(
                f"API execution audit failed in {stage}: "
                f"logical_calls={logical}, successful_responses={successful}, "
                f"failed_calls={failed}, empty_responses={empty}"
            )
    return summary


def required_answer_generation_calls(rows: list[dict[str, Any]]) -> int:
    """Count queries whose retrieved context requires an LLM answer call.

    The engine deliberately returns a fixed MCQ fallback when retrieval is
    empty. Those rows are valid evaluations, but they do not issue an API
    request and therefore must not be treated as missing ledger entries.
    """
    return sum(int(row.get("retrieved_count") or 0) > 0 for row in rows)


def qid_of(qa: dict[str, Any]) -> str:
    return str((qa.get("meta") or {}).get("qid") or "")


def sample_id_of(row: dict[str, Any]) -> str:
    return str(row["trajectory"]["input"]["sample_id"])


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (
        position - lower
    )


def paired_summary(
    previous_rows: list[dict[str, Any]],
    current_rows: list[dict[str, Any]],
    *,
    qids: set[str] | None = None,
    bootstrap_seed: int = SEED,
) -> dict[str, Any]:
    previous = {str(row["qid"]): row for row in previous_rows}
    current = {str(row["qid"]): row for row in current_rows}
    selected = sorted(set(previous) & set(current))
    if qids is not None:
        selected = [qid for qid in selected if qid in qids]
    deltas = [float(current[qid]["f1"]) - float(previous[qid]["f1"]) for qid in selected]
    blocks: dict[str, list[float]] = defaultdict(list)
    for qid, delta in zip(selected, deltas):
        blocks[sample_id_of(current[qid])].append(delta)
    block_ids = sorted(blocks)
    rng = random.Random(bootstrap_seed)
    draws = []
    for _ in range(10_000):
        sampled = [rng.choice(block_ids) for _ in block_ids]
        values = [delta for block_id in sampled for delta in blocks[block_id]]
        draws.append(statistics.fmean(values))
    mean = statistics.fmean(deltas) if deltas else 0.0
    return {
        "n": len(selected),
        "previous_mean_f1": statistics.fmean(
            float(previous[qid]["f1"]) for qid in selected
        ) if selected else 0.0,
        "current_mean_f1": statistics.fmean(
            float(current[qid]["f1"]) for qid in selected
        ) if selected else 0.0,
        "mean_delta_f1": mean,
        "conversation_blocks": len(block_ids),
        "conversation_block_bootstrap_95_ci": [
            quantile(draws, 0.025), quantile(draws, 0.975)
        ] if draws else [0.0, 0.0],
        "positive": sum(delta > 0 for delta in deltas),
        "negative": sum(delta < 0 for delta in deltas),
        "zero": sum(delta == 0 for delta in deltas),
    }


def funnel(rows: list[dict[str, Any]]) -> dict[str, Any]:
    layers = Counter()
    answer_in_memory = 0
    answer_in_context = 0
    correct = 0
    for row in rows:
        metrics = (row.get("trajectory") or {}).get("layer_metrics") or {}
        layers[str(metrics.get("failure_layer") or "unknown")] += 1
        answer_in_memory += bool(metrics.get("answer_in_memory"))
        answer_in_context += bool(metrics.get("answer_in_context"))
        correct += float(row.get("f1") or 0.0) >= 1.0
    return {
        "queries": len(rows),
        "answer_in_memory": answer_in_memory,
        "answer_in_context": answer_in_context,
        "correct": correct,
        "failure_layers": dict(sorted(layers.items())),
    }


def answer_context_transitions(
    previous_rows: list[dict[str, Any]],
    current_rows: list[dict[str, Any]],
    target_qids: set[str],
) -> dict[str, int]:
    previous = {str(row["qid"]): row for row in previous_rows}
    current = {str(row["qid"]): row for row in current_rows}
    counts = Counter()
    for qid in sorted(target_qids & set(previous) & set(current)):
        before = bool(previous[qid]["trajectory"]["layer_metrics"]["answer_in_context"])
        after = bool(current[qid]["trajectory"]["layer_metrics"]["answer_in_context"])
        counts[f"{str(before).lower()}->{str(after).lower()}"] += 1
    return dict(sorted(counts.items()))


def _retrieved_item_signature(item: dict[str, Any]) -> str:
    """Identify the rendered evidence even when legacy memory_id is null."""
    payload = {
        "memory_id": item.get("memory_id"),
        "content": item.get("content"),
        "persons": item.get("persons") or [],
        "timestamp": item.get("timestamp"),
        "location": item.get("location"),
        "entities": item.get("entities") or [],
        "topic": item.get("topic"),
        "session_id": item.get("session_id"),
        "source_sample_id": item.get("source_sample_id"),
        "source_date": item.get("source_date"),
        "dia_ids": item.get("dia_ids") or [],
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def retrieval_context_audit(
    previous_rows: list[dict[str, Any]],
    current_rows: list[dict[str, Any]],
    qids: set[str],
) -> dict[str, Any]:
    previous = {str(row["qid"]): row for row in previous_rows}
    current = {str(row["qid"]): row for row in current_rows}
    selected = sorted(qids & set(previous) & set(current))
    ordered_changes = 0
    set_changes = 0
    examples = []
    for qid in selected:
        before_items = previous[qid]["trajectory"]["retrieval"]["final_retrieved"]
        after_items = current[qid]["trajectory"]["retrieval"]["final_retrieved"]
        before = tuple(_retrieved_item_signature(item) for item in before_items)
        after = tuple(_retrieved_item_signature(item) for item in after_items)
        if before != after:
            ordered_changes += 1
            if len(examples) < 10:
                examples.append(qid)
        if set(before) != set(after):
            set_changes += 1
    return {
        "queries": len(selected),
        "ordered_context_changes": ordered_changes,
        "set_context_changes": set_changes,
        "zero_non_target_context_change": ordered_changes == 0,
        "changed_qid_examples": examples,
        "identity": "sha256(content_and_provenance); does not rely on nullable memory_id",
    }


def difference_in_differences_summary(
    treatment_previous: list[dict[str, Any]],
    treatment_current: list[dict[str, Any]],
    control_previous: list[dict[str, Any]],
    control_current: list[dict[str, Any]],
    *,
    qids: set[str],
    bootstrap_seed: int,
) -> dict[str, Any]:
    tp = {str(row["qid"]): row for row in treatment_previous}
    tc = {str(row["qid"]): row for row in treatment_current}
    cp = {str(row["qid"]): row for row in control_previous}
    cc = {str(row["qid"]): row for row in control_current}
    selected = sorted(qids & set(tp) & set(tc) & set(cp) & set(cc))
    deltas = [
        (float(tc[qid]["f1"]) - float(tp[qid]["f1"]))
        - (float(cc[qid]["f1"]) - float(cp[qid]["f1"]))
        for qid in selected
    ]
    blocks: dict[str, list[float]] = defaultdict(list)
    for qid, delta in zip(selected, deltas):
        blocks[sample_id_of(tc[qid])].append(delta)
    block_ids = sorted(blocks)
    rng = random.Random(bootstrap_seed)
    draws = []
    for _ in range(10_000):
        sampled = [rng.choice(block_ids) for _ in block_ids]
        values = [delta for block_id in sampled for delta in blocks[block_id]]
        draws.append(statistics.fmean(values))
    mean = statistics.fmean(deltas) if deltas else 0.0
    return {
        "n": len(selected),
        "mean_did_f1": mean,
        "conversation_blocks": len(block_ids),
        "conversation_block_bootstrap_95_ci": [
            quantile(draws, 0.025), quantile(draws, 0.975)
        ] if draws else [0.0, 0.0],
        "positive": sum(delta > 0 for delta in deltas),
        "negative": sum(delta < 0 for delta in deltas),
        "zero": sum(delta == 0 for delta in deltas),
    }


def key_config(stage: str, *, temperature: float) -> dict[str, Any]:
    config = dict(_load_key_config(str(KEY_FILE)))
    config.update({
        "model": MODEL,
        "temperature": temperature,
        "seed": SEED,
        "cache_bypass": False,
    })
    if REASONING_EFFORT is not None:
        config["reasoning_effort"] = REASONING_EFFORT
    return config


def d_configs(qa_items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    manifest = json.loads(D_MANIFEST.read_text())
    base = manifest["simplified_global_config"]
    cat5 = manifest["cat5_exception_config"]
    return {
        qid_of(qa): cat5 if int(qa.get("category", 0)) == 5 else base
        for qa in qa_items
    }


def evaluate(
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
) -> list[dict[str, Any]]:
    round_dir = OUT / arm / f"round_{round_id}_{label}"
    output_path = round_dir / "query_results.jsonl"
    existing = load_jsonl(output_path)
    if len(existing) == len(qa_items):
        tracker = APICacheTracker(
            ledger_path=round_dir / "api_calls.jsonl",
            summary_path=round_dir / "api_cache_summary.json",
        )
        tracker.load_existing_ledger()
        write_cache_summary(
            tracker,
            f"{arm}:round{round_id}:{label}:evaluation:resume",
            minimum_successful_responses=len(qa_items),
            require_all_logical_successes=True,
        )
        return existing
    completed_qids = {str(row["qid"]) for row in existing}
    if len(completed_qids) != len(existing):
        raise RuntimeError(f"duplicate qids in partial evaluation: {output_path}")
    round_dir.mkdir(parents=True, exist_ok=True)
    tracker = APICacheTracker(
        ledger_path=round_dir / "api_calls.jsonl",
        summary_path=round_dir / "api_cache_summary.json",
    )
    tracker.load_existing_ledger()
    llm = make_tracked_llm_call(
        key_config(f"{arm}:round{round_id}:{label}:evaluation", temperature=0.0),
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
        adapter=LoCoMoAdapter(),
        llm_call_factory=lambda _: llm,
    )
    index = MultiViewIndex(
        memories,
        embedder,
        query_scoped_targeting=query_scoped,
    )
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    config_table: dict[str, dict[str, Any]] = {}
    for qa in qa_items:
        qid = qid_of(qa)
        config = configs[qid]
        config_id = shared.config_key(config)
        config_table[config_id] = config
        grouped[config_id].append(qa)
    rows = list(existing)
    started = time.time()
    with output_path.open("a", encoding="utf-8") as output:
      for group_number, (config_id, group) in enumerate(grouped.items(), 1):
        pending = [qa for qa in group if qid_of(qa) not in completed_qids]
        if not pending:
            continue
        results = engine._evaluate_qa(
            index,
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
            f"incomplete evaluation {arm} R{round_id}: "
            f"{len(rows)}/{len(qa_items)}"
        )
    rows.sort(key=lambda row: str(row["qid"]))
    write_jsonl(output_path, rows)
    cache_summary = write_cache_summary(
        tracker,
        f"{arm}:round{round_id}:{label}:evaluation",
        minimum_successful_responses=len(qa_items),
        require_all_logical_successes=True,
    )
    write_json(round_dir / "summary.json", {
        "arm": arm,
        "round": round_id,
        "label": label,
        "queries": len(rows),
        "mean_f1": statistics.fmean(float(row["f1"]) for row in rows),
        "memory_count": len(memories),
        "query_scoped_targeting": query_scoped,
        "funnel": funnel(rows),
        "duration_seconds": time.time() - started,
        "seed": SEED,
        "temperature": 0.0,
        "cache_bypass": False,
        "logical_calls": cache_summary["logical_calls"],
        "successful_responses": cache_summary["successful_responses"],
        "provider_cache_hits": cache_summary["provider_cache_hits"],
        "overall_provider_hit_rate": cache_summary["overall_provider_hit_rate"],
        "cached_tokens": cache_summary["cached_tokens"],
        "cached_token_rate": cache_summary["cached_token_rate"],
    })
    return rows


def missing_keywords_native(
    rows: list[dict[str, Any]], memories: list[dict[str, Any]]
) -> list[str]:
    contents = " ".join(str(memory.get("content") or "").lower() for memory in memories)
    missing = []
    for row in rows:
        if float(row.get("f1") or 0.0) != 0.0:
            continue
        words = __import__("re").sub(
            r"[^a-z0-9\s]", " ", str(row.get("reference") or "").lower()
        ).split()
        for word in words:
            if len(word) > 3 and word not in _STOP and word not in contents:
                missing.append(word)
    return list(dict.fromkeys(missing))[:20]


def native_coverage_additions(
    *,
    arm: str,
    round_id: int,
    rows: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    sessions: list[tuple[str, str, list[dict]]],
) -> list[dict[str, Any]]:
    stage_dir = OUT / arm / f"round_{round_id}_native_coverage"
    saved = stage_dir / "new_memories.json"
    if saved.exists():
        return json.loads(saved.read_text())
    stage_dir.mkdir(parents=True, exist_ok=True)
    missing = missing_keywords_native(rows, memories)
    if len(missing) <= 5:
        additions: list[dict[str, Any]] = []
    else:
        tracker = APICacheTracker(
            ledger_path=stage_dir / "api_calls.jsonl",
            summary_path=stage_dir / "api_cache_summary.json",
        )
        llm = make_tracked_llm_call(
            key_config(
                f"{arm}:round{round_id}:native_coverage", temperature=0.1
            ),
            tracker,
        )
        extractor = MemoryExtractor(llm, ExtractionConfig())
        existing_content = " ".join(
            str(memory.get("content") or "").lower() for memory in memories
        )
        additions = []
        for session_id, date_str, turns in sessions:
            session_text = " ".join(
                str(turn.get("text") or "").lower() for turn in turns
            )
            matches = [word for word in missing[:10] if word.lower() in session_text]
            if not matches:
                continue
            session_contents = [
                str(memory.get("content") or "").lower()
                for memory in memories
                if memory.get("session_id") == session_id
            ]
            joined = " ".join(session_contents)
            still_missing = [word for word in matches if word.lower() not in joined]
            if not still_missing:
                continue
            result = extractor.extract_session(turns, session_id, date_str)
            for memory in result.memories:
                content_key = str(memory.get("content") or "").lower().strip()[:80]
                if content_key and content_key not in existing_content:
                    additions.append(memory)
                    existing_content += " " + str(memory.get("content") or "").lower()
        write_cache_summary(
            tracker, f"{arm}:round{round_id}:native_coverage"
        )
    write_json(saved, additions)
    write_json(stage_dir / "summary.json", {
        "arm": arm,
        "round": round_id,
        "mechanism": "native Stage-2 gold-keyword global re-extraction",
        "missing_keywords": missing,
        "triggered": len(missing) > 5,
        "new_memories": len(additions),
        "globally_visible": True,
        "scoped": False,
    })
    return additions


def sg_scoped_additions(
    *,
    arm: str,
    round_id: int,
    rows: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    sessions: list[tuple[str, str, list[dict]]],
    locator_concurrency: int,
    extraction_concurrency: int,
    batch_size: int,
) -> tuple[list[dict[str, Any]], set[str]]:
    stage_dir = OUT / arm / f"round_{round_id}_sg_scoped"
    saved = stage_dir / "new_memories.json"
    target_path = stage_dir / "targets.jsonl"
    if saved.exists() and target_path.exists():
        targets = load_jsonl(target_path)
        return json.loads(saved.read_text()), {str(row["qid"]) for row in targets}
    stage_dir.mkdir(parents=True, exist_ok=True)
    targets = [{
        "qid": str(row["qid"]),
        "question": str(row["question"]),
        "sample_id": sample_id_of(row),
        "category": int(row["category"]),
        "source_f1": float(row["f1"]),
        "source_failure_layer": str(
            row["trajectory"]["layer_metrics"]["failure_layer"]
        ),
    } for row in rows if float(row.get("f1") or 0.0) == 0.0]
    write_jsonl(target_path, targets)
    target_qids = {str(target["qid"]) for target in targets}
    session_map = {
        session_id: (date_str, turns) for session_id, date_str, turns in sessions
    }
    catalogs = {
        sample_id: build_session_catalog(memories, sample_id)
        for sample_id in sorted({str(target["sample_id"]) for target in targets})
    }

    locator_dir = stage_dir / "locator"
    locator_dir.mkdir(parents=True, exist_ok=True)
    locator_tracker = APICacheTracker(
        ledger_path=locator_dir / "api_calls.jsonl",
        summary_path=locator_dir / "api_cache_summary.json",
    )
    locator_llm = make_tracked_llm_call(
        key_config(f"{arm}:round{round_id}:sg_locator", temperature=0.0),
        locator_tracker,
    )
    location_rows: list[dict[str, Any]] = []
    location_lock = threading.Lock()

    def locate_one(target: dict[str, Any]) -> dict[str, Any]:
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
            "source_failure_layer": target["source_failure_layer"],
            "gold_fields_present": False,
        })
        with location_lock:
            location_rows.append(result)
        return result

    with ThreadPoolExecutor(max_workers=max(1, locator_concurrency)) as pool:
        futures = [pool.submit(locate_one, target) for target in targets]
        for completed, future in enumerate(as_completed(futures), 1):
            future.result()
            if completed % 50 == 0 or completed == len(futures):
                print(f"{arm} R{round_id} SG locator: {completed}/{len(futures)}", flush=True)
    location_rows.sort(key=lambda row: str(row["qid"]))
    write_jsonl(locator_dir / "results.jsonl", location_rows)
    write_cache_summary(
        locator_tracker,
        f"{arm}:round{round_id}:sg_locator",
        minimum_successful_responses=len(targets),
    )

    targets_by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in location_rows:
        for session_id in row["selected_session_ids"]:
            if session_id not in session_map:
                raise ValueError(f"locator selected unknown session: {session_id}")
            targets_by_session[session_id].append({
                "qid": row["qid"],
                "question": row["question"],
                "evidence_ids": [],
            })
    tasks = []
    for session_id, session_targets in sorted(targets_by_session.items()):
        for start in range(0, len(session_targets), batch_size):
            tasks.append({
                "task_id": f"{session_id}::batch_{start // batch_size:03d}",
                "session_id": session_id,
                "targets": session_targets[start:start + batch_size],
            })

    extraction_dir = stage_dir / "extraction"
    extraction_dir.mkdir(parents=True, exist_ok=True)
    extraction_tracker = APICacheTracker(
        ledger_path=extraction_dir / "api_calls.jsonl",
        summary_path=extraction_dir / "api_cache_summary.json",
    )
    extraction_llm = make_tracked_llm_call(
        key_config(f"{arm}:round{round_id}:sg_extraction", temperature=0.0),
        extraction_tracker,
    )
    extractor = MemoryExtractor(
        extraction_llm,
        ExtractionConfig(
            max_retries=3,
            llm_max_tokens=4096,
            llm_temperature=0.0,
            min_restatement_words=3,
        ),
    )
    extraction_rows: list[dict[str, Any]] = []
    extraction_lock = threading.Lock()

    def extract_one(task: dict[str, Any]) -> dict[str, Any]:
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
            "success": result.success,
            "error": result.error,
            "memories": result.memories,
            "gold_fields_present": False,
        }
        with extraction_lock:
            extraction_rows.append(row)
        return row

    with ThreadPoolExecutor(max_workers=max(1, extraction_concurrency)) as pool:
        futures = [pool.submit(extract_one, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), 1):
            future.result()
            if completed % 20 == 0 or completed == len(futures):
                print(f"{arm} R{round_id} SG extraction: {completed}/{len(futures)}", flush=True)
    extraction_rows.sort(key=lambda row: str(row["task_id"]))
    write_jsonl(extraction_dir / "batch_results.jsonl", extraction_rows)
    write_cache_summary(
        extraction_tracker,
        f"{arm}:round{round_id}:sg_extraction",
        minimum_successful_responses=len(tasks),
    )

    existing_contents = {
        " ".join(str(memory.get("content") or "").lower().split())
        for memory in memories
    }
    additions = []
    for row in extraction_rows:
        for memory in row.get("memories") or []:
            key = " ".join(str(memory.get("content") or "").lower().split())
            if key and key not in existing_contents:
                existing_contents.add(key)
                additions.append(memory)
    write_json(saved, additions)
    write_json(stage_dir / "summary.json", {
        "arm": arm,
        "round": round_id,
        "mechanism": "gold-free self-guided query-scoped targeted extraction",
        "target_queries": len(targets),
        "target_failure_layers": dict(Counter(
            target["source_failure_layer"] for target in targets
        )),
        "locator_assignments": 2 * len(targets),
        "extraction_batches": len(tasks),
        "new_memories": len(additions),
        "globally_visible": False,
        "scoped": True,
    })
    return additions, target_qids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--locator-concurrency", type=int, default=64)
    parser.add_argument("--extraction-concurrency", type=int, default=64)
    parser.add_argument("--extraction-batch-size", type=int, default=8)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    samples = LoCoMoAdapter().load(str(DATA))
    sessions, qa_items = _merge_samples_for_evolution(samples)
    base_memories = json.loads(MEMORIES.read_text())
    configs = d_configs(qa_items)
    if len(qa_items) != 1986 or len(base_memories) != 5149:
        raise ValueError("frozen full-LoCoMo inputs changed")
    if set(configs) != {qid_of(qa) for qa in qa_items}:
        raise ValueError("D config assignment does not cover all queries")

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "Frozen-D iterative memory-mechanism ablation",
        "date": "2026-09-03",
        "data": str(DATA),
        "data_sha256": sha256_file(DATA),
        "base_memories": str(MEMORIES),
        "base_memory_count": len(base_memories),
        "base_memory_sha256": sha256_file(MEMORIES),
        "queries": len(qa_items),
        "conversations": len(samples),
        "rounds_after_shared_r0": args.rounds,
        "arms": {
            "Arm0": "No incremental extraction",
            "ArmN": "Native Stage-2 gold-keyword global coverage extraction only",
            "Arm1": "Native coverage plus SG-scoped targeted extraction",
            "Arm2": "SG-scoped targeted extraction only",
        },
        "configuration": "Frozen Arm D simplified global plus Cat5 exception",
        "seed": SEED,
        "temperature_evaluation": 0.0,
        "temperature_native_extraction": 0.1,
        "temperature_sg": 0.0,
        "cache_bypass": False,
        "cache_policy": (
            "Provider prefix/KV cache is allowed. No prior answer/result file "
            "is reused across distinct arm/round passes; every pass invokes "
            "the API for every query. Each stage records logical call count, "
            "provider hit rate, cached-token count, and cached-token rate."
        ),
        "api_execution_rule": (
            "Each evaluation stage must record at least one successful API "
            "response per query; locator and extraction stages must record at "
            "least one successful response per target/task."
        ),
        "namespace": NAMESPACE,
        "api_concurrency": args.concurrency,
        "sg_promotion_guardrails": {
            "global_f1": "mean paired delta >= 0",
            "target_answer_in_context": "false->true count exceeds true->false count",
            "non_target_safety": (
                "pass immediately when non-target rendered retrieval context is "
                "byte-equivalent by content/provenance signature; otherwise use "
                "same-round Arm0 difference-in-differences and reject only "
                "statistically clear harm"
            ),
        },
        "sg_stop_rule": (
            "stop proposing SG additions after a promoted round whose global "
            "delta is < +0.01 or whose global conversation-block bootstrap "
            "95% CI contains zero; continue fresh no-op evaluations through R3"
        ),
        "native_fidelity": (
            "gold-reference missing-keyword detection, >5-keyword trigger, "
            "generic full-session re-extraction, globally visible append, no gate"
        ),
    }
    write_json(OUT / "manifest.json", manifest)
    if args.validate_only:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    embedder = SentenceTransformer(str(EMBED), device="cpu")
    shared_rows = evaluate(
        arm="shared",
        round_id=0,
        label="baseline",
        memories=base_memories,
        qa_items=qa_items,
        configs=configs,
        embedder=embedder,
        concurrency=args.concurrency,
        query_scoped=False,
    )
    states = {
        arm: {
            "memories": list(base_memories),
            "rows": shared_rows,
            "sg_active": arm in ("Arm1", "Arm2"),
            "has_scoped": False,
        }
        for arm in ARMS
    }
    round_no_change_controls: dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}

    for round_id in range(1, args.rounds + 1):
        for arm in ARMS:
            state = states[arm]
            previous_rows = state["rows"]
            candidate_memories = list(state["memories"])
            native_additions: list[dict[str, Any]] = []
            sg_additions: list[dict[str, Any]] = []
            target_qids: set[str] = set()

            if arm in ("ArmN", "Arm1"):
                native_additions = native_coverage_additions(
                    arm=arm,
                    round_id=round_id,
                    rows=previous_rows,
                    memories=candidate_memories,
                    sessions=sessions,
                )
                candidate_memories.extend(native_additions)
            if arm in ("Arm1", "Arm2") and state["sg_active"]:
                sg_additions, target_qids = sg_scoped_additions(
                    arm=arm,
                    round_id=round_id,
                    rows=previous_rows,
                    memories=candidate_memories,
                    sessions=sessions,
                    locator_concurrency=args.locator_concurrency,
                    extraction_concurrency=args.extraction_concurrency,
                    batch_size=args.extraction_batch_size,
                )
                candidate_memories.extend(sg_additions)

            candidate_rows = evaluate(
                arm=arm,
                round_id=round_id,
                label="candidate",
                memories=candidate_memories,
                qa_items=qa_items,
                configs=configs,
                embedder=embedder,
                concurrency=args.concurrency,
                query_scoped=(state["has_scoped"] or bool(sg_additions)),
            )
            overall = paired_summary(previous_rows, candidate_rows)
            target_summary = paired_summary(
                previous_rows,
                candidate_rows,
                qids=target_qids,
                bootstrap_seed=SEED + round_id,
            ) if target_qids else None
            non_target_qids = (
                {str(row["qid"]) for row in previous_rows} - target_qids
            )
            non_target = paired_summary(
                previous_rows,
                candidate_rows,
                qids=non_target_qids,
                bootstrap_seed=SEED + 100 + round_id,
            ) if target_qids else None
            transitions = answer_context_transitions(
                previous_rows, candidate_rows, target_qids
            ) if target_qids else {}
            non_target_context = retrieval_context_audit(
                previous_rows, candidate_rows, non_target_qids
            ) if target_qids else None

            if arm == "Arm0":
                round_no_change_controls[round_id] = (previous_rows, candidate_rows)
            non_target_did = None
            if target_qids and round_id in round_no_change_controls:
                control_previous, control_current = round_no_change_controls[round_id]
                non_target_did = difference_in_differences_summary(
                    previous_rows,
                    candidate_rows,
                    control_previous,
                    control_current,
                    qids=non_target_qids,
                    bootstrap_seed=SEED + 200 + round_id,
                )

            sg_proposed = bool(sg_additions)
            sg_promoted = False
            non_target_safety_pass = None
            non_target_safety_method = None
            if sg_proposed:
                false_true = transitions.get("false->true", 0)
                true_false = transitions.get("true->false", 0)
                if non_target_context["zero_non_target_context_change"]:
                    non_target_safety_pass = True
                    non_target_safety_method = "zero_rendered_context_change"
                elif non_target_did is not None:
                    did_ci = non_target_did["conversation_block_bootstrap_95_ci"]
                    non_target_safety_pass = did_ci[1] >= 0.0
                    non_target_safety_method = "same_round_arm0_difference_in_differences"
                else:
                    non_target_ci = non_target[
                        "conversation_block_bootstrap_95_ci"
                    ]
                    non_target_safety_pass = non_target_ci[1] >= 0.0
                    non_target_safety_method = "unadjusted_fallback"
                sg_promoted = bool(
                    overall["mean_delta_f1"] >= 0.0
                    and false_true > true_false
                    and non_target_safety_pass
                )

            if not sg_proposed or sg_promoted:
                committed_memories = candidate_memories
                committed_rows = candidate_rows
                state["has_scoped"] = state["has_scoped"] or bool(sg_additions)
            else:
                committed_memories = candidate_memories[:-len(sg_additions)]
                if arm == "Arm1" and native_additions:
                    committed_rows = evaluate(
                        arm=arm,
                        round_id=round_id,
                        label="sg_rollback_native_only",
                        memories=committed_memories,
                        qa_items=qa_items,
                        configs=configs,
                        embedder=embedder,
                        concurrency=args.concurrency,
                        query_scoped=state["has_scoped"],
                    )
                else:
                    committed_rows = previous_rows

            if sg_proposed and sg_promoted:
                ci = overall["conversation_block_bootstrap_95_ci"]
                if overall["mean_delta_f1"] < 0.01 or ci[0] <= 0.0 <= ci[1]:
                    state["sg_active"] = False
            elif sg_proposed and not sg_promoted:
                state["sg_active"] = False

            state["memories"] = committed_memories
            state["rows"] = committed_rows
            write_json(OUT / arm / f"round_{round_id}_decision.json", {
                "arm": arm,
                "round": round_id,
                "native_new_memories": len(native_additions),
                "sg_new_memories": len(sg_additions),
                "sg_target_queries": len(target_qids),
                "sg_proposed": sg_proposed,
                "sg_promoted": sg_promoted if sg_proposed else None,
                "sg_active_next_round": state["sg_active"],
                "overall": overall,
                "targets": target_summary,
                "non_targets": non_target,
                "non_target_context_audit": non_target_context,
                "non_target_did_vs_same_round_arm0": non_target_did,
                "non_target_safety_pass": non_target_safety_pass,
                "non_target_safety_method": non_target_safety_method,
                "target_answer_in_context_transitions": transitions,
                "candidate_funnel": funnel(candidate_rows),
                "committed_funnel": funnel(committed_rows),
                "candidate_memory_count": len(candidate_memories),
                "committed_memory_count": len(committed_memories),
            })
            write_json(
                OUT / arm / f"round_{round_id}_committed_memories.json",
                committed_memories,
            )

    write_json(OUT / "status.json", {
        "status": "COMPLETE",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rounds": args.rounds,
        "arms": {
            arm: {
                "memory_count": len(states[arm]["memories"]),
                "mean_f1": statistics.fmean(
                    float(row["f1"]) for row in states[arm]["rows"]
                ),
                "sg_active": states[arm]["sg_active"],
            }
            for arm in ARMS
        },
    })


if __name__ == "__main__":
    main()
