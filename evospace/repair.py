"""Self-guided memory repair: locate sessions, extract scoped evidence and audit it."""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


from .api_cache import APICacheTracker, make_tracked_llm_call
from .benchmarks import LoCoMoAdapter, MemBenchAdapter
from .evolution import EvolutionConfig, EvolutionEngine, _build_membench_indices
from .extractor import ExtractionConfig, MemoryExtractor
from .multi_retriever import MultiViewIndex, RetrievalConfig
from .self_guided_targeting import build_session_catalog, locate_sessions


def serialize_result(result: Any, arm: str, config_id: str) -> dict[str, Any]:
    value = asdict(result)
    return {
        "arm": arm,
        "qid": value.get("qid"),
        "qtype": value.get("qtype"),
        "category": value.get("category"),
        "question": value.get("question"),
        "prediction": value.get("prediction"),
        "reference": value.get("reference"),
        "f1": value.get("f1"),
        "metrics": value.get("metrics"),
        "retrieved_count": value.get("retrieved_count"),
        "retrieved_sources": value.get("retrieved_sources"),
        "config_id": config_id,
        "trajectory": value.get("trajectory"),
    }


def config_key(config: dict[str, Any]) -> str:
    raw = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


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
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def paired_summary(
    previous_rows: list[dict[str, Any]],
    current_rows: list[dict[str, Any]],
    *,
    qids: set[str] | None = None,
    bootstrap_seed: int = 20260903,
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
    for _ in range(10_000 if block_ids else 0):
        sampled = [rng.choice(block_ids) for _ in block_ids]
        values = [delta for block_id in sampled for delta in blocks[block_id]]
        draws.append(statistics.fmean(values))
    mean = statistics.fmean(deltas) if deltas else 0.0
    return {
        "n": len(selected),
        "previous_mean_f1": statistics.fmean(float(previous[qid]["f1"]) for qid in selected)
        if selected
        else 0.0,
        "current_mean_f1": statistics.fmean(float(current[qid]["f1"]) for qid in selected)
        if selected
        else 0.0,
        "mean_delta_f1": mean,
        "conversation_blocks": len(block_ids),
        "conversation_block_bootstrap_95_ci": [quantile(draws, 0.025), quantile(draws, 0.975)]
        if draws
        else [0.0, 0.0],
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
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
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


@dataclass
class RepairRun:
    output: Path
    provider: dict[str, Any]
    seed: int
    benchmark: str

    def key_config(self, stage: str, *, temperature: float) -> dict[str, Any]:
        return dict(self.provider, temperature=temperature, seed=self.seed, cache_bypass=False)

    def evaluate(
        self,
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
        round_dir = self.output / arm / f"round_{round_id}_{label}"
        output_path = round_dir / "query_results.jsonl"
        membench = self.benchmark == "membench"
        existing = load_jsonl(output_path)
        completed_qids = {str(row["qid"]) for row in existing}
        if len(completed_qids) != len(existing):
            raise RuntimeError(f"duplicate qids in partial evaluation: {output_path}")
        if not completed_qids <= {qid_of(qa) for qa in qa_items}:
            raise ValueError(f"Unrecognized question in checkpoint: {output_path}")
        if len(existing) == len(qa_items):
            tracker = APICacheTracker(
                ledger_path=round_dir / "api_calls.jsonl",
                summary_path=round_dir / "api_cache_summary.json",
            )
            tracker.load_existing_ledger()
            write_cache_summary(
                tracker,
                f"{arm}:round{round_id}:{label}:evaluation:resume",
                minimum_successful_responses=required_answer_generation_calls(existing)
                if membench
                else len(qa_items),
                require_all_logical_successes=not membench,
            )
            return existing
        round_dir.mkdir(parents=True, exist_ok=True)
        tracker = APICacheTracker(
            ledger_path=round_dir / "api_calls.jsonl",
            summary_path=round_dir / "api_cache_summary.json",
        )
        tracker.load_existing_ledger()
        llm = make_tracked_llm_call(
            self.key_config(f"{arm}:round{round_id}:{label}:evaluation", temperature=0.0),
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
            adapter=MemBenchAdapter(category_hints=True) if membench else LoCoMoAdapter(),
            llm_call_factory=lambda _: llm,
        )
        build_index = _build_membench_indices if membench else MultiViewIndex
        index = build_index(
            memories,
            embedder,
            query_scoped_targeting=query_scoped,
        )
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        config_table: dict[str, dict[str, Any]] = {}
        for qa in qa_items:
            qid = qid_of(qa)
            config = configs[qid]
            config_id = config_key(config)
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
                new_rows = [serialize_result(result, arm, config_id) for result in results]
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
        write_jsonl(output_path, rows)
        cache_summary = write_cache_summary(
            tracker,
            f"{arm}:round{round_id}:{label}:evaluation",
            minimum_successful_responses=required_answer_generation_calls(rows)
            if membench
            else len(qa_items),
            require_all_logical_successes=not membench,
        )
        write_json(
            round_dir / "summary.json",
            {
                "arm": arm,
                "round": round_id,
                "label": label,
                "queries": len(rows),
                ("mean_accuracy" if membench else "mean_f1"): statistics.fmean(
                    float(row["f1"]) for row in rows
                ),
                "memory_count": len(memories),
                "query_scoped_targeting": query_scoped,
                "funnel": funnel(rows),
                "duration_seconds": time.time() - started,
                "seed": self.seed,
                "temperature": 0.0,
                "cache_bypass": False,
                "logical_calls": cache_summary["logical_calls"],
                "successful_responses": cache_summary["successful_responses"],
                "provider_cache_hits": cache_summary["provider_cache_hits"],
                "overall_provider_hit_rate": cache_summary["overall_provider_hit_rate"],
                "cached_tokens": cache_summary["cached_tokens"],
                "cached_token_rate": cache_summary["cached_token_rate"],
            },
        )
        return rows

    def sg_scoped_additions(
        self,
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
        stage_dir = self.output / arm / f"round_{round_id}_sg_scoped"
        saved = stage_dir / "new_memories.json"
        target_path = stage_dir / "targets.jsonl"
        if saved.exists() and target_path.exists():
            targets = load_jsonl(target_path)
            return json.loads(saved.read_text()), {str(row["qid"]) for row in targets}
        stage_dir.mkdir(parents=True, exist_ok=True)
        targets = [
            {
                "qid": str(row["qid"]),
                "question": str(row["question"]),
                "sample_id": sample_id_of(row),
                "category": int(row["category"]),
                "source_f1": float(row["f1"]),
                "source_failure_layer": str(row["trajectory"]["layer_metrics"]["failure_layer"]),
            }
            for row in rows
            if float(row.get("f1") or 0.0) == 0.0
        ]
        write_jsonl(target_path, targets)
        target_qids = {str(target["qid"]) for target in targets}
        session_map = {session_id: (date_str, turns) for session_id, date_str, turns in sessions}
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
            self.key_config(f"{arm}:round{round_id}:sg_locator", temperature=0.0),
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
            result.update(
                {
                    "sample_id": target["sample_id"],
                    "category": target["category"],
                    "source_failure_layer": target["source_failure_layer"],
                    "gold_fields_present": False,
                }
            )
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
                targets_by_session[session_id].append(
                    {
                        "qid": row["qid"],
                        "question": row["question"],
                        "evidence_ids": [],
                    }
                )
        tasks = []
        for session_id, session_targets in sorted(targets_by_session.items()):
            for start in range(0, len(session_targets), batch_size):
                tasks.append(
                    {
                        "task_id": f"{session_id}::batch_{start // batch_size:03d}",
                        "session_id": session_id,
                        "targets": session_targets[start : start + batch_size],
                    }
                )

        extraction_dir = stage_dir / "extraction"
        extraction_dir.mkdir(parents=True, exist_ok=True)
        extraction_tracker = APICacheTracker(
            ledger_path=extraction_dir / "api_calls.jsonl",
            summary_path=extraction_dir / "api_cache_summary.json",
        )
        extraction_llm = make_tracked_llm_call(
            self.key_config(f"{arm}:round{round_id}:sg_extraction", temperature=0.0),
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
                    print(
                        f"{arm} R{round_id} SG extraction: {completed}/{len(futures)}", flush=True
                    )
        extraction_rows.sort(key=lambda row: str(row["task_id"]))
        write_jsonl(extraction_dir / "batch_results.jsonl", extraction_rows)
        write_cache_summary(
            extraction_tracker,
            f"{arm}:round{round_id}:sg_extraction",
            minimum_successful_responses=len(tasks),
        )

        existing_contents = {
            " ".join(str(memory.get("content") or "").lower().split()) for memory in memories
        }
        additions = []
        for row in extraction_rows:
            for memory in row.get("memories") or []:
                key = " ".join(str(memory.get("content") or "").lower().split())
                if key and key not in existing_contents:
                    existing_contents.add(key)
                    additions.append(memory)
        write_json(saved, additions)
        write_json(
            stage_dir / "summary.json",
            {
                "arm": arm,
                "round": round_id,
                "mechanism": "gold-free self-guided query-scoped targeted extraction",
                "target_queries": len(targets),
                "target_failure_layers": dict(
                    Counter(target["source_failure_layer"] for target in targets)
                ),
                "locator_assignments": sum(len(r["selected_session_ids"]) for r in location_rows),
                "extraction_batches": len(tasks),
                "new_memories": len(additions),
                "globally_visible": False,
                "scoped": True,
            },
        )
        return additions, target_qids
