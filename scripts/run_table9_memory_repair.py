#!/usr/bin/env python3
"""Run the LoCoMo Table-9 Random/Coverage memory-repair ablation.

The runner deliberately starts from the already-frozen EvolveMem-2.0
configuration selected independently for each seed.  It does not mutate any
of the historical baseline files.  Each repair arm gets its own target,
locator, extraction, candidate-evaluation, and audit records so that a run can
be resumed without silently changing the intervention.

Protocol used here
------------------
* The repair budget is the number of R1 SG targets in the corresponding
  frozen EvolveMem seed (404/379/392 for the three full runs).
* The candidate pool is the frozen baseline's exact-zero-F1 questions and
  includes category 5, matching the registered EvolveMem R1 target pool.
* Random Repair samples that pool with a seed-stable RNG, then uses the normal
  gold-free top-2 session locator and targeted evidence extractor.
* Coverage Repair ranks the same failed-question pool by the missing-token
  coverage gap in the frozen retrieved context, keeps the same budget, uses
  the same gold-free locator, and performs one full-session re-extraction per
  selected session.  Full-session additions are globally visible, matching
  the native coverage hook; the selector's use of the frozen reference is
  recorded explicitly as a gold-aware diagnostic (the extraction prompt never
  receives the reference or evidence annotations).

The answer harness is the exact ``EvolutionEngine._evaluate_qa`` path used by
the frozen EvolveMem runs, with the per-seed frozen RetrievalConfig loaded
from their manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import run_frozen_memory_mechanism_ablation as memory_loop
import run_three_arm_fresh_reeval as shared
from evolvemem.api_cache import APICacheTracker, make_tracked_llm_call
from evolvemem.benchmarks import LoCoMoAdapter
from evolvemem.extractor import ExtractionConfig, MemoryExtractor
from evolvemem.self_guided_targeting import build_session_catalog, locate_sessions
from run_benchmark import _load_key_config, _merge_samples_for_evolution
from sentence_transformers import SentenceTransformer


DATA = ROOT / "data/locomo10.json"
MEMORIES = ROOT / "data/Users/zhugaofeng/project/EvolveMemory-cluster/data/extracted_memories.json"
BASELINE_ROOT = (
    ROOT
    / "exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed"
)
DEFAULT_OUT = ROOT / "exp/locomo/qwen3.6-flash/table9_memory_repair_20260915"
DEFAULT_SEEDS = (20260903, 20260904, 20260905)
MODEL = "qwen3.6-flash"
EXPECTED_QA = 1986
EXPECTED_MEMORIES = 5149

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do",
    "does", "for", "from", "had", "has", "have", "he", "her", "his",
    "how", "i", "in", "is", "it", "its", "of", "on", "or", "she",
    "that", "the", "their", "them", "they", "this", "to", "was", "were",
    "what", "when", "where", "which", "who", "why", "with", "you", "your",
}

# The evaluation recorder is installed around the existing harness factory
# for one arm at a time.  This avoids changing the production evaluator while
# retaining raw request/response evidence for this experiment.
_EVAL_RAW_PATH: Path | None = None
_EVAL_RAW_STAGE = "evaluation"
_EVAL_FACTORY_LOCK = threading.Lock()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def append_jsonl(path: Path, row: dict[str, Any], lock: threading.Lock) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def normalized_content(value: Any) -> str:
    return " ".join(str(value or "").lower().split())


def tokens(value: Any) -> list[str]:
    return [token for token in _TOKEN_RE.findall(str(value or "").lower())]


def qid_of(qa: dict[str, Any]) -> str:
    return str((qa.get("meta") or {}).get("qid") or "")


def sample_id_of_row(row: dict[str, Any]) -> str:
    trajectory = row.get("trajectory") or {}
    return str((trajectory.get("input") or {}).get("sample_id") or "")


class RawCallRecorder:
    """Thread-safe raw request/response journal around an LLM callable."""

    def __init__(self, base_call: Callable, path: Path, stage: str):
        self.base_call = base_call
        self.path = path
        self.stage = stage
        self.lock = threading.Lock()
        self.sequence = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.model_name = getattr(base_call, "model_name", None)
        self.base_url = getattr(base_call, "base_url", None)

    def _next_id(self) -> str:
        with self.lock:
            self.sequence += 1
            return f"{self.stage}-{self.sequence:08d}-{uuid.uuid4().hex[:8]}"

    def _append(self, row: dict[str, Any]) -> None:
        with self.lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()

    def __call__(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> str:
        call_id = self._next_id()
        request = {
            "event": "request",
            "call_id": call_id,
            "stage": self.stage,
            "timestamp": time.time(),
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "model": self.model_name,
        }
        self._append(request)
        started = time.time()
        error = None
        try:
            response = self.base_call(messages, max_tokens, temperature)
        except Exception as exc:  # pragma: no cover - provider wrapper normally catches
            error = f"{type(exc).__name__}: {exc}"
            response = ""
        self._append({
            "event": "response",
            "call_id": call_id,
            "stage": self.stage,
            "timestamp": time.time(),
            "latency_seconds": time.time() - started,
            "response": response or "",
            "success": bool(response),
            "error": error,
        })
        return response or ""


def tracked_call(
    cfg: dict[str, Any], tracker: APICacheTracker, raw_path: Path, stage: str
) -> RawCallRecorder:
    base = make_tracked_llm_call(cfg, tracker)
    return RawCallRecorder(base, raw_path, stage)


def _evaluation_factory(
    cfg: dict[str, Any], tracker: APICacheTracker
) -> RawCallRecorder:
    """Factory injected into the historical evaluator for raw answer logs."""
    base = make_tracked_llm_call(cfg, tracker)
    path = _EVAL_RAW_PATH
    if path is None:
        # Defensive fallback; the normal path is set by evaluate_candidate.
        path = DEFAULT_OUT / "unscoped_evaluation_raw_calls.jsonl"
    return RawCallRecorder(base, path, _EVAL_RAW_STAGE)


def _install_evaluation_recorder() -> Any:
    global _EVAL_FACTORY_LOCK
    with _EVAL_FACTORY_LOCK:
        original = memory_loop.make_tracked_llm_call
        memory_loop.make_tracked_llm_call = _evaluation_factory
    return original


def _restore_evaluation_factory(original: Any) -> None:
    with _EVAL_FACTORY_LOCK:
        memory_loop.make_tracked_llm_call = original


def frozen_paths(seed: int) -> dict[str, Path]:
    seed_root = BASELINE_ROOT / f"seed_{seed}"
    return {
        "seed_root": seed_root,
        "memory_manifest": seed_root / "memory_evolution/manifest.json",
        "baseline_dir": seed_root / "memory_evolution/EvolveMem2/round_0_frozen_config_baseline",
        "r1_dir": seed_root / "memory_evolution/EvolveMem2/round_1_sg_scoped",
    }


def load_seed_inputs(seed: int) -> dict[str, Any]:
    paths = frozen_paths(seed)
    manifest = json.loads(paths["memory_manifest"].read_text())
    baseline_rows = load_jsonl(paths["baseline_dir"] / "query_results.jsonl")
    r1_targets = load_jsonl(paths["r1_dir"] / "targets.jsonl")
    if len(baseline_rows) != EXPECTED_QA:
        raise ValueError(f"seed {seed}: baseline rows={len(baseline_rows)}")
    qids = [str(row.get("qid") or "") for row in baseline_rows]
    if len(set(qids)) != EXPECTED_QA or any(not qid for qid in qids):
        raise ValueError(f"seed {seed}: baseline qids are not unique")
    config = dict(manifest["frozen_config"])
    # Validate against the exact dataclass surface used by the harness.
    from evolvemem.multi_retriever import RetrievalConfig

    RetrievalConfig(**config)
    return {
        "paths": paths,
        "manifest": manifest,
        "config": config,
        "baseline_rows": baseline_rows,
        "r1_targets": r1_targets,
        "baseline_f1": statistics.fmean(float(row["f1"]) for row in baseline_rows),
        "baseline_sha256": sha256_file(paths["baseline_dir"] / "query_results.jsonl"),
    }


def coverage_gap(row: dict[str, Any], all_memory_text: str) -> dict[str, Any]:
    """Compute a deterministic reference-token gap from frozen retrieval."""
    reference = str(row.get("reference") or "")
    required = []
    seen = set()
    for token in tokens(reference):
        if len(token) < 2 or token in _STOP or token in seen:
            continue
        seen.add(token)
        required.append(token)
    retrieved = ((row.get("trajectory") or {}).get("retrieval") or {}).get(
        "final_retrieved", []
    )
    retrieved_text = " ".join(str(item.get("content") or "") for item in retrieved)
    retrieved_tokens = set(tokens(retrieved_text))
    global_tokens = set(tokens(all_memory_text))
    missing_retrieved = [token for token in required if token not in retrieved_tokens]
    missing_global = [token for token in required if token not in global_tokens]
    denominator = max(1, len(required))
    return {
        "required_tokens": required,
        "retrieved_covered_tokens": [token for token in required if token in retrieved_tokens],
        "missing_retrieved_tokens": missing_retrieved,
        "missing_global_tokens": missing_global,
        "coverage": (len(required) - len(missing_retrieved)) / denominator,
        "coverage_gap": len(missing_retrieved) / denominator,
        "missing_count": len(missing_retrieved),
        "global_missing_count": len(missing_global),
        "retrieved_count": len(retrieved),
    }


def choose_targets(
    *,
    seed: int,
    baseline_rows: list[dict[str, Any]],
    base_memories: list[dict[str, Any]],
    budget: int,
    random_pool: str,
    arm: str,
    qid_subset: set[str] | None = None,
) -> list[dict[str, Any]]:
    rows = [row for row in baseline_rows if qid_subset is None or str(row["qid"]) in qid_subset]
    failed = [row for row in rows if float(row.get("f1") or 0.0) == 0.0]
    if random_pool == "failed":
        pool = failed
    elif random_pool == "all":
        pool = rows
    else:  # pragma: no cover - argparse guards this
        raise ValueError(f"unknown random pool: {random_pool}")
    if arm == "random":
        rng = random.Random(seed + 910_000)
        ordered = list(pool)
        rng.shuffle(ordered)
        selected = ordered[: min(int(budget), len(ordered))]
    elif arm == "coverage":
        all_memory_text = " ".join(str(memory.get("content") or "") for memory in base_memories)
        scored = []
        for row in failed:
            gap = coverage_gap(row, all_memory_text)
            scored.append((row, gap))
        scored.sort(key=lambda item: (
            -int(item[1]["missing_count"]),
            -float(item[1]["coverage_gap"]),
            -int(item[1]["global_missing_count"]),
            str(item[0]["qid"]),
        ))
        selected = [row for row, _ in scored[: min(int(budget), len(scored))]]
    else:  # pragma: no cover - argparse guards this
        raise ValueError(f"unknown arm: {arm}")

    gap_by_qid = {}
    if arm == "coverage":
        all_memory_text = " ".join(str(memory.get("content") or "") for memory in base_memories)
        gap_by_qid = {
            str(row["qid"]): coverage_gap(row, all_memory_text)
            for row in selected
        }
    targets = []
    for row in selected:
        target = {
            "qid": str(row["qid"]),
            "question": str(row.get("question") or ""),
            "sample_id": sample_id_of_row(row),
            "category": int(row.get("category") or 0),
            "source_f1": float(row.get("f1") or 0.0),
            "source_failure_layer": str(
                ((row.get("trajectory") or {}).get("layer_metrics") or {}).get(
                    "failure_layer", "unknown"
                )
            ),
        }
        if gap_by_qid:
            target["coverage_gap"] = gap_by_qid[target["qid"]]
        targets.append(target)
    return targets


def validate_targets(targets: list[dict[str, Any]], qa_by_qid: dict[str, dict[str, Any]]) -> None:
    qids = [str(target.get("qid") or "") for target in targets]
    if len(qids) != len(set(qids)) or any(qid not in qa_by_qid for qid in qids):
        raise ValueError("target qids are not unique or are absent from QA")
    for target in targets:
        if target["sample_id"] != str(qa_by_qid[target["qid"]].get("_sample_id") or ""):
            raise ValueError(f"sample mismatch for target {target['qid']}")


def seed_key_cfg(seed: int, *, temperature: float) -> dict[str, Any]:
    cfg = dict(_load_key_config(str(ROOT / "openai_key.yaml")))
    cfg.update({
        "model": MODEL,
        "temperature": temperature,
        "seed": seed,
        # Keep provider cache enabled, as in the historical frozen runs.  The
        # arm/stage-specific prompt and tracker paths still prevent local row
        # replay while permitting safe provider prefix reuse.
        "cache_bypass": False,
    })
    return cfg


def run_locator(
    *,
    seed: int,
    arm: str,
    targets: list[dict[str, Any]],
    base_memories: list[dict[str, Any]],
    session_map: dict[str, tuple[str, list[dict[str, Any]]]],
    out_dir: Path,
    concurrency: int,
    resume: bool,
) -> list[dict[str, Any]]:
    stage = out_dir / "locator"
    stage.mkdir(parents=True, exist_ok=True)
    result_path = stage / "results.jsonl"
    existing = {str(row["qid"]): row for row in load_jsonl(result_path)} if resume else {}
    if len(existing) == len(targets):
        rows = [existing[target["qid"]] for target in targets]
        write_jsonl(result_path, rows)
        return rows

    tracker = APICacheTracker(
        ledger_path=stage / "api_calls.jsonl",
        summary_path=stage / "api_cache_summary.json",
    )
    if resume:
        tracker.load_existing_ledger()
    raw_path = stage / "raw_calls.jsonl"
    llm = tracked_call(seed_key_cfg(seed, temperature=0.0), tracker, raw_path, f"{arm}-locator")
    catalogs = {
        sample_id: build_session_catalog(base_memories, sample_id)
        for sample_id in sorted({target["sample_id"] for target in targets})
    }
    lock = threading.Lock()
    result_rows = dict(existing)

    def locate_one(target: dict[str, Any]) -> dict[str, Any]:
        result = locate_sessions(
            llm_call=llm,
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
            "target_selection": target,
        })
        with lock:
            result_rows[target["qid"]] = result
        return result

    pending = [target for target in targets if target["qid"] not in result_rows]
    with ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(pending) or 1))) as pool:
        futures = [pool.submit(locate_one, target) for target in pending]
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            if done % 50 == 0 or done == len(futures):
                print(f"seed={seed} {arm} locator {done}/{len(futures)}", flush=True)
    rows = [result_rows[target["qid"]] for target in targets]
    for row in rows:
        if set(row.get("request_payload") or {}) != {"qid", "question", "top_k", "session_catalog"}:
            raise ValueError(f"locator gold/request-field audit failed for {row['qid']}")
        selected = row.get("selected_session_ids") or []
        if len(selected) != 2:
            raise ValueError(f"locator did not return top-2 for {row['qid']}: {selected}")
        for session_id in selected:
            if session_id not in session_map or not session_id.startswith(row["sample_id"] + "::"):
                raise ValueError(f"locator selected foreign session {session_id}")
    write_jsonl(result_path, rows)
    summary = tracker.write_summary()
    write_json(stage / "summary.json", {
        "arm": arm,
        "seed": seed,
        "targets": len(targets),
        "selected_session_assignments": sum(len(row["selected_session_ids"]) for row in rows),
        "assignment_types": dict(Counter(str(row.get("assignment_type")) for row in rows)),
        "gold_fields_present": False,
        "api": summary,
    })
    return rows


def deduplicate_additions(
    *,
    base_memories: list[dict[str, Any]],
    records: list[dict[str, Any]],
    arm: str,
    selected_qids: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deduplicate by normalized content without losing target scope."""
    base_keys = {normalized_content(memory.get("content")) for memory in base_memories}
    additions: dict[str, dict[str, Any]] = {}
    rejected = Counter()
    for record in records:
        for raw_memory in record.get("memories") or []:
            memory = dict(raw_memory)
            content_key = normalized_content(memory.get("content"))
            if not content_key:
                rejected["empty_content"] += 1
                continue
            session_id = str(memory.get("session_id") or record.get("session_id") or "")
            if not session_id:
                rejected["missing_session_id"] += 1
                continue
            memory["session_id"] = session_id
            if arm == "random":
                qids = sorted({str(qid) for qid in memory.get("target_qids") or []} & selected_qids)
                if not qids:
                    rejected["random_missing_target_qids"] += 1
                    continue
                memory["target_qids"] = qids
                memory["repair_scope"] = "query_scoped"
            else:
                # Full-session/native coverage additions are globally visible.
                memory.pop("target_qids", None)
                memory["repair_scope"] = "global"
            memory["repair_arm"] = arm
            memory["repair_round"] = 1
            if content_key in base_keys:
                rejected["duplicate_of_base"] += 1
                continue
            prior = additions.get(content_key)
            if prior is None:
                additions[content_key] = memory
                continue
            if arm == "random":
                prior["target_qids"] = sorted(
                    set(prior.get("target_qids") or [])
                    | set(memory.get("target_qids") or [])
                )
            for field in ("verbatim_spans", "dia_ids", "keywords", "persons", "entities"):
                merged = list(prior.get(field) or [])
                for value in memory.get(field) or []:
                    if value not in merged:
                        merged.append(value)
                if merged:
                    prior[field] = merged
            rejected["duplicate_within_repair"] += 1
    return list(additions.values()), dict(rejected)


def run_random_extraction(
    *,
    seed: int,
    arm: str,
    targets: list[dict[str, Any]],
    locations: list[dict[str, Any]],
    session_map: dict[str, tuple[str, list[dict[str, Any]]]],
    base_memories: list[dict[str, Any]],
    out_dir: Path,
    concurrency: int,
    batch_size: int,
    resume: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stage = out_dir / "extraction"
    stage.mkdir(parents=True, exist_ok=True)
    target_by_qid = {target["qid"]: target for target in targets}
    tasks_by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for location in locations:
        for session_id in location["selected_session_ids"]:
            target = target_by_qid[location["qid"]]
            tasks_by_session[session_id].append({
                "qid": target["qid"],
                "question": target["question"],
                # Deliberately empty: no annotated evidence is supplied.
                "evidence_ids": [],
            })
    tasks = []
    for session_id, session_targets in sorted(tasks_by_session.items()):
        for start in range(0, len(session_targets), batch_size):
            tasks.append({
                "task_id": f"{session_id}::batch_{start // batch_size:03d}",
                "session_id": session_id,
                "targets": session_targets[start : start + batch_size],
            })
    result_path = stage / "batch_results.jsonl"
    existing = {
        str(row["task_id"]): row for row in load_jsonl(result_path)
    } if resume else {}
    tracker = APICacheTracker(
        ledger_path=stage / "api_calls.jsonl",
        summary_path=stage / "api_cache_summary.json",
    )
    if resume:
        tracker.load_existing_ledger()
    llm = tracked_call(seed_key_cfg(seed, temperature=0.0), tracker, stage / "raw_calls.jsonl", f"{arm}-targeted-extraction")
    extractor = MemoryExtractor(
        llm,
        ExtractionConfig(
            max_retries=3,
            llm_max_tokens=4096,
            llm_temperature=0.0,
            min_restatement_words=3,
        ),
    )
    rows_by_task = dict(existing)
    lock = threading.Lock()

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
            "target_count": len(task["targets"]),
            "request_targets": task["targets"],
            "success": result.success,
            "error": result.error,
            "memories": result.memories,
            "gold_fields_present": False,
        }
        with lock:
            rows_by_task[task["task_id"]] = row
        return row

    pending = [task for task in tasks if task["task_id"] not in rows_by_task]
    with ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(pending) or 1))) as pool:
        futures = [pool.submit(extract_one, task) for task in pending]
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            if done % 20 == 0 or done == len(futures):
                print(f"seed={seed} {arm} targeted extraction {done}/{len(futures)}", flush=True)
    rows = [rows_by_task[task["task_id"]] for task in tasks]
    write_jsonl(result_path, rows)
    api_summary = tracker.write_summary()
    selected_qids = set(target_by_qid)
    additions, rejected = deduplicate_additions(
        base_memories=base_memories,
        records=rows,
        arm="random",
        selected_qids=selected_qids,
    )
    write_json(stage / "new_memories.json", additions)
    write_json(stage / "dedup_audit.json", rejected)
    summary = {
        "arm": arm,
        "seed": seed,
        "target_queries": len(targets),
        "selected_session_assignments": sum(len(row["target_qids"]) for row in rows),
        "extraction_batches": len(tasks),
        "successful_batches": sum(bool(row.get("success")) for row in rows),
        "new_memories": len(additions),
        "globally_visible": False,
        "scoped": True,
        "gold_fields_present": False,
        "dedup_rejected": rejected,
        "api": api_summary,
    }
    write_json(stage / "summary.json", summary)
    return additions, summary


def run_coverage_extraction(
    *,
    seed: int,
    arm: str,
    targets: list[dict[str, Any]],
    locations: list[dict[str, Any]],
    session_map: dict[str, tuple[str, list[dict[str, Any]]]],
    base_memories: list[dict[str, Any]],
    out_dir: Path,
    concurrency: int,
    resume: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stage = out_dir / "extraction"
    stage.mkdir(parents=True, exist_ok=True)
    selected_sessions = sorted({
        session_id
        for location in locations
        for session_id in location["selected_session_ids"]
    })
    result_path = stage / "session_results.jsonl"
    existing = {
        str(row["session_id"]): row for row in load_jsonl(result_path)
    } if resume else {}
    tracker = APICacheTracker(
        ledger_path=stage / "api_calls.jsonl",
        summary_path=stage / "api_cache_summary.json",
    )
    if resume:
        tracker.load_existing_ledger()
    # Native coverage extraction historically uses the default extractor
    # temperature (0.1), unlike targeted evidence extraction (0.0).
    llm = tracked_call(seed_key_cfg(seed, temperature=0.1), tracker, stage / "raw_calls.jsonl", f"{arm}-full-session-extraction")
    extractor = MemoryExtractor(llm, ExtractionConfig())
    rows_by_session = dict(existing)
    lock = threading.Lock()

    def extract_one(session_id: str) -> dict[str, Any]:
        date_str, turns = session_map[session_id]
        result = extractor.extract_session(turns, session_id, date_str)
        row = {
            "session_id": session_id,
            "turn_count": len(turns),
            "success": result.success,
            "error": result.error,
            "memories": result.memories,
            "gold_fields_present": False,
        }
        with lock:
            rows_by_session[session_id] = row
        return row

    pending = [session_id for session_id in selected_sessions if session_id not in rows_by_session]
    with ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(pending) or 1))) as pool:
        futures = [pool.submit(extract_one, session_id) for session_id in pending]
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            if done % 20 == 0 or done == len(futures):
                print(f"seed={seed} {arm} full-session extraction {done}/{len(futures)}", flush=True)
    rows = [rows_by_session[session_id] for session_id in selected_sessions]
    write_jsonl(result_path, rows)
    api_summary = tracker.write_summary()
    additions, rejected = deduplicate_additions(
        base_memories=base_memories,
        records=rows,
        arm="coverage",
        selected_qids=set(),
    )
    write_json(stage / "new_memories.json", additions)
    write_json(stage / "dedup_audit.json", rejected)
    target_to_sessions = {
        location["qid"]: list(location["selected_session_ids"])
        for location in locations
    }
    summary = {
        "arm": arm,
        "seed": seed,
        "target_queries": len(targets),
        "selected_sessions": len(selected_sessions),
        "target_to_sessions": target_to_sessions,
        "successful_sessions": sum(bool(row.get("success")) for row in rows),
        "new_memories": len(additions),
        "globally_visible": True,
        "scoped": False,
        "gold_fields_present": False,
        "extraction_temperature": 0.1,
        "dedup_rejected": rejected,
        "api": api_summary,
    }
    write_json(stage / "summary.json", summary)
    return additions, summary


def category_f1(rows: list[dict[str, Any]]) -> dict[str, float]:
    result = {}
    for category in sorted({int(row.get("category") or 0) for row in rows}):
        group = [row for row in rows if int(row.get("category") or 0) == category]
        result[str(category)] = statistics.fmean(float(row["f1"]) for row in group)
    return result


def validate_result_rows(rows: list[dict[str, Any]], expected_qids: set[str]) -> None:
    qids = [str(row.get("qid") or "") for row in rows]
    if len(rows) != len(expected_qids) or set(qids) != expected_qids or len(qids) != len(set(qids)):
        raise ValueError(
            f"candidate result integrity failed: rows={len(rows)} expected={len(expected_qids)} "
            f"unique={len(set(qids))}"
        )


def evaluate_pass(
    *,
    seed: int,
    arm: str,
    memories: list[dict[str, Any]],
    qa_items: list[dict[str, Any]],
    config: dict[str, Any],
    embedder: Any,
    concurrency: int,
    out_dir: Path,
    query_scoped: bool,
    label: str,
) -> list[dict[str, Any]]:
    global _EVAL_RAW_PATH, _EVAL_RAW_STAGE
    memory_loop.OUT = out_dir.parent
    memory_loop.SEED = seed
    memory_loop.MODEL = MODEL
    memory_loop.KEY_FILE = ROOT / "openai_key.yaml"
    memory_loop.REASONING_EFFORT = None
    memory_loop.NAMESPACE = f"table9-memory-repair-seed-{seed}-{arm}"
    configs = {qid_of(qa): config for qa in qa_items}
    _EVAL_RAW_PATH = out_dir / f"{label}_raw_calls.jsonl"
    _EVAL_RAW_STAGE = f"{arm}-{label}-evaluation"
    original = _install_evaluation_recorder()
    try:
        rows = memory_loop.evaluate(
            arm=arm,
            round_id=1,
            label=label,
            memories=memories,
            qa_items=qa_items,
            configs=configs,
            embedder=embedder,
            concurrency=concurrency,
            query_scoped=query_scoped,
        )
    finally:
        _restore_evaluation_factory(original)
        _EVAL_RAW_PATH = None
    validate_result_rows(rows, {qid_of(qa) for qa in qa_items})
    return rows


def scoped_exposure_audit(
    candidate_rows: list[dict[str, Any]],
    additions: list[dict[str, Any]],
    target_qids: set[str],
) -> dict[str, Any]:
    signatures = {
        (memory.get("content"), memory.get("session_id"), tuple(memory.get("dia_ids") or []))
        for memory in additions
    }
    exposed_qids = set()
    exposures = 0
    for row in candidate_rows:
        qid = str(row["qid"])
        if qid in target_qids:
            continue
        retrieved = ((row.get("trajectory") or {}).get("retrieval") or {}).get("final_retrieved", [])
        for memory in retrieved:
            signature = (memory.get("content"), memory.get("session_id"), tuple(memory.get("dia_ids") or []))
            if signature in signatures:
                exposed_qids.add(qid)
                exposures += 1
    return {
        "non_target_queries": len(candidate_rows) - len(target_qids),
        "non_target_queries_exposed": len(exposed_qids),
        "non_target_scoped_memory_exposures": exposures,
        "zero_non_target_scoped_memory_exposure": exposures == 0,
    }


def run_one_seed(
    *,
    seed: int,
    args: argparse.Namespace,
    samples: list[Any],
    sessions: list[tuple[str, str, list[dict[str, Any]]]],
    qa_items_full: list[dict[str, Any]],
    base_memories: list[dict[str, Any]],
    embedder: Any,
) -> dict[str, Any]:
    seed_inputs = load_seed_inputs(seed)
    seed_root = args.output_dir / f"seed_{seed}"
    seed_root.mkdir(parents=True, exist_ok=True)
    qa_items = list(qa_items_full)
    if args.limit_queries is not None:
        qa_items = sorted(qa_items, key=qid_of)[: int(args.limit_queries)]
    qid_subset = {qid_of(qa) for qa in qa_items}
    baseline_all = seed_inputs["baseline_rows"]
    baseline_rows = [row for row in baseline_all if str(row["qid"]) in qid_subset]
    baseline_by_qid = {str(row["qid"]): row for row in baseline_rows}
    qa_by_qid = {qid_of(qa): qa for qa in qa_items}
    session_map = {session_id: (date_str, turns) for session_id, date_str, turns in sessions}
    budget = int(args.budget) if args.budget is not None else len(seed_inputs["r1_targets"])
    if args.limit_queries is not None:
        budget = min(budget, sum(float(row.get("f1") or 0.0) == 0.0 for row in baseline_rows))
    protocol = {
        "seed": seed,
        "budget": budget,
        "budget_source": "explicit_cli" if args.budget is not None else "formal_seed_r1_target_count",
        "random_pool": args.random_pool,
        "include_cat5": True,
        "limit_queries": args.limit_queries,
        "baseline_f1": statistics.fmean(float(row["f1"]) for row in baseline_rows),
        "baseline_zero_f1": sum(float(row["f1"]) == 0.0 for row in baseline_rows),
        "baseline_manifest": seed_inputs["manifest"],
        "baseline_query_results_sha256": seed_inputs["baseline_sha256"],
        "base_memory_count": len(base_memories),
    }
    write_json(seed_root / "protocol.json", protocol)
    write_json(seed_root / "targets_pool.json", {
        "zero_f1_qids": [str(row["qid"]) for row in baseline_rows if float(row.get("f1") or 0.0) == 0.0],
        "all_qids": sorted(qid_subset),
        "r1_target_count": len(seed_inputs["r1_targets"]),
    })
    arms_summary = {}
    for arm in [item.strip() for item in args.arms.split(",") if item.strip()]:
        if arm not in {"random", "coverage"}:
            raise ValueError(f"unsupported arm {arm}")
        arm_root = seed_root / arm
        arm_root.mkdir(parents=True, exist_ok=True)
        targets = choose_targets(
            seed=seed,
            baseline_rows=baseline_rows,
            base_memories=base_memories,
            budget=budget,
            random_pool=args.random_pool,
            arm=arm,
            qid_subset=qid_subset,
        )
        validate_targets(targets, qa_by_qid)
        write_jsonl(arm_root / "targets.jsonl", targets)
        target_qids = {target["qid"] for target in targets}
        print(f"seed={seed} {arm}: targets={len(targets)} budget={budget}", flush=True)
        locations = run_locator(
            seed=seed,
            arm=arm,
            targets=targets,
            base_memories=base_memories,
            session_map=session_map,
            out_dir=arm_root,
            concurrency=args.locator_concurrency,
            resume=args.resume,
        )
        if arm == "random":
            additions, extraction_summary = run_random_extraction(
                seed=seed,
                arm=arm,
                targets=targets,
                locations=locations,
                session_map=session_map,
                base_memories=base_memories,
                out_dir=arm_root,
                concurrency=args.extraction_concurrency,
                batch_size=args.extraction_batch_size,
                resume=args.resume,
            )
            query_scoped = True
        else:
            additions, extraction_summary = run_coverage_extraction(
                seed=seed,
                arm=arm,
                targets=targets,
                locations=locations,
                session_map=session_map,
                base_memories=base_memories,
                out_dir=arm_root,
                concurrency=args.extraction_concurrency,
                resume=args.resume,
            )
            query_scoped = False
        candidate_memories = base_memories + additions
        write_json(arm_root / "new_memories.json", additions)
        write_json(arm_root / "candidate_memories.json", candidate_memories)
        # A fresh no-change shadow is required for a paired repair estimate:
        # the frozen baseline rows were produced in an earlier provider/cache
        # state and are retained only as the headline Frozen-EvolveMem
        # reference.  This mirrors the registered EvolveMem R1 harness.
        shadow_rows = evaluate_pass(
            seed=seed,
            arm=arm,
            memories=base_memories,
            qa_items=qa_items,
            config=seed_inputs["config"],
            embedder=embedder,
            concurrency=args.concurrency,
            out_dir=arm_root,
            query_scoped=False,
            label="no_change_shadow",
        )
        candidate_rows = evaluate_pass(
            seed=seed,
            arm=arm,
            memories=candidate_memories,
            qa_items=qa_items,
            config=seed_inputs["config"],
            embedder=embedder,
            concurrency=args.concurrency,
            out_dir=arm_root,
            query_scoped=query_scoped,
            label="candidate",
        )
        candidate_f1 = statistics.fmean(float(row["f1"]) for row in candidate_rows)
        baseline_f1 = statistics.fmean(float(row["f1"]) for row in baseline_rows)
        shadow_f1 = statistics.fmean(float(row["f1"]) for row in shadow_rows)
        paired = memory_loop.paired_summary(shadow_rows, candidate_rows, bootstrap_seed=seed + 10_000)
        non_target = memory_loop.paired_summary(
            shadow_rows,
            candidate_rows,
            qids=qid_subset - target_qids,
            bootstrap_seed=seed + 10_100,
        )
        target_delta = memory_loop.paired_summary(
            shadow_rows,
            candidate_rows,
            qids=target_qids,
            bootstrap_seed=seed + 10_200,
        )
        transitions = memory_loop.answer_context_transitions(
            shadow_rows, candidate_rows, target_qids
        )
        context_audit = memory_loop.retrieval_context_audit(
            shadow_rows, candidate_rows, qid_subset - target_qids
        )
        exposure = scoped_exposure_audit(candidate_rows, additions, target_qids) if arm == "random" else None
        summary = {
            "seed": seed,
            "arm": arm,
            "target_count": len(targets),
            "target_qids_sha256": sha256_json(sorted(target_qids)),
            "selected_session_count": len({sid for row in locations for sid in row["selected_session_ids"]}),
            "new_memory_count": len(additions),
            "candidate_memory_count": len(candidate_memories),
            "globally_visible": not query_scoped,
            "query_scoped_targeting": query_scoped,
            "baseline_f1": baseline_f1,
            "shadow_f1": shadow_f1,
            "candidate_f1": candidate_f1,
            "delta_f1": candidate_f1 - baseline_f1,
            "delta_f1_vs_shadow": candidate_f1 - shadow_f1,
            "baseline_category_f1": category_f1(baseline_rows),
            "shadow_category_f1": category_f1(shadow_rows),
            "candidate_category_f1": category_f1(candidate_rows),
            "paired": paired,
            "target_paired": target_delta,
            "non_target_paired": non_target,
            "target_answer_context_transitions": transitions,
            "non_target_context_audit": context_audit,
            "scoped_exposure_audit": exposure,
            "extraction": extraction_summary,
            "evaluation_summary": {
                "shadow": json.loads((arm_root / "round_1_no_change_shadow/summary.json").read_text()),
                "candidate": json.loads((arm_root / "round_1_candidate/summary.json").read_text()),
            },
            "candidate_rows": len(candidate_rows),
        }
        write_json(arm_root / "summary.json", summary)
        arms_summary[arm] = summary
        print(
            f"seed={seed} {arm} done: new={len(additions)} "
            f"F1={candidate_f1 * 100:.4f}% delta={(candidate_f1 - baseline_f1) * 100:+.4f}pp",
            flush=True,
        )
    seed_summary = {
        "seed": seed,
        "baseline_f1": protocol["baseline_f1"],
        "baseline_f1_percent": protocol["baseline_f1"] * 100.0,
        "arms": arms_summary,
        "status": "COMPLETE",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    write_json(seed_root / "summary.json", seed_summary)
    return seed_summary


def aggregate(seed_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    arms = sorted({arm for summary in seed_summaries for arm in summary.get("arms", {})})
    result = {"seeds": [summary["seed"] for summary in seed_summaries], "arms": {}}
    for arm in arms:
        rows = [summary["arms"][arm] for summary in seed_summaries if arm in summary.get("arms", {})]
        f1 = [float(row["candidate_f1"]) for row in rows]
        new = [int(row["new_memory_count"]) for row in rows]
        target = [int(row["target_count"]) for row in rows]
        delta = [float(row["delta_f1"]) for row in rows]
        result["arms"][arm] = {
            "n_seeds": len(rows),
            "candidate_f1_percent_by_seed": {str(row["seed"]): float(row["candidate_f1"]) * 100.0 for row in rows},
            "new_memory_count_by_seed": {str(row["seed"]): int(row["new_memory_count"]) for row in rows},
            "target_count_by_seed": {str(row["seed"]): int(row["target_count"]) for row in rows},
            "delta_f1_percent_points_by_seed": {str(row["seed"]): float(row["delta_f1"]) * 100.0 for row in rows},
            "candidate_f1_percent_mean": statistics.fmean(f1) * 100.0,
            "candidate_f1_percent_std": statistics.stdev(f1) * 100.0 if len(f1) > 1 else 0.0,
            "new_memory_count_mean": statistics.fmean(new),
            "new_memory_count_std": statistics.stdev(new) if len(new) > 1 else 0.0,
            "target_count_mean": statistics.fmean(target),
            "delta_f1_percent_points_mean": statistics.fmean(delta) * 100.0,
            "delta_f1_percent_points_std": statistics.stdev(delta) * 100.0 if len(delta) > 1 else 0.0,
        }
    result["baseline_f1_percent_by_seed"] = {
        str(summary["seed"]): float(summary["baseline_f1"]) * 100.0
        for summary in seed_summaries
    }
    baseline = [float(summary["baseline_f1"]) for summary in seed_summaries]
    result["baseline_f1_percent_mean"] = statistics.fmean(baseline) * 100.0
    result["baseline_f1_percent_std"] = statistics.stdev(baseline) * 100.0 if len(baseline) > 1 else 0.0
    result["status"] = "COMPLETE"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--arms", default="random,coverage")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--random-pool", choices=("failed", "all"), default="failed")
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--locator-concurrency", type=int, default=64)
    parser.add_argument("--extraction-concurrency", type=int, default=64)
    parser.add_argument("--extraction-batch-size", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.seeds = [int(item) for item in str(args.seeds).split(",") if item.strip()]
    if not args.seeds:
        raise ValueError("no seeds")
    if args.concurrency < 1 or args.locator_concurrency < 1 or args.extraction_concurrency < 1:
        raise ValueError("concurrency must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    adapter = LoCoMoAdapter()
    samples = adapter.load(str(DATA))
    sessions, qa_items = _merge_samples_for_evolution(samples)
    if len(qa_items) != EXPECTED_QA or len(sessions) != 272:
        raise ValueError(f"unexpected LoCoMo inputs: qa={len(qa_items)} sessions={len(sessions)}")
    base_memories = json.loads(MEMORIES.read_text())
    if len(base_memories) != EXPECTED_MEMORIES:
        raise ValueError(f"unexpected base memory count {len(base_memories)}")
    embedder = SentenceTransformer(str(ROOT / "model/embedding"), device="cpu")
    witness = embedder.encode(["table9 embedding witness", "table9 embedding witness"], normalize_embeddings=True)
    if abs(float((witness[0] * witness[1]).sum()) - 1.0) > 1e-5:
        raise RuntimeError("embedding witness failed")

    manifest = {
        "experiment": "Table 9 LoCoMo memory repair ablation",
        "model": MODEL,
        "data": str(DATA),
        "data_sha256": sha256_file(DATA),
        "base_memories": str(MEMORIES),
        "base_memory_sha256": sha256_file(MEMORIES),
        "queries": len(qa_items),
        "conversations": len(samples),
        "sessions": len(sessions),
        "seeds": args.seeds,
        "arms": [item.strip() for item in args.arms.split(",") if item.strip()],
        "protocol": {
            "budget": "formal_seed_r1_target_count unless --budget is supplied",
            "random_pool": args.random_pool,
            "random_selector": "seed-stable shuffle/sample of frozen baseline zero-F1 pool",
            "coverage_selector": "descending missing reference-token coverage gap in frozen retrieved context",
            "coverage_selector_gold_aware": True,
            "locator_gold_free": True,
            "extraction_gold_free": True,
            "random_extraction": "locator top-2 + targeted evidence extraction; query-scoped target_qids",
            "coverage_extraction": "locator top-2 + one full-session extraction per selected session; global visibility",
            "answer_harness": "EvolutionEngine._evaluate_qa with each seed's frozen_config",
            "cat5_included": True,
            "temperature_evaluation": 0.0,
            "temperature_random_extraction": 0.0,
            "temperature_coverage_extraction": 0.1,
        },
        "concurrency": {
            "evaluation": args.concurrency,
            "locator": args.locator_concurrency,
            "extraction": args.extraction_concurrency,
            "extraction_batch_size": args.extraction_batch_size,
        },
        "input_hashes": {
            "script_sha256": sha256_file(Path(__file__)),
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    write_json(args.output_dir / "manifest.json", manifest)
    write_json(args.output_dir / "embedding_witness.json", {
        "device": "cpu",
        "identical_text_cosine": float((witness[0] * witness[1]).sum()),
    })

    summaries = []
    for seed in args.seeds:
        status_path = args.output_dir / f"seed_{seed}/status.json"
        write_json(status_path, {"status": "RUNNING", "seed": seed, "started_at": time.time()})
        try:
            summary = run_one_seed(
                seed=seed,
                args=args,
                samples=samples,
                sessions=sessions,
                qa_items_full=qa_items,
                base_memories=base_memories,
                embedder=embedder,
            )
            summaries.append(summary)
            write_json(status_path, {"status": "COMPLETE", "seed": seed, "completed_at": time.time()})
            write_json(args.output_dir / "aggregate_progress.json", aggregate(summaries))
        except Exception as exc:
            write_json(status_path, {
                "status": "FAILED",
                "seed": seed,
                "error": f"{type(exc).__name__}: {exc}",
                "failed_at": time.time(),
            })
            raise
    final = aggregate(summaries)
    write_json(args.output_dir / "aggregate.json", final)
    write_json(args.output_dir / "status.json", {
        "status": "COMPLETE",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seeds": args.seeds,
    })
    print(json.dumps(final, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
