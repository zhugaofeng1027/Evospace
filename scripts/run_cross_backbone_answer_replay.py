#!/usr/bin/env python3
"""Strict answer-backbone transfer on frozen MemBench answer prompts.

The source run has already fixed memory, retrieval, intent planning, context
ordering, and the benchmark prompt.  This runner replays the exact final
answer prompt for every source QA and replaces only the answer LLM call.  It
is therefore the strict interpretation of a Table-5 column labelled
``answer model``; no retrieval, diagnosis, extraction, or memory operation is
performed in this process.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no} is not a JSON object")
            rows.append(value)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-results", type=Path, required=True,
                        help="source terminal query_results.jsonl")
    parser.add_argument("--evolve-model", required=True,
                        help="model that produced the source state")
    parser.add_argument("--answer-model", required=True,
                        help="target answer backbone")
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-config", type=Path, default=None)
    parser.add_argument("--source-memory", type=Path, default=None)
    parser.add_argument("--data", type=Path,
                        default=ROOT / "data/membench/lowlevel504/MemData")
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument("--api-concurrency", type=int, default=16)
    parser.add_argument("--max-qa", type=int, default=None)
    parser.add_argument("--reasoning-effort", default=None,
                        choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"))
    return parser.parse_args()


def _source_qa(row: dict[str, Any]) -> dict[str, Any]:
    trajectory = row.get("trajectory") or {}
    source_input = trajectory.get("input") or {}
    qa = source_input.get("qa")
    if isinstance(qa, dict):
        return copy.deepcopy(qa)
    # Legacy artifacts may only retain the normalized input fields.
    return {
        "question": source_input.get("question") or row.get("question") or "",
        "answer": source_input.get("reference") or row.get("reference") or "",
        "category": source_input.get("category", 0),
        "meta": copy.deepcopy(source_input.get("meta") or {}),
        "_sample_id": source_input.get("sample_id"),
    }


def _answer_prompt(row: dict[str, Any]) -> list[dict[str, Any]] | None:
    reasoning = ((row.get("trajectory") or {}).get("reasoning") or [])
    candidates = [
        item for item in reasoning
        if isinstance(item, dict)
        and str(item.get("stage") or "").startswith("answer_generation")
        and isinstance(item.get("messages"), list)
    ]
    if not candidates:
        return None
    return copy.deepcopy(candidates[-1]["messages"])


def main() -> None:
    args = parse_args()
    source_path = args.source_results.expanduser().resolve()
    key_file = args.key_file.expanduser().resolve()
    out = args.output_dir.expanduser().resolve()
    data = args.data.expanduser().resolve()
    for path in (source_path, key_file):
        if not path.exists():
            raise FileNotFoundError(path)

    rows = load_jsonl(source_path)
    if len(rows) != 504:
        raise RuntimeError(f"expected 504 source rows, got {len(rows)}")
    source_total_rows = len(rows)
    qids = [str(row.get("qid") or "") for row in rows]
    if len(set(qids)) != len(qids) or not all(qids):
        raise RuntimeError("source rows must contain unique non-empty qids")
    if args.max_qa is not None:
        if not 1 <= args.max_qa <= len(rows):
            raise ValueError("--max-qa must be between 1 and 504")
        rows = rows[:args.max_qa]

    # Some historical source rows intentionally contain no retrieved context
    # and therefore no answer-generation message.  They use the harness's
    # deterministic fallback below and do not make a target-model API call;
    # expose that count so a crossed column cannot be mistaken for a full
    # target-model evaluation.
    missing_prompt_qids = [
        str(row.get("qid") or "")
        for row in rows
        if _answer_prompt(row) is None
    ]

    from evolvemem.api_cache import APICacheTracker, make_tracked_llm_call
    from evolvemem.benchmarks import MemBenchAdapter
    from evolvemem.evolution import (
        _answer_payload_needs_retry,
        _json_answer_retry_messages,
        _parse_answer_payload,
    )
    from run_benchmark import _load_key_config as load_key

    tracker = APICacheTracker(
        ledger_path=out / "api_calls.jsonl",
        summary_path=out / "api_cache_summary.json",
    )
    cfg = dict(load_key(str(key_file)))
    cfg.update({
        "model": args.answer_model,
        "temperature": 0.0,
        "seed": args.seed,
        "cache_bypass": False,
    })
    if args.reasoning_effort is not None:
        cfg["reasoning_effort"] = args.reasoning_effort
    llm = make_tracked_llm_call(cfg, tracker=tracker)
    adapter = MemBenchAdapter(category_hints=True)

    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "MemBench LowLevel-504 strict answer-backbone replay",
        "protocol": "replay exact source final answer prompts; replace only answer model",
        "protocol_semantics": "strict_answer_only_replay",
        "evolve_model": args.evolve_model,
        "answer_model": args.answer_model,
        "planner_model": "source_prompt_replayed",
        "source_results": str(source_path),
        "source_results_sha256": sha256_file(source_path),
        "source_config": str(args.source_config.expanduser().resolve()) if args.source_config else None,
        "source_memory": str(args.source_memory.expanduser().resolve()) if args.source_memory else None,
        "source_config_sha256": sha256_file(args.source_config.expanduser().resolve()) if args.source_config and args.source_config.exists() else None,
        "source_memory_sha256": sha256_file(args.source_memory.expanduser().resolve()) if args.source_memory and args.source_memory.exists() else None,
        "data": str(data),
        "data_tree_sha256": None,
        "seed": args.seed,
        "api_concurrency": args.api_concurrency,
        "qa_count": len(rows),
        "source_total_rows": source_total_rows,
        "source_rows_without_answer_prompt": len(missing_prompt_qids),
        "source_rows_without_answer_prompt_qids": missing_prompt_qids,
        "target_api_evaluated_rows": len(rows) - len(missing_prompt_qids),
        "missing_prompt_policy": "deterministic fallback; no target-model call",
        "qa_order_hash": sha256_json([str(row.get("qid") or "") for row in rows]),
        "prompt_hash": sha256_json([
            {"qid": str(row.get("qid") or ""), "messages": _answer_prompt(row)}
            for row in rows
        ]),
        "retrieval_context_hash": sha256_json([
            {"qid": str(row.get("qid") or ""),
             "retrieved": ((row.get("trajectory") or {}).get("retrieval") or {}).get("final_retrieved", [])}
            for row in rows
        ]),
        "temperature": 0.0,
        "reasoning_effort": args.reasoning_effort,
        "retrieval_replayed": True,
        "diagnosis_calls": 0,
        "extraction_calls": 0,
        "memory_mutations": 0,
        "smoke": args.max_qa is not None,
        "created_at_unix": time.time(),
    }
    if data.is_dir():
        # Avoid importing a second project utility just for this deterministic
        # audit hash; hash file names and bytes in lexical order.
        digest = hashlib.sha256()
        for child in sorted(data.rglob("*")):
            if child.is_file() and not child.is_symlink():
                digest.update(str(child.relative_to(data)).encode("utf-8"))
                digest.update(b"\0")
                digest.update(bytes.fromhex(sha256_file(child)))
        manifest["data_tree_sha256"] = digest.hexdigest()
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def evaluate_one(row: dict[str, Any]) -> dict[str, Any]:
        source_row = copy.deepcopy(row)
        prompt = _answer_prompt(source_row)
        qa = _source_qa(source_row)
        reference = str(source_row.get("reference") or qa.get("answer") or "")
        qid = str(source_row.get("qid") or "")
        cross = {
            "source_qid": qid,
            "prompt_replayed": prompt is not None,
            "model": args.answer_model,
            "attempts": [],
        }
        if prompt is None:
            prediction = "A" if ((qa.get("meta") or {}).get("extras") or {}).get("choices") else "unknown"
            cross["skipped"] = True
            cross["reason"] = "source row has no answer prompt (empty retrieval fallback)"
        else:
            response = llm(prompt, 1024, 0.0)
            parsed = _parse_answer_payload(response)
            cross["attempts"].append({
                "messages": prompt,
                "raw_response": parsed.get("raw_response", ""),
                "parsed": parsed,
                "attempt_index": 1,
                "json_format_retry": False,
            })
            if _answer_payload_needs_retry(parsed):
                retry_prompt = _json_answer_retry_messages(prompt)
                retry_response = llm(retry_prompt, 1024, 0.0)
                retry_parsed = _parse_answer_payload(retry_response)
                cross["attempts"].append({
                    "messages": retry_prompt,
                    "raw_response": retry_parsed.get("raw_response", ""),
                    "parsed": retry_parsed,
                    "attempt_index": 2,
                    "json_format_retry": True,
                })
                parsed = retry_parsed
            prediction = str(parsed.get("answer") or "unknown")
        metrics = adapter.score_all(prediction, reference, qa)
        result = source_row
        result["prediction"] = prediction
        result["reference"] = reference
        result["metrics"] = metrics
        result["f1"] = float(metrics.get("accuracy", 0.0))
        result["primary"] = result["f1"]
        trajectory = result.setdefault("trajectory", {})
        trajectory["cross_backbone_replay"] = cross
        return result

    started = time.time()
    results_by_index: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(args.api_concurrency, len(rows)))) as pool:
        futures = {pool.submit(evaluate_one, row): index for index, row in enumerate(rows)}
        for future in as_completed(futures):
            results_by_index[futures[future]] = future.result()
    results = [results_by_index[index] for index in range(len(rows))]

    result_path = out / "query_results.jsonl"
    with result_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
    cache_summary = tracker.write_summary()
    by_qtype: dict[str, list[float]] = {}
    for result in results:
        qtype = str(((result.get("trajectory") or {}).get("input") or {}).get("qtype") or "unknown")
        by_qtype.setdefault(qtype, []).append(float(result.get("f1") or 0.0))
    summary = {
        "experiment": manifest["experiment"],
        "evolve_model": args.evolve_model,
        "answer_model": args.answer_model,
        "planner_model": manifest["planner_model"],
        "protocol_semantics": manifest["protocol_semantics"],
        "accuracy": sum(float(result.get("f1") or 0.0) for result in results) / len(results),
        "by_qtype": {key: {"accuracy": sum(values) / len(values), "n": len(values)} for key, values in sorted(by_qtype.items())},
        "queries": len(results),
        "source_rows_without_answer_prompt": sum(
            bool(((result.get("trajectory") or {}).get("cross_backbone_replay") or {}).get("skipped"))
            for result in results
        ),
        "target_api_evaluated_rows": sum(
            not bool(((result.get("trajectory") or {}).get("cross_backbone_replay") or {}).get("skipped"))
            for result in results
        ),
        "missing_prompt_policy": manifest["missing_prompt_policy"],
        "source_results_sha256": manifest["source_results_sha256"],
        "qa_order_hash": manifest["qa_order_hash"],
        "prompt_hash": manifest["prompt_hash"],
        "retrieval_context_hash": manifest["retrieval_context_hash"],
        "retrieval_replayed": True,
        "memory_mutations": 0,
        "api_cache": cache_summary,
        "elapsed_seconds": time.time() - started,
        "result_path": str(result_path),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest["completed_at_unix"] = time.time()
    manifest["result_sha256"] = sha256_file(result_path)
    manifest["summary_sha256"] = sha256_file(out / "summary.json")
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
