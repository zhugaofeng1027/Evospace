#!/usr/bin/env python3
"""Extract and freeze memories for a MemBench subset without evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolvemem.api_cache import APICacheTracker
from evolvemem.benchmarks import MemBenchAdapter
from evolvemem.extractor import ExtractionConfig, MemoryExtractor
from run_benchmark import _load_key_config, _make_llm_call


LOWLEVEL_CATEGORIES = [
    "simple",
    "comparative",
    "aggregative",
    "conditional",
    "knowledge_update",
    "post_processing",
    "noisy",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/membench/lowlevel504/MemData"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/membench/extracted_memories_lowlevel504.json"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(
            "evolution_cache/membench/"
            "membench_lowlevel504_extraction_qwen36flash_20260903"
        ),
    )
    parser.add_argument("--key-file", default="openai_key.yaml")
    parser.add_argument("--model", default="qwen3.6-flash")
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
    )
    parser.add_argument("--window-size", type=int, default=40)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    adapter = MemBenchAdapter()
    samples = adapter.load(
        str(args.data),
        agent="FirstAgent",
        categories=LOWLEVEL_CATEGORIES,
        topics=["roles", "events"],
    )
    sessions = []
    for sample in samples:
        for session_id, date_str, turns in sample.sessions:
            sessions.append(
                (f"{sample.sample_id}::{session_id}", date_str, turns)
            )

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    key_config = dict(_load_key_config(args.key_file))
    key_config["model"] = args.model
    key_config["reasoning_effort"] = args.reasoning_effort
    tracker = APICacheTracker()
    tracker.configure_paths(
        ledger_path=str(args.cache_dir / "api_calls.jsonl"),
        summary_path=str(args.cache_dir / "api_cache_summary.json"),
    )
    tracker.load_existing_ledger()

    extractor = MemoryExtractor(
        _make_llm_call(key_config, tracker),
        ExtractionConfig(
            window_size=args.window_size,
            fail_on_empty_session=True,
        ),
    )

    logging.info(
        "Starting MemBench extraction: samples=%d sessions=%d model=%s "
        "window_size=%d output=%s",
        len(samples),
        len(sessions),
        args.model,
        args.window_size,
        args.output,
    )
    memories, _ = extractor.extract_sessions(
        sessions,
        cache_dir=str(args.cache_dir),
    )

    temp_output = args.output.with_suffix(args.output.suffix + ".tmp")
    with temp_output.open("w", encoding="utf-8") as handle:
        json.dump(memories, handle, ensure_ascii=False, indent=2)
    os.replace(temp_output, args.output)
    tracker.write_summary()

    manifest = {
        "benchmark": f"MemBench FirstAgent LowLevel-{len(samples)}",
        "source_data": str(args.data),
        "sample_count": len(samples),
        "session_count": len(sessions),
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "window_size": args.window_size,
        "memory_count": len(memories),
        "memory_file": str(args.output),
        "memory_sha256": sha256_file(args.output),
        "incremental_cache": str(
            args.cache_dir / "extracted_memories_incremental.jsonl"
        ),
        "api_cache_summary": str(args.cache_dir / "api_cache_summary.json"),
    }
    manifest_path = args.output.with_name(
        args.output.stem + "_manifest.json"
    )
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    logging.info(
        "Extraction complete: memories=%d sha256=%s manifest=%s",
        len(memories),
        manifest["memory_sha256"],
        manifest_path,
    )


if __name__ == "__main__":
    main()
