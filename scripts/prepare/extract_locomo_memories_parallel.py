#!/usr/bin/env python3
"""Parallel, resumable LoCoMo memory extraction for controlled experiments."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evospace.benchmarks import LoCoMoAdapter
from evospace.extractor import ExtractionConfig, MemoryExtractor
from evospace.inputs import _load_key_config, _make_llm_call, _merge_samples_for_evolution


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--key-file", type=Path, default=Path("openai_key.yaml"))
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="qwen3.6-flash")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--window-size", type=int, default=80)
    args = parser.parse_args()

    samples = LoCoMoAdapter().load(str(args.data))
    sessions, _ = _merge_samples_for_evolution(samples)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    output = args.output
    partial = args.cache_dir / "extracted_memories_parallel.jsonl"
    done: dict[str, list[dict]] = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[str(row["session_id"])] = list(row.get("memories") or [])

    key = dict(_load_key_config(str(args.key_file)), model=args.model)
    llm = _make_llm_call(key)
    config = ExtractionConfig(window_size=max(20, int(args.window_size)))
    write_lock = threading.Lock()

    def extract(item: tuple[str, str, list[dict]]) -> tuple[str, list[dict]]:
        session_id, date_str, turns = item
        result = MemoryExtractor(llm, config).extract_session(
            turns, session_id, date_str, prev_context=None
        )
        with write_lock:
            with partial.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"session_id": session_id, "memories": result.memories}, ensure_ascii=False) + "\n")
                handle.flush()
        return session_id, result.memories

    pending = [item for item in sessions if item[0] not in done]
    print(f"sessions={len(sessions)} cached={len(done)} pending={len(pending)} workers={args.workers}", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(extract, item) for item in pending]
        for index, future in enumerate(as_completed(futures), 1):
            session_id, memories = future.result()
            done[session_id] = memories
            if index % 10 == 0 or index == len(futures):
                print(f"completed={index}/{len(futures)} memories={sum(len(v) for v in done.values())}", flush=True)

    memories = [memory for item in sessions for memory in done.get(item[0], [])]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(memories, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote={output} memories={len(memories)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
