#!/usr/bin/env python3
"""Derive subset memories by exact filtering of a superset memory file."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path


CATEGORIES = [
    "simple",
    "comparative",
    "aggregative",
    "conditional",
    "knowledge_update",
    "post_processing",
    "noisy",
]
TOPICS = ["roles", "events"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_sample_ids(subset: Path) -> set[str]:
    agent = subset / "MemData" / "FirstAgent"
    sample_ids = set()
    for category in CATEGORIES:
        records = json.loads((agent / f"{category}.json").read_text(encoding="utf-8"))
        for topic in TOPICS:
            for record in records[topic]:
                sample_ids.add(f"FirstAgent_{category}_{topic}_{record['tid']}")
    return sample_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-memories", type=Path, required=True)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    wanted = selected_sample_ids(args.subset)
    if len(wanted) != 28:
        raise ValueError(f"expected 28 subset samples, found {len(wanted)}")
    source = json.loads(args.source_memories.read_text(encoding="utf-8"))
    filtered = [
        memory for memory in source
        if str(memory.get("session_id") or "").split("::", 1)[0] in wanted
    ]
    counts = Counter(
        str(memory.get("session_id") or "").split("::", 1)[0]
        for memory in filtered
    )
    missing = sorted(wanted - set(counts))
    if missing:
        raise RuntimeError(f"source memory file lacks subset samples: {missing}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(filtered, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, args.output)
    manifest = {
        "benchmark": "MemBench FirstAgent LowLevel-28",
        "created_date": "2026-09-04",
        "derivation": "exact sample/session filtering from LowLevel-504 memories",
        "model": args.model,
        "source_memory_file": str(args.source_memories),
        "source_memory_sha256": sha256_file(args.source_memories),
        "subset_data": str(args.subset),
        "subset_manifest_sha256": sha256_file(args.subset / "manifest.json"),
        "sample_count": len(wanted),
        "memory_count": len(filtered),
        "all_samples_present": True,
        "output_memory_sha256": sha256_file(args.output),
        "per_sample_memory_counts": dict(sorted(counts.items())),
    }
    manifest_path = args.output.with_name(args.output.stem + "_manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
