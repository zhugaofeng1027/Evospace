#!/usr/bin/env python3
"""Build a frozen LowLevel-28 that is an exact subset of LowLevel-504."""

from __future__ import annotations

import argparse
import hashlib
import json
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
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/membench/lowlevel504"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/membench/lowlevel28"),
    )
    parser.add_argument("--per-stratum", type=int, default=2)
    args = parser.parse_args()

    source_agent = args.source / "MemData" / "FirstAgent"
    output_agent = args.output / "MemData" / "FirstAgent"
    output_agent.mkdir(parents=True, exist_ok=True)
    files = {}
    qids = []

    for category in CATEGORIES:
        source_path = source_agent / f"{category}.json"
        source = json.loads(source_path.read_text(encoding="utf-8"))
        subset = {}
        tids = {}
        for topic in TOPICS:
            selected = list(source[topic][: args.per_stratum])
            if len(selected) != args.per_stratum:
                raise ValueError(f"insufficient records in {category}/{topic}")
            subset[topic] = selected
            tids[topic] = [record["tid"] for record in selected]
            qids.extend(
                f"FirstAgent/{category}/{topic}/{record['tid']}"
                for record in selected
            )

        output_path = output_agent / f"{category}.json"
        output_path.write_text(
            json.dumps(subset, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        files[category] = {
            "source_relative_path": str(source_path),
            "relative_path": str(output_path),
            "topics": {topic: len(subset[topic]) for topic in TOPICS},
            "tids": tids,
            "sha256": sha256_file(output_path),
        }

    expected = len(CATEGORIES) * len(TOPICS) * args.per_stratum
    if len(qids) != expected or len(set(qids)) != expected:
        raise AssertionError("LowLevel-28 qids are not unique and complete")

    qid_path = args.output / "qids.sorted.txt"
    qid_path.write_text("\n".join(sorted(qids)) + "\n", encoding="utf-8")
    source_qids = set(
        (args.source / "qids.sorted.txt").read_text(encoding="utf-8").splitlines()
    )
    if not set(qids).issubset(source_qids):
        raise AssertionError("constructed LowLevel-28 is not a qid subset of LowLevel-504")

    manifest = {
        "benchmark": "MemBench",
        "protocol": "FirstAgent LowLevel-28: 7 categories x 2 topics x 2 samples",
        "created_date": "2026-09-04",
        "agent": "FirstAgent",
        "categories": CATEGORIES,
        "topics": TOPICS,
        "samples_per_category_topic": args.per_stratum,
        "sample_count": expected,
        "source_subset": str(args.source),
        "source_manifest_sha256": sha256_file(args.source / "manifest.json"),
        "selection_rule": (
            "First two records in frozen LowLevel-504 stored order for each "
            "category-topic stratum"
        ),
        "subset_guarantee": {
            "qid_subset": True,
            "full_record_subset": True,
            "matched_records": expected,
        },
        "qid_list_file": str(qid_path),
        "qid_list_sha256": sha256_file(qid_path),
        "files": files,
    }
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    checksum_paths = [
        output_agent / f"{category}.json" for category in CATEGORIES
    ] + [qid_path, manifest_path]
    checksum_lines = [
        f"{sha256_file(path)}  {path.relative_to(args.output)}"
        for path in checksum_paths
    ]
    (args.output / "SHA256SUMS").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )

    print(json.dumps({
        "sample_count": expected,
        "qid_subset": True,
        "full_record_subset": True,
        "qids": sorted(qids),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
