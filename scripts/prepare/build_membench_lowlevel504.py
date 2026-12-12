#!/usr/bin/env python3
"""Build the frozen FirstAgent LowLevel-504 MemBench subset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
from collections import Counter, defaultdict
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


def source_commit(source_root: Path) -> str:
    repo = source_root.parents[1]
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/membench/repo/MemData/FirstAgent"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/membench/lowlevel504"),
    )
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument("--per-stratum", type=int, default=36)
    args = parser.parse_args()

    output_agent = args.output / "MemData" / "FirstAgent"
    output_agent.mkdir(parents=True, exist_ok=True)
    manifest_files: dict[str, dict] = {}
    selections: list[dict] = []
    seen_sample_keys: set[tuple[str, str, str]] = set()
    seen_questions: set[str] = set()

    for category_index, category in enumerate(CATEGORIES):
        source_path = args.source / f"{category}.json"
        with source_path.open(encoding="utf-8") as handle:
            source = json.load(handle)

        subset: dict[str, list[dict]] = {}
        category_tids: dict[str, list] = {}
        for topic_index, topic in enumerate(TOPICS):
            records = source.get(topic) or []
            if len(records) < args.per_stratum:
                raise ValueError(
                    f"{category}/{topic} has {len(records)} records, "
                    f"needs {args.per_stratum}"
                )
            rng = random.Random(
                args.seed + category_index * 10_000 + topic_index * 1_000
            )
            candidate_indices = list(range(len(records)))
            rng.shuffle(candidate_indices)
            selected_indices = []
            for source_index in candidate_indices:
                qa = records[source_index].get("QA") or {}
                question = str(qa.get("question") or "").strip()
                question_sha = hashlib.sha256(
                    question.encode("utf-8")
                ).hexdigest()
                if question_sha in seen_questions:
                    continue
                selected_indices.append(source_index)
                seen_questions.add(question_sha)
                if len(selected_indices) == args.per_stratum:
                    break
            if len(selected_indices) != args.per_stratum:
                raise ValueError(
                    f"{category}/{topic} has only {len(selected_indices)} "
                    "globally unique questions available"
                )
            selected_indices.sort()
            selected = [records[index] for index in selected_indices]
            subset[topic] = selected
            category_tids[topic] = [record.get("tid") for record in selected]

            for source_index, record in zip(selected_indices, selected):
                tid = str(record.get("tid"))
                sample_key = (category, topic, tid)
                if sample_key in seen_sample_keys:
                    raise ValueError(f"duplicate sample key: {sample_key}")
                seen_sample_keys.add(sample_key)
                qa = record.get("QA") or {}
                question = str(qa.get("question") or "").strip()
                question_sha = hashlib.sha256(question.encode("utf-8")).hexdigest()
                selections.append({
                    "category": category,
                    "topic": topic,
                    "tid": record.get("tid"),
                    "source_index": source_index,
                    "qid": f"FirstAgent/{category}/{topic}/{tid}",
                    "source_qid": qa.get("qid"),
                    "question_sha256": question_sha,
                })

        output_path = output_agent / f"{category}.json"
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(subset, handle, ensure_ascii=False, separators=(",", ":"))

        manifest_files[category] = {
            "source_relative_path": str(source_path),
            "output_relative_path": str(output_path),
            "source_sha256": sha256_file(source_path),
            "output_sha256": sha256_file(output_path),
            "topics": {topic: len(subset[topic]) for topic in TOPICS},
            "tids": category_tids,
        }

    expected = len(CATEGORIES) * len(TOPICS) * args.per_stratum
    if len(selections) != expected:
        raise AssertionError(f"selected {len(selections)}, expected {expected}")

    selection_path = args.output / "selection.csv"
    with selection_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selections[0]))
        writer.writeheader()
        writer.writerows(selections)

    composition: dict[str, dict[str, dict]] = {}
    for category in CATEGORIES:
        composition[category] = {}
        for topic in TOPICS:
            stratum = [
                row for row in selections
                if row["category"] == category and row["topic"] == topic
            ]
            composition[category][topic] = {
                "count": len(stratum),
                "qids": [row["qid"] for row in stratum],
                "tids": [row["tid"] for row in stratum],
            }

    composition_path = args.output / "composition.json"
    with composition_path.open("w", encoding="utf-8") as handle:
        json.dump(composition, handle, ensure_ascii=False, indent=2)

    sorted_qids = sorted(row["qid"] for row in selections)
    qid_list_path = args.output / "qids.sorted.txt"
    with qid_list_path.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(sorted_qids))
        handle.write("\n")

    block_members: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in selections:
        block_members[(row["topic"], str(row["tid"]))].append(row["qid"])

    def block_sort_key(item: tuple[tuple[str, str], list[str]]) -> tuple[int, int]:
        (topic, tid), _ = item
        return TOPICS.index(topic), int(tid)

    blocks = []
    for (topic, tid), qids in sorted(block_members.items(), key=block_sort_key):
        blocks.append({
            "block_id": f"{topic}/{tid}",
            "topic": topic,
            "tid": int(tid),
            "size": len(qids),
            "qids": sorted(qids),
        })
    blocks_path = args.output / "blocks.json"
    with blocks_path.open("w", encoding="utf-8") as handle:
        json.dump(blocks, handle, ensure_ascii=False, indent=2)

    block_size_counts = Counter(block["size"] for block in blocks)
    repeated_block_count = sum(block["size"] > 1 for block in blocks)
    cross_category_pair_count = sum(
        block["size"] * (block["size"] - 1) // 2 for block in blocks
    )

    composition_md_path = args.output / "COMPOSITION.md"
    with composition_md_path.open("w", encoding="utf-8") as handle:
        handle.write("# MemBench FirstAgent LowLevel-504 Composition\n\n")
        handle.write(
            "Canonical qid format: `FirstAgent/{category}/{topic}/{tid}`. "
            "The source `QA.qid` field is `0` for every selected record and "
            "is retained only as `source_qid` in `selection.csv`.\n\n"
        )
        handle.write(
            "Bootstrap block: category-stripped `(topic, tid)`. Cross-category "
            "records sharing this key are category-specific dialogue variants "
            "of the same underlying subject/event inventory. The frozen set "
            f"contains {len(blocks)} blocks.\n\n"
        )
        handle.write("| Category | roles | events | Total |\n")
        handle.write("|---|---:|---:|---:|\n")
        for category in CATEGORIES:
            roles_n = composition[category]["roles"]["count"]
            events_n = composition[category]["events"]["count"]
            handle.write(
                f"| {category} | {roles_n} | {events_n} | "
                f"{roles_n + events_n} |\n"
            )
        handle.write("| **Total** | **252** | **252** | **504** |\n\n")
        for category in CATEGORIES:
            for topic in TOPICS:
                info = composition[category][topic]
                handle.write(
                    f"## {category} / {topic} ({info['count']})\n\n"
                )
                handle.write("```text\n")
                handle.write("\n".join(info["qids"]))
                handle.write("\n```\n\n")

    manifest = {
        "benchmark": "MemBench",
        "protocol": (
            "FirstAgent LowLevel-504: 7 categories x 2 topics x "
            f"{args.per_stratum} samples"
        ),
        "created_date": "2026-09-03",
        "source_repository": "https://github.com/import-myself/Membench",
        "source_commit": source_commit(args.source),
        "agent": "FirstAgent",
        "categories": CATEGORIES,
        "topics": TOPICS,
        "samples_per_category_topic": args.per_stratum,
        "samples_per_category": args.per_stratum * len(TOPICS),
        "selection_seed": args.seed,
        "selection_rule": (
            "Independent seeded shuffle without replacement within each "
            "category-topic stratum; globally duplicate exact question text "
            "is skipped and replaced by the next shuffled candidate; selected "
            "records are stored in source order"
        ),
        "question_text_deduplication": "global exact-text SHA-256 assertion",
        "qid_scheme": "FirstAgent/{category}/{topic}/{tid}",
        "source_qid_note": (
            "The source QA.qid field is 0 for all selected records; use the "
            "canonical qid for joins and evaluation trajectories"
        ),
        "qid_list_file": str(qid_list_path),
        "qid_count": len(sorted_qids),
        "qid_list_sha256": sha256_file(qid_list_path),
        "bootstrap_block": {
            "definition": "category-stripped (topic, tid)",
            "rationale": (
                "Cross-category records with the same topic/tid are generated "
                "from the same underlying subject/event inventory but use "
                "category-specific dialogue and QA variants"
            ),
            "block_map_file": str(blocks_path),
            "block_count": len(blocks),
            "repeated_key_count": repeated_block_count,
            "sample_excess_after_merging": len(selections) - len(blocks),
            "multiplicity": {
                str(size): count for size, count in sorted(block_size_counts.items())
            },
            "cross_category_pair_count": cross_category_pair_count,
            "audit": {
                "message_list_exact_match_pairs": 0,
                "interpretation": (
                    "Same source inventory, independently rendered per category; "
                    "not byte-identical duplicate conversations"
                ),
                "examples": [
                    "roles/21: simple and knowledge_update share the same role/entity inventory",
                    "events/41: simple and comparative share the same event inventory",
                ],
            },
        },
        "selection_file": str(selection_path),
        "composition_json": str(composition_path),
        "composition_markdown": str(composition_md_path),
        "blocks_json": str(blocks_path),
        "files": manifest_files,
        "sample_count": len(selections),
    }
    manifest_path = args.output / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    print(f"Wrote {len(selections)} samples to {args.output}")
    print(f"Manifest: {manifest_path}")
    print(f"Selection: {selection_path}")
    print(f"QID list: {qid_list_path} ({sha256_file(qid_list_path)})")
    print(f"Bootstrap blocks: {blocks_path} ({len(blocks)} blocks)")


if __name__ == "__main__":
    main()
