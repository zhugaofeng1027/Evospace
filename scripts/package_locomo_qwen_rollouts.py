#!/usr/bin/env python3
"""Build a compact, audit-ready archive for the three LoCoMo Qwen rollouts."""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
SOURCE = ROOT / "exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed"
OUTPUT = ROOT / "exp/main result/locomo/qwen3.6-flash/locomo_qwen_rollouts_1_2_3_under100mb_20260904.tar.gz"
ROLLOUTS = {
    "rollout1": 20260903,
    "rollout2": 20260904,
    "rollout3": 20260905,
}


def compact_retrieved(item: dict) -> dict:
    keys = (
        "memory_id",
        "content",
        "session_id",
        "dia_ids",
        "source_sample_id",
        "source_date",
        "score",
    )
    return {key: item.get(key) for key in keys if item.get(key) is not None}


def compact_row(
    row: dict, *, include_retrieval: bool, include_reasoning: bool
) -> dict:
    trajectory = row.get("trajectory") or {}
    input_data = trajectory.get("input") or {}
    retrieval = trajectory.get("retrieval") or {}
    compact = {
        key: row.get(key)
        for key in (
            "qid",
            "category",
            "subcategory",
            "qtype",
            "question",
            "reference",
            "prediction",
            "f1",
            "primary",
            "metrics",
            "config_id",
            "context_sha256",
            "retrieved_ids_sha256",
        )
        if row.get(key) is not None
    }
    compact_trajectory = {
        "input": {
            key: input_data.get(key)
            for key in ("sample_id", "qid", "category", "qtype", "meta")
            if input_data.get(key) is not None
        },
        "layer_metrics": trajectory.get("layer_metrics") or {},
        "execution": trajectory.get("execution") or {},
        "output": trajectory.get("output") or {},
    }
    if include_retrieval:
        compact_trajectory["retrieval"] = {
            "reference_date": retrieval.get("reference_date"),
            "final_retrieved": [
                compact_retrieved(item)
                for item in retrieval.get("final_retrieved") or []
            ],
        }
    if include_reasoning:
        compact_trajectory["reasoning"] = trajectory.get("reasoning") or {}
    compact["trajectory"] = compact_trajectory
    return compact


def compact_jsonl(
    source: Path,
    destination: Path,
    *,
    include_retrieval: bool,
    include_reasoning: bool,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8") as reader, destination.open(
        "w", encoding="utf-8"
    ) as writer:
        for line in reader:
            if line.strip():
                writer.write(
                    json.dumps(
                        compact_row(
                            json.loads(line),
                            include_retrieval=include_retrieval,
                            include_reasoning=include_reasoning,
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )


def copy_small_files(seed_source: Path, seed_output: Path) -> None:
    allowed_names = {
        "api_cache_summary.json",
        "config_evolution.log",
        "evolution_final.json",
        "evolution_summary.json",
        "force_sg_r3.log",
        "manifest.json",
        "meta_proposals.jsonl",
        "round_0.json",
        "round_1.json",
        "round_2.json",
        "round_3.json",
        "round_4.json",
        "round_5.json",
        "round_6.json",
        "round_7.json",
        "run_manifest.json",
        "run_meta.json",
        "status.json",
        "summary.json",
    }
    for source in seed_source.rglob("*"):
        if not source.is_file() or "quarantine" in source.parts:
            continue
        if source.name in allowed_names or source.name.endswith("_decision.json"):
            destination = seed_output / source.relative_to(seed_source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        elif source.name == "new_memories.json" or source.name == (
            "round_3_committed_memories.json"
        ):
            destination = seed_output / source.relative_to(seed_source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="locomo_qwen_bundle_") as temporary:
        bundle = Path(temporary) / "locomo_qwen_rollouts_1_2_3"
        bundle.mkdir()
        readme = bundle / "README.txt"
        readme.write_text(
            "LoCoMo Qwen EvolveMem-2.0 rollout bundle\n"
            "Created: 2026-09-04\n\n"
            "rollout1 = seed 20260903\n"
            "rollout2 = seed 20260904\n"
            "rollout3 = seed 20260905\n\n"
            "The common formal endpoint is SG R3. Rollout 1 additionally contains "
            "R4/R5 decision metadata. Query trajectories are losslessly preserved "
            "for scientific fields while redundant retrieval-step diagnostics and "
            "per-request API ledgers are omitted. API cache summaries are included.\n",
            encoding="utf-8",
        )
        for rollout, seed in ROLLOUTS.items():
            seed_source = SOURCE / f"seed_{seed}"
            seed_output = bundle / rollout
            copy_small_files(seed_source, seed_output)
            for source in seed_source.rglob("raw_results.jsonl"):
                if "quarantine" in source.parts:
                    continue
                relative = source.relative_to(seed_source).with_name(
                    "query_trajectories.compact.jsonl"
                )
                compact_jsonl(
                    source,
                    seed_output / relative,
                    include_retrieval=False,
                    include_reasoning=False,
                )
            for source in seed_source.rglob("query_results.jsonl"):
                if "quarantine" in source.parts:
                    continue
                round_dir = source.parent.name
                round_match = __import__("re").match(r"round_(\d+)_", round_dir)
                if round_match and int(round_match.group(1)) > 3:
                    continue
                full_trajectory = (
                    "frozen_config_baseline" in round_dir
                    or round_dir.endswith("_candidate")
                )
                relative = source.relative_to(seed_source).with_name(
                    "query_trajectories.compact.jsonl"
                )
                compact_jsonl(
                    source,
                    seed_output / relative,
                    include_retrieval=full_trajectory,
                    include_reasoning=full_trajectory,
                )

        if OUTPUT.exists():
            raise FileExistsError(OUTPUT)
        with tarfile.open(OUTPUT, "w:gz", compresslevel=9) as archive:
            archive.add(bundle, arcname=bundle.name)

    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    print(json.dumps({
        "output": str(OUTPUT),
        "bytes": OUTPUT.stat().st_size,
        "sha256": digest,
    }, indent=2))


if __name__ == "__main__":
    main()
