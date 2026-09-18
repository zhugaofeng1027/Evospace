#!/usr/bin/env python3
"""Run the A/D/D+SG-scoped full-LoCoMo main table across paired seeds."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SOURCE = ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_self_guided_targeting_four_arm"
D_MANIFEST = ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_arm_d_fresh_reeval/manifest.json"
RR084 = Path(
    "/Users/zhugaofeng/Documents/EvolveMem/.tmp/policy-card-core-20260826/"
    "experiments/rr084_native_parity/native_full_20260821T060554Z"
)
DATA = ROOT / "data/locomo10.json"
MEMORIES = (
    ROOT
    / "data/Users/zhugaofeng/project/EvolveMemory-cluster/data/extracted_memories.json"
)
EMBED = ROOT / "model/embedding"
OUT = ROOT / "exp/main result/locomo/qwen3.6-flash/evolvemem_main_table_multiseed"
DEFAULT_SEEDS = (20260903, 20260904, 20260905)
ARM_ORDER = ("A", "D", "D_SG_SCOPED")


def build_run_plan(seeds: list[int]) -> list[dict[str, Any]]:
    return [
        {"seed": int(seed), "arm": arm}
        for seed in seeds
        for arm in ARM_ORDER
    ]


def make_seed_key_config(base: dict[str, Any], *, seed: int) -> dict[str, Any]:
    cfg = dict(base)
    cfg.update({
        "temperature": 0.0,
        "seed": int(seed),
        "cache_bypass": False,
    })
    cfg.pop("cache_bypass_namespace", None)
    return cfg


def assert_group_api_health(
    before: dict[str, Any],
    after: dict[str, Any],
) -> None:
    new_failures = int(after.get("failed_calls") or 0) - int(
        before.get("failed_calls") or 0
    )
    new_empty = int(after.get("empty_responses") or 0) - int(
        before.get("empty_responses") or 0
    )
    if new_failures:
        raise RuntimeError(
            f"rejecting config group after {new_failures} new API failures"
        )
    if new_empty:
        raise RuntimeError(
            f"rejecting config group after {new_empty} new empty responses"
        )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip()]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def qid_of(qa: dict[str, Any]) -> str:
    return str((qa.get("meta") or {}).get("qid") or "")


def config_key(config: dict[str, Any]) -> str:
    raw = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def load_arm_a_config() -> dict[str, Any]:
    analysis = json.loads((RR084 / "analysis.json").read_text())
    global_info = analysis["global"]
    best_round = int(global_info["best_round"])
    return next(
        row["retrieval_config"]
        for row in global_info["trajectory"]
        if int(row["round"]) == best_round
    )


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


def run_arm(
    *,
    arm: str,
    seed: int,
    qa_items: list[dict[str, Any]],
    config_by_qid: dict[str, dict[str, Any]],
    index: Any,
    embedder: Any,
    base_key_cfg: dict[str, Any],
    concurrency: int,
) -> None:
    from evolvemem.api_cache import APICacheTracker, make_tracked_llm_call
    from evolvemem.benchmarks import LoCoMoAdapter
    from evolvemem.evolution import EvolutionConfig, EvolutionEngine
    from evolvemem.multi_retriever import RetrievalConfig

    arm_dir = OUT / f"seed_{seed}" / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    output_path = arm_dir / "query_results.jsonl"
    ledger_path = arm_dir / "api_calls.jsonl"
    completed_rows = load_jsonl(output_path) if output_path.exists() else []
    completed = {str(row["qid"]) for row in completed_rows}
    if len(completed) != len(completed_rows):
        raise ValueError(f"duplicate qids in {output_path}")

    tracker = APICacheTracker(
        ledger_path=ledger_path,
        summary_path=arm_dir / "api_cache_summary.json",
    )
    if ledger_path.exists():
        tracker.load_existing_ledger()
    key_cfg = make_seed_key_config(base_key_cfg, seed=seed)
    llm = make_tracked_llm_call(key_cfg, tracker)
    engine = EvolutionEngine(
        llm_call=llm,
        embedder=embedder,
        config=EvolutionConfig(
            max_rounds=1,
            api_concurrency=concurrency,
            cache_dir=str(arm_dir / "cache"),
            results_dir=str(arm_dir),
        ),
        adapter=LoCoMoAdapter(),
        llm_call_factory=lambda _: llm,
    )

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    configs: dict[str, dict[str, Any]] = {}
    for qa in qa_items:
        qid = qid_of(qa)
        config = config_by_qid[qid]
        key = config_key(config)
        configs[key] = config
        groups[key].append(qa)

    started = time.time()
    with output_path.open("a") as output:
        for group_number, (key, group) in enumerate(groups.items(), 1):
            pending = [qa for qa in group if qid_of(qa) not in completed]
            if not pending:
                continue
            cache_before = tracker.snapshot()
            results = engine._evaluate_qa(
                index,
                pending,
                RetrievalConfig(**configs[key]),
            )
            assert_group_api_health(cache_before, tracker.snapshot())
            for result in results:
                qid = str(result.qid)
                if qid in completed:
                    raise ValueError(f"duplicate result for {qid}")
                output.write(
                    json.dumps(
                        serialize_result(result, arm, key),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                completed.add(qid)
            output.flush()
            print(
                f"seed={seed} arm={arm}: group {group_number}/{len(groups)}, "
                f"completed {len(completed)}/{len(qa_items)}",
                flush=True,
            )

    rows = load_jsonl(output_path)
    if len(rows) != len(qa_items) or len({row["qid"] for row in rows}) != len(qa_items):
        raise ValueError(f"incomplete arm {seed}/{arm}: {len(rows)} rows")
    cache_summary = tracker.write_summary()
    summary = {
        "arm": arm,
        "seed": seed,
        "n_queries": len(rows),
        "mean_f1": sum(float(row["f1"]) for row in rows) / len(rows),
        "config_count": len(groups),
        "config_table": configs,
        "temperature": 0.0,
        "cache_bypass": False,
        "cache_mode": "provider_prompt_prefix_only",
        "api_concurrency": concurrency,
        "duration_seconds": time.time() - started,
        "api_cache": cache_summary,
    }
    (arm_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(
        f"seed={seed} arm={arm}: mean_f1={summary['mean_f1']:.6f}, "
        f"provider_hits={cache_summary['provider_cache_hits']}/"
        f"{cache_summary['cache_control_applied_successes']}",
        flush=True,
    )


def main() -> None:
    from sentence_transformers import SentenceTransformer

    from evolvemem.benchmarks import LoCoMoAdapter
    from evolvemem.multi_retriever import MultiViewIndex
    from run_benchmark import _load_key_config, _merge_samples_for_evolution

    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in DEFAULT_SEEDS),
    )
    parser.add_argument("--arms", default=",".join(ARM_ORDER))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    requested_arms = [value.strip() for value in args.arms.split(",") if value.strip()]
    unknown = set(requested_arms) - set(ARM_ORDER)
    if unknown:
        raise ValueError(f"unknown arms: {sorted(unknown)}")
    if len(seeds) != len(set(seeds)):
        raise ValueError("seeds must be unique")
    existing = [path for path in OUT.rglob("*") if path.is_file()]
    if existing and not args.resume:
        raise FileExistsError(f"output is not empty: {OUT}; use --resume")
    OUT.mkdir(parents=True, exist_ok=True)

    samples = LoCoMoAdapter().load(str(DATA))
    _, qa_items = _merge_samples_for_evolution(samples)
    base_memories = json.loads(MEMORIES.read_text())
    augmented_path = SOURCE / "augmented_memories.json"
    augmented_memories = json.loads(augmented_path.read_text())
    source_manifest = json.loads((SOURCE / "manifest.json").read_text())
    base_count = int(source_manifest["base_memories"])
    incremental = augmented_memories[base_count:]
    if len(qa_items) != 1986 or len(base_memories) != base_count or len(incremental) != 588:
        raise ValueError("frozen full-LoCoMo artifacts do not match expected counts")
    if not all(memory.get("target_qids") for memory in incremental):
        raise ValueError("every incremental memory must include target_qids")

    arm_a = load_arm_a_config()
    d_manifest = json.loads(D_MANIFEST.read_text())
    d_base = d_manifest["simplified_global_config"]
    d_cat5 = d_manifest["cat5_exception_config"]
    qids = {qid_of(qa) for qa in qa_items}
    treatments = {
        "A": {qid: arm_a for qid in qids},
        "D": {
            qid_of(qa): d_cat5 if int(qa.get("category", 0)) == 5 else d_base
            for qa in qa_items
        },
    }
    treatments["D_SG_SCOPED"] = treatments["D"]
    plan = [
        item for item in build_run_plan(seeds)
        if item["arm"] in requested_arms
    ]
    manifest = {
        "experiment": "A/D/D+SG-scoped full-LoCoMo three-seed main table",
        "date": "2026-09-02",
        "queries": len(qa_items),
        "seeds": seeds,
        "arms": {
            "A": "original EvolveMem global incumbent",
            "D": "simplified global config plus Cat5 handler exception",
            "D_SG_SCOPED": "D plus frozen self-guided query-scoped memories",
        },
        "temperature": 0.0,
        "cache_bypass": False,
        "cache_mode": "provider prompt-prefix cache; completions always regenerated",
        "api_concurrency": args.concurrency,
        "base_memories": len(base_memories),
        "incremental_memories": len(incremental),
        "frozen_artifacts": {
            "base_memories": {
                "path": str(MEMORIES),
                "sha256": file_sha256(MEMORIES),
            },
            "augmented_memories": {
                "path": str(augmented_path),
                "sha256": file_sha256(augmented_path),
            },
            "targets": {
                "path": str(SOURCE / "targets_no_gold.jsonl"),
                "sha256": file_sha256(SOURCE / "targets_no_gold.jsonl"),
            },
        },
        "run_plan": plan,
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    embedder = SentenceTransformer(str(EMBED), device="cpu")
    base_index = MultiViewIndex(base_memories, embedder)
    scoped_index = MultiViewIndex(
        augmented_memories,
        embedder,
        query_scoped_targeting=True,
    )
    base_key_cfg = dict(_load_key_config(str(ROOT / "openai_key.yaml")))
    for item in plan:
        arm = str(item["arm"])
        run_arm(
            arm=arm,
            seed=int(item["seed"]),
            qa_items=qa_items,
            config_by_qid=treatments[arm],
            index=scoped_index if arm == "D_SG_SCOPED" else base_index,
            embedder=embedder,
            base_key_cfg=base_key_cfg,
            concurrency=args.concurrency,
        )


if __name__ == "__main__":
    main()
