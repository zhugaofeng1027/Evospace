#!/usr/bin/env python3
"""Fresh D+SG confirmation with query-scoped incremental memories."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_three_arm_fresh_reeval as shared
from evolvemem.benchmarks import LoCoMoAdapter
from evolvemem.multi_retriever import MultiViewIndex
from run_benchmark import _load_key_config, _merge_samples_for_evolution


SOURCE = ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_self_guided_targeting_four_arm"
OUT = ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_self_guided_scoped_confirmation"
NAMESPACE = "self-guided-scoped-confirmation-full-locomo-20260902-v3"
SEED = 20260902


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=256)
    args = parser.parse_args()
    if any(path.is_file() for path in OUT.rglob("*")):
        raise FileExistsError(f"fresh output is not empty: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)

    samples = LoCoMoAdapter().load(str(shared.DATA))
    _, qa_items = _merge_samples_for_evolution(samples)
    augmented_memories = json.loads((SOURCE / "augmented_memories.json").read_text())
    base_count = int(json.loads((SOURCE / "manifest.json").read_text())["base_memories"])
    incremental = augmented_memories[base_count:]
    if len(qa_items) != 1986 or len(incremental) != 588:
        raise ValueError("frozen self-guided artifacts do not match expected counts")
    if not all(memory.get("target_qids") for memory in incremental):
        raise ValueError("every incremental memory must have target_qids")

    d_manifest = json.loads(
        (ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_arm_d_fresh_reeval/manifest.json").read_text()
    )
    base = d_manifest["simplified_global_config"]
    cat5 = d_manifest["cat5_exception_config"]
    configs = {
        shared.qid_of(qa): cat5 if int(qa.get("category", 0)) == 5 else base
        for qa in qa_items
    }
    key_cfg = dict(_load_key_config(str(ROOT / "openai_key.yaml")))
    key_cfg.update({
        "temperature": 0.0,
        "seed": SEED,
        "cache_bypass": True,
        "cache_bypass_namespace": NAMESPACE,
    })
    manifest = {
        "experiment": "D plus self-guided query-scoped incremental memories",
        "date": "2026-09-02",
        "control_results": str(SOURCE / "D/query_results.jsonl"),
        "queries": len(qa_items),
        "base_memories": base_count,
        "incremental_memories": len(incremental),
        "augmented_memories": len(augmented_memories),
        "scope_rule": (
            "base memories visible globally; memory with target_qids visible only "
            "when current qid is listed"
        ),
        "preregistered_global_delta_threshold": 0.04,
        "preregistered_non_target_guardrail": (
            "conversation-block bootstrap 95% CI contains zero"
        ),
        "namespace": NAMESPACE,
        "seed": SEED,
        "temperature": 0.0,
        "cache_bypass": True,
        "api_concurrency": args.concurrency,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))

    embedder = shared.SentenceTransformer(str(shared.EMBED), device="cpu")
    index = MultiViewIndex(
        augmented_memories,
        embedder,
        query_scoped_targeting=True,
    )
    shared.OUT = OUT
    shared.NAMESPACE = NAMESPACE
    shared.run_arm(
        "D_SG_SCOPED",
        qa_items,
        configs,
        index,
        embedder,
        key_cfg,
        args.concurrency,
    )


if __name__ == "__main__":
    main()
