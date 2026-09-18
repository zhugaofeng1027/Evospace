#!/usr/bin/env python3
"""Run the corrected non-Cat5 paired patch-scope pilot.

Each replicate evaluates the same 30 qids with a frozen base memory and with
the selected patch visible only to its target qid.  The runner keeps the API
fresh (provider prefix cache is allowed) and writes an invalid-answer audit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
import sys
sys.path.insert(0, str(ROOT / "scripts"))
import run_patch_scope_learning_pilot as shared_runner
import run_three_arm_fresh_reeval as shared
from evolvemem.benchmarks import LoCoMoAdapter
from run_benchmark import _merge_samples_for_evolution


def qid_of(qa: dict) -> str:
    return str((qa.get("meta") or {}).get("qid") or "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=ROOT / "exp/locomo/qwen3.6-flash/patch_scope_learning_pilot/pilot_v2_manifest.json")
    ap.add_argument("--output-root", type=Path, default=ROOT / "exp/locomo/qwen3.6-flash/patch_scope_learning_pilot_v2")
    ap.add_argument("--replicates", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20260906)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    samples = LoCoMoAdapter().load(str(shared.DATA))
    _, all_qa = _merge_samples_for_evolution(samples)
    selected = {u["target"]["qid"] for u in manifest["units"]}
    selected.update(x["qid"] for u in manifest["units"] for x in u["related"])
    selected.update(x["qid"] for u in manifest["units"] for x in u["hard_negative"])
    qa_items = [qa for qa in all_qa if qid_of(qa) in selected]
    if len(qa_items) != int(manifest["unique_query_count"]):
        raise RuntimeError(f"manifest/query mismatch: {len(qa_items)} vs {manifest['unique_query_count']}")

    base_memories = json.loads(shared_runner.BASE_MEMORIES.read_text())
    patch_memories = shared_runner.load_scope_memories("strict_qid", manifest, all_qa)
    # Boundary pilot intervention: force each patch to be visible to its own
    # target, related, and hard-negative qids.  This is intentionally broader
    # than strict_qid so the experiment measures help and harm from reuse.
    qids_by_patch = {}
    for unit in manifest["units"]:
        qids_by_patch[unit["patch_id"]] = [
            unit["target"]["qid"],
            *[x["qid"] for x in unit["related"]],
            *[x["qid"] for x in unit["hard_negative"]],
        ]
    for memory in patch_memories[len(base_memories):]:
        patch_id = memory.get("source_patch_id")
        if patch_id in qids_by_patch:
            memory["target_qids"] = sorted(set(qids_by_patch[patch_id]))
    config = json.loads(shared_runner.CONFIG.read_text())["final_config"]
    configs = {qid_of(qa): config for qa in qa_items}
    key_base = dict(shared._load_key_config(str(ROOT / "openai_key.yaml")))
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "manifest.json").write_text(json.dumps({
        **manifest,
        "replicates": args.replicates,
        "seed": args.seed,
        "concurrency": args.concurrency,
        "conditions": ["no_patch", "forced_patch_visible"],
        "invalid_policy": "answers equal to '{' or empty are invalid and reported separately",
    }, ensure_ascii=False, indent=2))

    for rep in range(1, args.replicates + 1):
        for condition, memories in (("no_patch", base_memories), ("forced_patch_visible", patch_memories)):
            arm = f"rep{rep:02d}_{condition}"
            out_parent = args.output_root / f"replicate_{rep:02d}"
            out_parent.mkdir(parents=True, exist_ok=True)
            shared.OUT = out_parent
            shared.NAMESPACE = f"patch-scope-pilot-v2:{condition}:rep{rep}:seed{args.seed}"
            key_cfg = dict(key_base)
            key_cfg.update({
                "temperature": 0.0,
                "seed": args.seed + rep,
                "cache_bypass": False,
                "prompt_cache_key": shared.NAMESPACE,
            })
            embedder = shared.SentenceTransformer(str(shared_runner.EMBED), device="cpu")
            index = shared.MultiViewIndex(memories, embedder, query_scoped_targeting=True)
            shared.run_arm(arm, qa_items, configs, index, embedder, key_cfg, args.concurrency)
            result_dir = out_parent / arm
            rows = [json.loads(line) for line in (result_dir / "query_results.jsonl").read_text().splitlines()]
            invalid = []
            for row in rows:
                pred = str(row.get("prediction") or "").strip()
                if not pred or pred == "{" or row.get("f1") is None:
                    invalid.append({"qid": row.get("qid"), "prediction": pred, "f1": row.get("f1")})
            (result_dir / "invalid_answer_audit.json").write_text(json.dumps({
                "invalid_count": len(invalid),
                "invalid_rows": invalid,
                "valid_count": len(rows) - len(invalid),
            }, ensure_ascii=False, indent=2))
            print(f"completed {arm}: {len(rows)} queries, invalid={len(invalid)}", flush=True)


if __name__ == "__main__":
    main()
