#!/usr/bin/env python3
"""Force exploratory MemBench LowLevel-28 SG rounds after committed R1."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_frozen_memory_mechanism_ablation as memory_loop
from continue_evolvemem2_sg import scoped_exposure_audit
from evolvemem.benchmarks import MemBenchAdapter
from evolvemem.multi_retriever import RetrievalConfig
from run_benchmark import _merge_samples_for_evolution
from run_membench28_qwen_sg import (
    BASE_MEMORIES,
    DATA,
    MODEL,
    SEED,
    evaluate_membench,
)


DEFAULT_OUT = ROOT / "exp/main result/membench/qwen3.6-flash/lowlevel28/membench_lowlevel28_qwen_evolvemem2_rollout1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--start-round", type=int, default=2)
    parser.add_argument("--end-round", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--locator-concurrency", type=int, default=32)
    parser.add_argument("--extraction-concurrency", type=int, default=32)
    parser.add_argument("--extraction-batch-size", type=int, default=8)
    args = parser.parse_args()

    out = args.output_dir.expanduser().resolve()
    phase_out = out / f"seed_{SEED}" / "memory_evolution"
    status_path = phase_out / "status.json"
    config_path = out / "native_config_loop/evolution_summary.json"
    committed_path = phase_out / "round_1_committed_memories.json"
    rows_path = phase_out / "EvolveMem2/round_1_candidate/query_results.jsonl"
    required = (status_path, config_path, committed_path, rows_path)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"cannot continue SG; missing: {missing}")
    if args.start_round != 2 or args.end_round < args.start_round:
        raise ValueError("this exploratory continuation must begin at SG R2")

    status = json.loads(status_path.read_text())
    r1_decisions = [
        decision for decision in status["decisions"]
        if int(decision["round"]) == 1
    ]
    if len(r1_decisions) != 1 or not r1_decisions[0].get("sg_promoted"):
        raise RuntimeError("SG R1 must exist and be committed before continuation")
    decisions = r1_decisions

    config_summary = json.loads(config_path.read_text())
    allowed = set(RetrievalConfig.__dataclass_fields__)
    clean_config = {
        key: value
        for key, value in config_summary["final_config"].items()
        if key in allowed
    }
    RetrievalConfig(**clean_config)

    samples = MemBenchAdapter(category_hints=True).load(
        str(DATA), agent="FirstAgent"
    )
    sessions, qa_items = _merge_samples_for_evolution(samples)
    if len(samples) != 28 or len(qa_items) != 28:
        raise RuntimeError("formal LowLevel-28 inputs changed")
    config_by_qid = {memory_loop.qid_of(qa): clean_config for qa in qa_items}
    all_qids = set(config_by_qid)
    base_memories = json.loads(BASE_MEMORIES.read_text())
    memories = json.loads(committed_path.read_text())
    rows = memory_loop.load_jsonl(rows_path)
    if len(rows) != 28 or len(memories) <= len(base_memories):
        raise RuntimeError("committed SG R1 state is incomplete")

    memory_loop.OUT = phase_out
    memory_loop.SEED = SEED
    memory_loop.NAMESPACE = "membench-lowlevel28-qwen-forced-sg-r1-r3"
    memory_loop.MODEL = MODEL
    memory_loop.KEY_FILE = ROOT / "openai_key.yaml"
    memory_loop.REASONING_EFFORT = None
    memory_loop.evaluate = evaluate_membench
    embedder = SentenceTransformer(str(ROOT / "model/embedding"), device="cpu")

    manifest_path = phase_out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["exploratory_forced_sg"] = {
        "continued_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rounds": list(range(args.start_round, args.end_round + 1)),
        "meaning": (
            "always execute locator and targeted extraction; retain normal "
            "promotion and scoped-safety gates"
        ),
        "supersedes_previous_no_op_rounds": True,
    }
    memory_loop.write_json(manifest_path, manifest)

    for round_id in range(args.start_round, args.end_round + 1):
        previous_rows = rows
        additions, target_qids = memory_loop.sg_scoped_additions(
            arm="EvolveMem2",
            round_id=round_id,
            rows=previous_rows,
            memories=memories,
            sessions=sessions,
            locator_concurrency=args.locator_concurrency,
            extraction_concurrency=args.extraction_concurrency,
            batch_size=args.extraction_batch_size,
        )
        shadow_rows = evaluate_membench(
            arm="EvolveMem2",
            round_id=round_id,
            label="no_change_shadow",
            memories=memories,
            qa_items=qa_items,
            configs=config_by_qid,
            embedder=embedder,
            concurrency=args.concurrency,
            query_scoped=True,
        )
        candidate_memories = memories + additions
        candidate_rows = evaluate_membench(
            arm="EvolveMem2",
            round_id=round_id,
            label="candidate",
            memories=candidate_memories,
            qa_items=qa_items,
            configs=config_by_qid,
            embedder=embedder,
            concurrency=args.concurrency,
            query_scoped=True,
        )

        non_target_qids = all_qids - target_qids
        net = memory_loop.paired_summary(
            shadow_rows, candidate_rows, bootstrap_seed=SEED + 100 + round_id
        )
        targets = memory_loop.paired_summary(
            shadow_rows,
            candidate_rows,
            qids=target_qids,
            bootstrap_seed=SEED + 200 + round_id,
        )
        non_targets = memory_loop.paired_summary(
            shadow_rows,
            candidate_rows,
            qids=non_target_qids,
            bootstrap_seed=SEED + 300 + round_id,
        )
        transitions = memory_loop.answer_context_transitions(
            shadow_rows, candidate_rows, target_qids
        )
        context_audit = memory_loop.retrieval_context_audit(
            shadow_rows, candidate_rows, non_target_qids
        )
        exposure_audit = scoped_exposure_audit(
            candidate_rows, additions, target_qids
        )
        false_true = transitions.get("false->true", 0)
        true_false = transitions.get("true->false", 0)
        non_target_ci = non_targets["conversation_block_bootstrap_95_ci"]
        safety_pass = bool(
            exposure_audit["zero_non_target_scoped_memory_exposure"]
            and (
                context_audit["zero_non_target_context_change"]
                or non_target_ci[1] >= 0.0
            )
        )
        promoted = bool(
            additions
            and net["mean_delta_f1"] >= 0.0
            and false_true > true_false
            and safety_pass
        )
        if promoted:
            memories = candidate_memories
            rows = candidate_rows
        else:
            rows = shadow_rows

        net_ci = net["conversation_block_bootstrap_95_ci"]
        registered_stop = bool(
            promoted
            and (
                net["mean_delta_f1"] < 0.01
                or net_ci[0] <= 0.0 <= net_ci[1]
            )
        )
        decision = {
            "round": round_id,
            "exploratory_forced_sg": True,
            "sg_proposed": bool(additions),
            "sg_new_memories": len(additions),
            "sg_target_queries": len(target_qids),
            "sg_promoted": promoted,
            "sg_active_next_round": round_id < args.end_round,
            "registered_stop_would_trigger": registered_stop,
            "previous_to_shadow_drift": memory_loop.paired_summary(
                previous_rows, shadow_rows, bootstrap_seed=SEED + 400 + round_id
            ),
            "candidate_minus_shadow": net,
            "target_candidate_minus_shadow": targets,
            "non_target_candidate_minus_shadow": non_targets,
            "non_target_context_audit": context_audit,
            "non_target_scoped_memory_exposure_audit": exposure_audit,
            "target_answer_in_context_transitions": transitions,
            "candidate_memory_count": len(candidate_memories),
            "committed_memory_count": len(memories),
        }
        decisions.append(decision)
        memory_loop.write_json(
            phase_out / f"round_{round_id}_decision.json", decision
        )
        memory_loop.write_json(
            phase_out / f"round_{round_id}_committed_memories.json", memories
        )
        print(
            f"MemBench SG R{round_id}: additions={len(additions)} "
            f"shadow={net['previous_mean_f1']:.6f} "
            f"candidate={net['current_mean_f1']:.6f} "
            f"net={net['mean_delta_f1']:+.6f} promoted={promoted} "
            f"registered_stop={registered_stop}",
            flush=True,
        )

    status.update(
        {
            "status": "COMPLETE",
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "terminal_f1": statistics.fmean(float(row["f1"]) for row in rows),
            "final_memory_count": len(memories),
            "decisions": decisions,
            "maximum_sg_rounds": args.end_round,
            "exploratory_forced_sg": True,
        }
    )
    memory_loop.write_json(status_path, status)
    memory_loop.write_json(out / "status.json", status)
    print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
