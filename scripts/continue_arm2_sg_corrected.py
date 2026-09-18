#!/usr/bin/env python3
"""Continue Arm2 after correcting the drift-confounded SG admission rule."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer

import run_frozen_memory_mechanism_ablation as frozen
from evolvemem.benchmarks import LoCoMoAdapter
from run_benchmark import _merge_samples_for_evolution


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
SOURCE = ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_frozen_memory_mechanism_ablation"
OUT = ROOT / "exp/ablation study/locomo/qwen3.6-flash/evolvemem_frozen_memory_mechanism_ablation_corrected_arm2"
ARM = "Arm2"


def load_json(path: Path):
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--locator-concurrency", type=int, default=64)
    parser.add_argument("--extraction-concurrency", type=int, default=64)
    parser.add_argument("--extraction-batch-size", type=int, default=8)
    args = parser.parse_args()

    frozen.OUT = OUT
    frozen.NAMESPACE = "frozen-d-arm2-sg-corrected-20260903-v1"
    OUT.mkdir(parents=True, exist_ok=True)

    samples = LoCoMoAdapter().load(str(frozen.DATA))
    sessions, qa_items = _merge_samples_for_evolution(samples)
    configs = frozen.d_configs(qa_items)
    base_memories = load_json(frozen.MEMORIES)

    shared_r0 = frozen.load_jsonl(
        SOURCE / "shared/round_0_baseline/query_results.jsonl"
    )
    arm0_r1 = frozen.load_jsonl(
        SOURCE / "Arm0/round_1_candidate/query_results.jsonl"
    )
    r1_rows = frozen.load_jsonl(
        SOURCE / "Arm2/round_1_candidate/query_results.jsonl"
    )
    r1_additions = load_json(
        SOURCE / "Arm2/round_1_sg_scoped/new_memories.json"
    )
    r1_targets = {
        str(row["qid"])
        for row in frozen.load_jsonl(
            SOURCE / "Arm2/round_1_sg_scoped/targets.jsonl"
        )
    }
    all_qids = {str(row["qid"]) for row in shared_r0}
    r1_non_targets = all_qids - r1_targets
    memories = list(base_memories) + list(r1_additions)

    r1_context_audit = frozen.retrieval_context_audit(
        shared_r0, r1_rows, r1_non_targets
    )
    r1_did_all = frozen.difference_in_differences_summary(
        shared_r0,
        r1_rows,
        shared_r0,
        arm0_r1,
        qids=all_qids,
        bootstrap_seed=frozen.SEED + 301,
    )
    r1_did_targets = frozen.difference_in_differences_summary(
        shared_r0,
        r1_rows,
        shared_r0,
        arm0_r1,
        qids=r1_targets,
        bootstrap_seed=frozen.SEED + 302,
    )
    r1_did_non_targets = frozen.difference_in_differences_summary(
        shared_r0,
        r1_rows,
        shared_r0,
        arm0_r1,
        qids=r1_non_targets,
        bootstrap_seed=frozen.SEED + 303,
    )
    frozen.write_json(OUT / "manifest.json", {
        "experiment": "Corrected Arm2 SG-scoped continuation",
        "date": "2026-09-03",
        "source_experiment": str(SOURCE),
        "source_r1_candidate": str(
            SOURCE / "Arm2/round_1_candidate/query_results.jsonl"
        ),
        "source_r1_sg_memories": str(
            SOURCE / "Arm2/round_1_sg_scoped/new_memories.json"
        ),
        "source_r1_sg_memory_count": len(r1_additions),
        "r1_decision": "promoted after drift correction",
        "r1_non_target_context_audit": r1_context_audit,
        "r1_global_did_vs_same_round_arm0": r1_did_all,
        "r1_target_did_vs_same_round_arm0": r1_did_targets,
        "r1_non_target_did_vs_same_round_arm0": r1_did_non_targets,
        "round_2_and_3_protocol": (
            "Each SG proposal is evaluated against a fresh no-change shadow "
            "pass on the same incumbent memories. Admission and stopping use "
            "candidate-minus-shadow paired effects."
        ),
        "cache_policy": (
            "Provider prefix/KV cache allowed; no cross-pass local answer "
            "replay; every shadow, candidate, and no-op pass calls the API."
        ),
        "seed": frozen.SEED,
        "temperature": 0.0,
        "api_concurrency": args.concurrency,
    })
    frozen.write_json(OUT / ARM / "round_1_corrected_decision.json", {
        "arm": ARM,
        "round": 1,
        "sg_promoted": True,
        "sg_new_memories": len(r1_additions),
        "committed_memory_count": len(memories),
        "candidate_mean_f1": statistics.fmean(float(row["f1"]) for row in r1_rows),
        "non_target_context_audit": r1_context_audit,
        "global_did_vs_same_round_arm0": r1_did_all,
        "target_did_vs_same_round_arm0": r1_did_targets,
        "non_target_did_vs_same_round_arm0": r1_did_non_targets,
        "admission_method": "zero rendered-context change plus Arm0 drift audit",
    })
    frozen.write_json(
        OUT / ARM / "round_1_committed_memories.json", memories
    )

    embedder = SentenceTransformer(str(frozen.EMBED), device="cpu")
    rows = r1_rows
    sg_active = True
    decisions = []

    for round_id in (2, 3):
        previous_rows = rows
        if not sg_active:
            rows = frozen.evaluate(
                arm=ARM,
                round_id=round_id,
                label="no_op_fresh",
                memories=memories,
                qa_items=qa_items,
                configs=configs,
                embedder=embedder,
                concurrency=args.concurrency,
                query_scoped=True,
            )
            decision = {
                "arm": ARM,
                "round": round_id,
                "sg_proposed": False,
                "sg_promoted": None,
                "sg_active_next_round": False,
                "fresh_no_op_vs_previous": frozen.paired_summary(
                    previous_rows, rows, bootstrap_seed=frozen.SEED + round_id
                ),
                "committed_memory_count": len(memories),
            }
            decisions.append(decision)
            frozen.write_json(
                OUT / ARM / f"round_{round_id}_decision.json", decision
            )
            frozen.write_json(
                OUT / ARM / f"round_{round_id}_committed_memories.json", memories
            )
            continue

        additions, target_qids = frozen.sg_scoped_additions(
            arm=ARM,
            round_id=round_id,
            rows=previous_rows,
            memories=memories,
            sessions=sessions,
            locator_concurrency=args.locator_concurrency,
            extraction_concurrency=args.extraction_concurrency,
            batch_size=args.extraction_batch_size,
        )
        shadow_rows = frozen.evaluate(
            arm=ARM,
            round_id=round_id,
            label="no_change_shadow",
            memories=memories,
            qa_items=qa_items,
            configs=configs,
            embedder=embedder,
            concurrency=args.concurrency,
            query_scoped=True,
        )
        candidate_memories = list(memories) + list(additions)
        candidate_rows = frozen.evaluate(
            arm=ARM,
            round_id=round_id,
            label="candidate",
            memories=candidate_memories,
            qa_items=qa_items,
            configs=configs,
            embedder=embedder,
            concurrency=args.concurrency,
            query_scoped=True,
        )

        non_target_qids = all_qids - target_qids
        net = frozen.paired_summary(
            shadow_rows,
            candidate_rows,
            bootstrap_seed=frozen.SEED + 400 + round_id,
        )
        target_net = frozen.paired_summary(
            shadow_rows,
            candidate_rows,
            qids=target_qids,
            bootstrap_seed=frozen.SEED + 500 + round_id,
        )
        non_target_net = frozen.paired_summary(
            shadow_rows,
            candidate_rows,
            qids=non_target_qids,
            bootstrap_seed=frozen.SEED + 600 + round_id,
        )
        transitions = frozen.answer_context_transitions(
            shadow_rows, candidate_rows, target_qids
        )
        context_audit = frozen.retrieval_context_audit(
            shadow_rows, candidate_rows, non_target_qids
        )
        false_true = transitions.get("false->true", 0)
        true_false = transitions.get("true->false", 0)
        non_target_ci = non_target_net["conversation_block_bootstrap_95_ci"]
        safety_pass = bool(
            context_audit["zero_non_target_context_change"]
            or non_target_ci[1] >= 0.0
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
        stop_for_small_or_uncertain_gain = bool(
            promoted
            and (
                net["mean_delta_f1"] < 0.01
                or net_ci[0] <= 0.0 <= net_ci[1]
            )
        )
        if not promoted or stop_for_small_or_uncertain_gain:
            sg_active = False

        decision = {
            "arm": ARM,
            "round": round_id,
            "sg_proposed": bool(additions),
            "sg_new_memories": len(additions),
            "sg_target_queries": len(target_qids),
            "sg_promoted": promoted,
            "sg_active_next_round": sg_active,
            "previous_to_shadow_drift": frozen.paired_summary(
                previous_rows,
                shadow_rows,
                bootstrap_seed=frozen.SEED + 700 + round_id,
            ),
            "candidate_minus_shadow": net,
            "target_candidate_minus_shadow": target_net,
            "non_target_candidate_minus_shadow": non_target_net,
            "non_target_context_audit": context_audit,
            "non_target_safety_pass": safety_pass,
            "target_answer_in_context_transitions": transitions,
            "stop_for_small_or_uncertain_gain": stop_for_small_or_uncertain_gain,
            "candidate_memory_count": len(candidate_memories),
            "committed_memory_count": len(memories),
        }
        decisions.append(decision)
        frozen.write_json(
            OUT / ARM / f"round_{round_id}_decision.json", decision
        )
        frozen.write_json(
            OUT / ARM / f"round_{round_id}_committed_memories.json", memories
        )

    frozen.write_json(OUT / "status.json", {
        "status": "COMPLETE",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "arm": ARM,
        "mean_f1": statistics.fmean(float(row["f1"]) for row in rows),
        "memory_count": len(memories),
        "sg_active": sg_active,
        "round_decisions": decisions,
    })


if __name__ == "__main__":
    main()
