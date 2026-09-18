#!/usr/bin/env python3
"""Continue one completed EvolveMem-2.0 seed with additional SG rounds."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer

import run_evolvemem2_multiseed as full_system
import run_frozen_memory_mechanism_ablation as memory_loop
from evolvemem.benchmarks import LoCoMoAdapter
from evolvemem.multi_retriever import RetrievalConfig
from run_benchmark import _merge_samples_for_evolution


def scoped_exposure_audit(
    candidate_rows: list[dict], additions: list[dict], target_qids: set[str]
) -> dict:
    signatures = {
        (
            memory.get("content"),
            memory.get("session_id"),
            tuple(memory.get("dia_ids") or []),
        )
        for memory in additions
    }
    exposed_qids: set[str] = set()
    exposures = 0
    for row in candidate_rows:
        if row["qid"] in target_qids:
            continue
        retrieved = (
            row.get("trajectory", {})
            .get("retrieval", {})
            .get("final_retrieved", [])
        )
        for memory in retrieved:
            signature = (
                memory.get("content"),
                memory.get("session_id"),
                tuple(memory.get("dia_ids") or []),
            )
            if signature in signatures:
                exposed_qids.add(row["qid"])
                exposures += 1
    return {
        "non_target_queries": len(candidate_rows) - len(target_qids),
        "non_target_queries_exposed": len(exposed_qids),
        "non_target_scoped_memory_exposures": exposures,
        "zero_non_target_scoped_memory_exposure": exposures == 0,
        "identity": "content, session_id, and dia_ids",
    }


def rows_for_last_decision(phase_out: Path, decision: dict) -> list[dict]:
    round_id = int(decision["round"])
    if not decision.get("sg_proposed"):
        label = "no_op_fresh"
    elif decision.get("sg_promoted"):
        label = "candidate"
    else:
        label = "no_change_shadow"
    path = phase_out / "EvolveMem2" / f"round_{round_id}_{label}" / "query_results.jsonl"
    rows = memory_loop.load_jsonl(path)
    if len(rows) != 1986:
        raise RuntimeError(f"cannot resume from {path}: expected 1986 rows, got {len(rows)}")
    return rows


def latest_committed_memories(phase_out: Path, decisions: list[dict]) -> list[dict]:
    for decision in reversed(decisions):
        path = phase_out / f"round_{decision['round']}_committed_memories.json"
        if path.exists():
            return json.loads(path.read_text())
    raise RuntimeError("no committed SG memory snapshot found")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-memory-rounds", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--locator-concurrency", type=int, default=64)
    parser.add_argument("--extraction-concurrency", type=int, default=64)
    parser.add_argument("--extraction-batch-size", type=int, default=8)
    parser.add_argument(
        "--force-sg",
        action="store_true",
        help="reactivate SG after an early-stop no-op round and replace that round",
    )
    args = parser.parse_args()

    seed_root = full_system.OUT / f"seed_{args.seed}"
    phase_out = seed_root / "memory_evolution"
    status_path = phase_out / "status.json"
    config_path = seed_root / "config_evolution/native_config_loop/evolution_summary.json"
    if not status_path.exists() or not config_path.exists():
        raise RuntimeError("configuration and the initial SG run must be complete")

    status = json.loads(status_path.read_text())
    decisions = list(status["decisions"])
    superseded_decisions: list[dict] = []
    if args.force_sg:
        proposed_rounds = [
            int(item["round"]) for item in decisions if item.get("sg_proposed")
        ]
        if not proposed_rounds:
            raise RuntimeError("cannot force SG without an earlier committed SG round")
        last_sg_round = max(proposed_rounds)
        superseded_decisions = [
            item for item in decisions if int(item["round"]) > last_sg_round
        ]
        decisions = [
            item for item in decisions if int(item["round"]) <= last_sg_round
        ]
    completed_rounds = max(int(item["round"]) for item in decisions)
    if completed_rounds >= args.max_memory_rounds:
        print(f"nothing to do: already completed through R{completed_rounds}", flush=True)
        return

    config_summary = json.loads(config_path.read_text())
    allowed = set(RetrievalConfig.__dataclass_fields__)
    clean_config = {
        key: value for key, value in config_summary["final_config"].items() if key in allowed
    }
    RetrievalConfig(**clean_config)

    samples = LoCoMoAdapter().load(str(memory_loop.DATA))
    sessions, qa_items = _merge_samples_for_evolution(samples)
    config_by_qid = {memory_loop.qid_of(qa): clean_config for qa in qa_items}
    all_qids = set(config_by_qid)
    base_memories = json.loads(full_system.BASE_MEMORIES.read_text())
    memories = latest_committed_memories(phase_out, decisions)
    rows = rows_for_last_decision(phase_out, decisions[-1])
    sg_active = bool(args.force_sg or decisions[-1].get("sg_active_next_round", False))

    memory_loop.OUT = phase_out
    memory_loop.SEED = args.seed
    memory_loop.NAMESPACE = f"evolvemem2-full-system-seed-{args.seed}"
    embedder = SentenceTransformer(str(memory_loop.EMBED), device="cpu")

    manifest_path = phase_out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["maximum_sg_rounds"] = args.max_memory_rounds
    manifest["extension"] = {
        "continued_from_round": completed_rounds,
        "extended_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "reason": (
            "explicit forced SG continuation after registered early stop"
            if args.force_sg
            else "registered SG continuation"
        ),
        "forced_sg": args.force_sg,
        "superseded_decisions": superseded_decisions,
    }
    memory_loop.write_json(manifest_path, manifest)

    for round_id in range(completed_rounds + 1, args.max_memory_rounds + 1):
        previous_rows = rows
        if not sg_active:
            rows = memory_loop.evaluate(
                arm="EvolveMem2",
                round_id=round_id,
                label="no_op_fresh",
                memories=memories,
                qa_items=qa_items,
                configs=config_by_qid,
                embedder=embedder,
                concurrency=args.concurrency,
                query_scoped=True,
            )
            decision = {
                "round": round_id,
                "sg_proposed": False,
                "sg_promoted": None,
                "sg_active_next_round": False,
                "fresh_no_op_vs_previous": memory_loop.paired_summary(
                    previous_rows, rows, bootstrap_seed=args.seed + round_id
                ),
                "committed_memory_count": len(memories),
            }
            decisions.append(decision)
            memory_loop.write_json(phase_out / f"round_{round_id}_decision.json", decision)
            continue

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
        shadow_rows = memory_loop.evaluate(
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
        candidate_rows = memory_loop.evaluate(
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
            shadow_rows, candidate_rows, bootstrap_seed=args.seed + 100 + round_id
        )
        targets = memory_loop.paired_summary(
            shadow_rows,
            candidate_rows,
            qids=target_qids,
            bootstrap_seed=args.seed + 200 + round_id,
        )
        non_targets = memory_loop.paired_summary(
            shadow_rows,
            candidate_rows,
            qids=non_target_qids,
            bootstrap_seed=args.seed + 300 + round_id,
        )
        transitions = memory_loop.answer_context_transitions(
            shadow_rows, candidate_rows, target_qids
        )
        context_audit = memory_loop.retrieval_context_audit(
            shadow_rows, candidate_rows, non_target_qids
        )
        exposure_audit = scoped_exposure_audit(candidate_rows, additions, target_qids)
        false_true = transitions.get("false->true", 0)
        true_false = transitions.get("true->false", 0)
        non_target_ci = non_targets["conversation_block_bootstrap_95_ci"]
        safety_pass = bool(
            exposure_audit["zero_non_target_scoped_memory_exposure"]
            and (context_audit["zero_non_target_context_change"] or non_target_ci[1] >= 0.0)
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
        stop = bool(
            promoted
            and (
                net["mean_delta_f1"] < 0.01
                or net_ci[0] <= 0.0 <= net_ci[1]
            )
        )
        if not promoted or stop:
            sg_active = False

        decision = {
            "round": round_id,
            "sg_proposed": bool(additions),
            "sg_new_memories": len(additions),
            "sg_target_queries": len(target_qids),
            "sg_promoted": promoted,
            "sg_active_next_round": sg_active,
            "previous_to_shadow_drift": memory_loop.paired_summary(
                previous_rows, shadow_rows, bootstrap_seed=args.seed + 400 + round_id
            ),
            "candidate_minus_shadow": net,
            "target_candidate_minus_shadow": targets,
            "non_target_candidate_minus_shadow": non_targets,
            "non_target_context_audit": context_audit,
            "non_target_scoped_memory_exposure_audit": exposure_audit,
            "target_answer_in_context_transitions": transitions,
            "stop_for_small_or_uncertain_gain": stop,
            "candidate_memory_count": len(candidate_memories),
            "committed_memory_count": len(memories),
        }
        decisions.append(decision)
        memory_loop.write_json(phase_out / f"round_{round_id}_decision.json", decision)
        memory_loop.write_json(
            phase_out / f"round_{round_id}_committed_memories.json", memories
        )
        print(
            f"seed={args.seed} SG R{round_id}: shadow={net['previous_mean_f1']:.6f} "
            f"candidate={net['current_mean_f1']:.6f} "
            f"net={net['mean_delta_f1']:+.6f} promoted={promoted} stop={stop}",
            flush=True,
        )

    status.update(
        {
            "status": "COMPLETE",
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "terminal_f1": statistics.fmean(float(row["f1"]) for row in rows),
            "final_memory_count": len(memories),
            "decisions": decisions,
            "maximum_sg_rounds": args.max_memory_rounds,
        }
    )
    memory_loop.write_json(status_path, status)
    print(
        f"SG extension complete through R{args.max_memory_rounds}; "
        f"terminal_f1={status['terminal_f1']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
