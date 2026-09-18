#!/usr/bin/env python3
"""Finish an interrupted SG run with direct candidate-vs-previous admission.

This continuation intentionally does not run a same-round no-change shadow.
It reuses the completed baseline/R1/R2 artifacts and only evaluates the
pending candidate pass, so an interrupted run is not silently duplicated.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer

ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_frozen_memory_mechanism_ablation as memory_loop
from evolvemem.benchmarks import LoCoMoAdapter
from evolvemem.multi_retriever import RetrievalConfig
from no_shadow_protocol import should_promote_without_shadow
from run_benchmark import _merge_samples_for_evolution


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def exposure_audit(candidate_rows: list[dict], additions: list[dict], target_qids: set[str]) -> dict:
    signatures = {
        (m.get("content"), m.get("session_id"), tuple(m.get("dia_ids") or []))
        for m in additions
    }
    exposed = 0
    exposed_qids: set[str] = set()
    for row in candidate_rows:
        if str(row["qid"]) in target_qids:
            continue
        retrieved = (row.get("trajectory") or {}).get("retrieval", {}).get(
            "final_retrieved", []
        )
        for memory in retrieved:
            signature = (
                memory.get("content"),
                memory.get("session_id"),
                tuple(memory.get("dia_ids") or []),
            )
            if signature in signatures:
                exposed += 1
                exposed_qids.add(str(row["qid"]))
    return {
        "non_target_queries": len(candidate_rows) - len(target_qids),
        "non_target_queries_exposed": len(exposed_qids),
        "non_target_scoped_memory_exposures": exposed,
        "zero_non_target_scoped_memory_exposure": exposed == 0,
        "identity": "content, session_id, and dia_ids",
    }


def direct_summary(previous: list[dict], current: list[dict], *, seed: int) -> dict:
    return memory_loop.paired_summary(previous, current, bootstrap_seed=seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "exp/gpt51/locomo_ours_seed_20260915",
    )
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument("--model", default="gpt-5.1")
    parser.add_argument("--key-file", type=Path, default=ROOT / "gpt_key.yaml")
    parser.add_argument(
        "--base-memories",
        type=Path,
        default=ROOT / "data/Users/zhugaofeng/project/EvolveMemory-cluster/data/extracted_memories.json",
    )
    parser.add_argument("--round", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args()

    out = args.output_dir.expanduser().resolve()
    seed_root = out / f"seed_{args.seed}"
    phase_root = seed_root / "memory_evolution"
    source_root = phase_root / "EvolveMem2"
    protocol_root = phase_root / "no_shadow"
    round_id = args.round
    config_path = seed_root / "config_evolution/native_config_loop/evolution_summary.json"
    previous_mem_path = phase_root / f"round_{round_id - 1}_committed_memories.json"
    previous_rows_path = source_root / f"round_{round_id - 1}_candidate/query_results.jsonl"
    additions_path = source_root / f"round_{round_id}_sg_scoped/new_memories.json"
    targets_path = source_root / f"round_{round_id}_sg_scoped/targets.jsonl"
    required = [config_path, previous_mem_path, previous_rows_path, additions_path, targets_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("missing continuation artifact(s): " + ", ".join(missing))

    config_summary = read_json(config_path)
    allowed = set(RetrievalConfig.__dataclass_fields__)
    final_config = {
        key: value for key, value in config_summary["final_config"].items() if key in allowed
    }
    RetrievalConfig(**final_config)
    previous_memories = read_json(previous_mem_path)
    previous_rows = load_jsonl(previous_rows_path)
    additions = read_json(additions_path)
    target_rows = load_jsonl(targets_path)
    target_qids = {str(row["qid"]) for row in target_rows}
    if len(previous_rows) != 1986:
        raise RuntimeError(f"expected 1986 previous rows, got {len(previous_rows)}")

    samples = LoCoMoAdapter().load(str(ROOT / "data/locomo10.json"))
    sessions, qa_items = _merge_samples_for_evolution(samples)
    configs = {memory_loop.qid_of(qa): final_config for qa in qa_items}

    memory_loop.DATA = ROOT / "data/locomo10.json"
    memory_loop.OUT = protocol_root
    memory_loop.SEED = args.seed
    memory_loop.NAMESPACE = f"evolvemem2-no-shadow-seed-{args.seed}"
    memory_loop.MODEL = args.model
    memory_loop.KEY_FILE = args.key_file.expanduser().resolve()
    memory_loop.REASONING_EFFORT = None
    embedder = SentenceTransformer(str(ROOT / "model/embedding"), device="cpu")

    candidate_memories = previous_memories + additions
    candidate_rows = memory_loop.evaluate(
        arm="Ours_no_shadow",
        round_id=round_id,
        label="candidate",
        memories=candidate_memories,
        qa_items=qa_items,
        configs=configs,
        embedder=embedder,
        concurrency=args.concurrency,
        query_scoped=True,
    )
    all_qids = {str(qa["meta"]["qid"]) for qa in qa_items}
    non_target_qids = all_qids - target_qids
    net = direct_summary(previous_rows, candidate_rows, seed=args.seed + 100 + round_id)
    targets = memory_loop.paired_summary(
        previous_rows,
        candidate_rows,
        qids=target_qids,
        bootstrap_seed=args.seed + 200 + round_id,
    )
    non_targets = memory_loop.paired_summary(
        previous_rows,
        candidate_rows,
        qids=non_target_qids,
        bootstrap_seed=args.seed + 300 + round_id,
    )
    transitions = memory_loop.answer_context_transitions(
        previous_rows, candidate_rows, target_qids
    )
    context_audit = memory_loop.retrieval_context_audit(
        previous_rows, candidate_rows, non_target_qids
    )
    exposure = exposure_audit(candidate_rows, additions, target_qids)
    promoted = should_promote_without_shadow(
        additions_count=len(additions),
        mean_delta_f1=net["mean_delta_f1"],
        false_to_true=transitions.get("false->true", 0),
        true_to_false=transitions.get("true->false", 0),
        safety_pass=bool(exposure["zero_non_target_scoped_memory_exposure"]),
    )
    stop = bool(
        promoted
        and (
            net["mean_delta_f1"] < 0.01
            or net["conversation_block_bootstrap_95_ci"][0]
            <= 0.0
            <= net["conversation_block_bootstrap_95_ci"][1]
        )
    )
    committed = candidate_memories if promoted else previous_memories
    terminal_rows = candidate_rows if promoted else previous_rows

    # Reanalyse completed R1/R2 without issuing new API calls.
    baseline_rows = load_jsonl(source_root / "round_0_frozen_config_baseline/query_results.jsonl")
    r1_rows = load_jsonl(source_root / "round_1_candidate/query_results.jsonl")
    r2_rows = previous_rows
    direct_reanalysis = {
        "comparison_protocol": "direct-candidate-minus-previous-committed",
        "rounds": [
            {"round": 1, "summary": direct_summary(baseline_rows, r1_rows, seed=args.seed + 101)},
            {"round": 2, "summary": direct_summary(r1_rows, r2_rows, seed=args.seed + 102)},
        ],
    }
    write_json(protocol_root / "direct_reanalysis.json", direct_reanalysis)
    decision = {
        "round": round_id,
        "comparison_protocol": "direct-candidate-minus-previous-committed",
        "shadow_pass": False,
        "sg_proposed": bool(additions),
        "sg_new_memories": len(additions),
        "sg_target_queries": len(target_qids),
        "sg_promoted": promoted,
        "sg_active_next_round": bool(promoted and not stop),
        "candidate_minus_previous": net,
        "target_candidate_minus_previous": targets,
        "non_target_candidate_minus_previous": non_targets,
        "non_target_context_audit": context_audit,
        "non_target_scoped_memory_exposure_audit": exposure,
        "target_answer_in_context_transitions": transitions,
        "stop_for_small_or_uncertain_gain": stop,
        "candidate_memory_count": len(candidate_memories),
        "committed_memory_count": len(committed),
    }
    write_json(protocol_root / f"round_{round_id}_decision.json", decision)
    write_json(protocol_root / f"round_{round_id}_committed_memories.json", committed)
    status = {
        "status": "COMPLETE",
        "dataset": "LoCoMo10",
        "experiment": "EvolveMem + SG (no shadow)",
        "seed": args.seed,
        "model": args.model,
        "comparison_protocol": "direct-candidate-minus-previous-committed",
        "baseline_f1": statistics.fmean(float(row["f1"]) for row in baseline_rows),
        "terminal_f1": statistics.fmean(float(row["f1"]) for row in terminal_rows),
        "final_memory_count": len(committed),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "round_1_direct": direct_reanalysis["rounds"][0]["summary"],
        "round_2_direct": direct_reanalysis["rounds"][1]["summary"],
        "round_3": decision,
    }
    write_json(protocol_root / "status.json", status)
    print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
