"""Two-stage EvoSpace pipeline. Only memory edits are enabled in stage two."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from . import repair
from .admission import should_promote
from .api_cache import APICacheTracker, make_tracked_llm_call
from .evolution import EvolutionConfig, EvolutionEngine, weak_initial_config
from .multi_retriever import RetrievalConfig
from .repair import RepairRun, write_json


def config_phase(
    *,
    output: Path,
    adapter,
    sessions,
    qa_items,
    memories,
    embedder,
    provider: dict,
    seed: int,
    concurrency: int,
    patience: int,
) -> dict:
    """Evolve retrieval and prompts on the full QA pool, keeping memory fixed."""
    summary_path = output / "evolution_summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    tracker = APICacheTracker(
        ledger_path=output / "api_calls.jsonl", summary_path=output / "api_cache_summary.json"
    )
    tracker.load_existing_ledger()
    llm = make_tracked_llm_call(dict(provider, seed=seed, temperature=0.0), tracker)
    cfg = EvolutionConfig(
        max_rounds=8,
        convergence_threshold=0.005,
        initial_retrieval_config=weak_initial_config(),
        lock_answer_model=True,
        max_consec_noaccept=patience,
        maturation_round=5
        if adapter.name == "locomo" and provider["model"].lower().split("/")[-1].startswith("gpt")
        else None,
        results_dir=str(output),
        cache_dir=str(output / "cache"),
        api_concurrency=concurrency,
        run_id=f"{adapter.name}_{seed}",
        resume_run=(output / "run_manifest.json").exists(),
    )
    engine = EvolutionEngine(
        llm_call=llm, embedder=embedder, config=cfg, adapter=adapter, llm_call_factory=lambda _: llm
    )
    result = engine.evolve(
        sessions=sessions, qa_pairs=qa_items, initial_memories=[dict(m) for m in memories]
    )
    tracker.write_summary()
    summary = {
        "best_round": result.best_round,
        "best_primary": result.best_f1,
        "final_config": result.final_config,
        "rounds": [
            {
                "round": r.round_id,
                "primary": r.f1,
                "config": r.evaluated_config,
                "metrics": r.all_metrics,
            }
            for r in result.rounds
        ],
    }
    write_json(summary_path, summary)
    return summary


def memory_phase(
    *,
    seed: int,
    final_config: dict,
    config_summary: dict,
    qa_items: list[dict],
    sessions: list[tuple],
    base_memories: list[dict],
    embedder,
    concurrency: int,
    locator_concurrency: int,
    extraction_concurrency: int,
    extraction_batch_size: int,
    max_memory_rounds: int,
    run: RepairRun,
    use_shadow: bool = True,
) -> dict:
    phase_out = run.output
    status_path = phase_out / "status.json"
    if status_path.exists():
        return json.loads(status_path.read_text())
    allowed = set(RetrievalConfig.__dataclass_fields__)
    clean_config = {key: value for key, value in final_config.items() if key in allowed}
    RetrievalConfig(**clean_config)
    config_by_qid = {repair.qid_of(qa): clean_config for qa in qa_items}
    all_qids = set(config_by_qid)
    memories = list(base_memories)

    baseline_rows = run.evaluate(
        arm="EvoSpace",
        round_id=0,
        label="frozen_config_baseline",
        memories=memories,
        qa_items=qa_items,
        configs=config_by_qid,
        embedder=embedder,
        concurrency=concurrency,
        query_scoped=False,
    )
    rows = baseline_rows
    decisions = []
    sg_active = True

    def scoped_exposure_audit(
        candidate_rows: list[dict],
        additions: list[dict],
        target_qids: set[str],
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
            if str(row["qid"]) in target_qids:
                continue
            retrieved = row.get("trajectory", {}).get("retrieval", {}).get("final_retrieved", [])
            for memory in retrieved:
                signature = (
                    memory.get("content"),
                    memory.get("session_id"),
                    tuple(memory.get("dia_ids") or []),
                )
                if signature in signatures:
                    exposed_qids.add(str(row["qid"]))
                    exposures += 1
        return {
            "non_target_queries": len(candidate_rows) - len(target_qids),
            "non_target_queries_exposed": len(exposed_qids),
            "non_target_scoped_memory_exposures": exposures,
            "zero_non_target_scoped_memory_exposure": exposures == 0,
            "identity": "content, session_id, and dia_ids",
        }

    write_json(
        phase_out / "manifest.json",
        {
            "experiment": "EvoSpace memory phase",
            "seed": seed,
            "configuration_phase_best_round": config_summary["best_round"],
            "configuration_phase_best_score": config_summary["best_primary"],
            "frozen_config": clean_config,
            "base_memory_count": len(base_memories),
            "maximum_sg_rounds": max_memory_rounds,
            "comparison_protocol": (
                "same-round-no-change-shadow"
                if use_shadow
                else "direct-candidate-minus-previous-committed"
            ),
            "admission": (
                "candidate-minus-same-round-no-change-shadow paired effect; "
                "target answer-in-context false-to-true exceeds true-to-false; "
                "non-target content/provenance context audit"
                if use_shadow
                else "candidate-minus-previous-committed paired effect; target "
                "answer-in-context false-to-true exceeds true-to-false; "
                "non-target content/provenance context audit"
            ),
            "stop_rule": "net gain < +0.01 or block-bootstrap 95% CI contains zero",
            "cache_policy": (
                "provider prefix/KV cache allowed; no cross-pass local answer replay; "
                + (
                    "every baseline, shadow, candidate, and no-op pass calls the API"
                    if use_shadow
                    else "baseline and candidate passes call the API; no shadow or no-op pass"
                )
            ),
        },
    )

    for round_id in range(1, max_memory_rounds + 1):
        previous_rows = rows
        if not sg_active:
            if not use_shadow:
                break
            rows = run.evaluate(
                arm="EvoSpace",
                round_id=round_id,
                label="no_op_fresh",
                memories=memories,
                qa_items=qa_items,
                configs=config_by_qid,
                embedder=embedder,
                concurrency=concurrency,
                query_scoped=True,
            )
            decision = {
                "round": round_id,
                "sg_proposed": False,
                "sg_promoted": None,
                "fresh_no_op_vs_previous": repair.paired_summary(
                    previous_rows, rows, bootstrap_seed=seed + round_id
                ),
                "committed_memory_count": len(memories),
            }
            decisions.append(decision)
            write_json(phase_out / f"round_{round_id}_decision.json", decision)
            continue

        additions, target_qids = run.sg_scoped_additions(
            arm="EvoSpace",
            round_id=round_id,
            rows=previous_rows,
            memories=memories,
            sessions=sessions,
            locator_concurrency=locator_concurrency,
            extraction_concurrency=extraction_concurrency,
            batch_size=extraction_batch_size,
        )
        if use_shadow:
            shadow_rows = run.evaluate(
                arm="EvoSpace",
                round_id=round_id,
                label="no_change_shadow",
                memories=memories,
                qa_items=qa_items,
                configs=config_by_qid,
                embedder=embedder,
                concurrency=concurrency,
                query_scoped=bool(len(memories) > len(base_memories)),
            )
        else:
            shadow_rows = previous_rows
        candidate_memories = memories + additions
        candidate_rows = run.evaluate(
            arm="EvoSpace",
            round_id=round_id,
            label="candidate",
            memories=candidate_memories,
            qa_items=qa_items,
            configs=config_by_qid,
            embedder=embedder,
            concurrency=concurrency,
            query_scoped=True,
        )

        non_target_qids = all_qids - target_qids
        net = repair.paired_summary(
            shadow_rows, candidate_rows, bootstrap_seed=seed + 100 + round_id
        )
        targets = repair.paired_summary(
            shadow_rows,
            candidate_rows,
            qids=target_qids,
            bootstrap_seed=seed + 200 + round_id,
        )
        non_targets = repair.paired_summary(
            shadow_rows,
            candidate_rows,
            qids=non_target_qids,
            bootstrap_seed=seed + 300 + round_id,
        )
        transitions = repair.answer_context_transitions(shadow_rows, candidate_rows, target_qids)
        context_audit = repair.retrieval_context_audit(shadow_rows, candidate_rows, non_target_qids)
        exposure_audit = scoped_exposure_audit(candidate_rows, additions, target_qids)
        false_true = transitions.get("false->true", 0)
        true_false = transitions.get("true->false", 0)
        safety_pass = bool(exposure_audit["zero_non_target_scoped_memory_exposure"])
        promoted = should_promote(
            additions_count=len(additions),
            mean_delta_f1=net["mean_delta_f1"],
            false_to_true=false_true,
            true_to_false=true_false,
            safety_pass=safety_pass,
        )
        if promoted:
            memories = candidate_memories
            rows = candidate_rows
        else:
            rows = shadow_rows

        net_ci = net["conversation_block_bootstrap_95_ci"]
        stop = bool(promoted and (net["mean_delta_f1"] < 0.01 or net_ci[0] <= 0.0 <= net_ci[1]))
        if not promoted or stop:
            sg_active = False
        reference = "shadow" if use_shadow else "previous"
        decision = {
            "round": round_id,
            "sg_proposed": bool(additions),
            "sg_new_memories": len(additions),
            "sg_target_queries": len(target_qids),
            "sg_promoted": promoted,
            "sg_active_next_round": sg_active,
            "comparison": reference,
            f"candidate_minus_{reference}": net,
            f"target_candidate_minus_{reference}": targets,
            f"non_target_candidate_minus_{reference}": non_targets,
            "non_target_context_audit": context_audit,
            "non_target_scoped_memory_exposure_audit": exposure_audit,
            "target_answer_in_context_transitions": transitions,
            "stop_for_small_or_uncertain_gain": stop,
            "candidate_memory_count": len(candidate_memories),
            "committed_memory_count": len(memories),
        }
        decisions.append(decision)
        write_json(phase_out / f"round_{round_id}_decision.json", decision)
        write_json(phase_out / f"round_{round_id}_committed_memories.json", memories)

    status = {
        "status": "COMPLETE",
        "seed": seed,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config_best_round": config_summary["best_round"],
        "config_best_score": config_summary["best_primary"],
        "memory_baseline_score": statistics.fmean(float(row["f1"]) for row in baseline_rows),
        "terminal_score": statistics.fmean(float(row["f1"]) for row in rows),
        "final_memory_count": len(memories),
        "decisions": decisions,
    }
    write_json(status_path, status)
    return status
