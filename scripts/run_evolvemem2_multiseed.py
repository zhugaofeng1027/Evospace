#!/usr/bin/env python3
"""Run the full EvolveMem-2.0 pipeline for three independent seeds."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_frozen_memory_mechanism_ablation as memory_loop
from evolvemem.benchmarks import LoCoMoAdapter
from evolvemem.multi_retriever import RetrievalConfig
from run_benchmark import _merge_samples_for_evolution
from no_shadow_protocol import should_promote_without_shadow


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
DEFAULT_OUT = ROOT / "exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed"
OUT = DEFAULT_OUT
BASE_MEMORIES = memory_loop.MEMORIES
DEFAULT_SEEDS = (20260903, 20260904, 20260905)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def config_phase(
    seed: int,
    concurrency: int,
    *,
    model: str,
    key_file: Path,
    reasoning_effort: str | None,
    fresh_extraction: bool,
) -> tuple[Path, dict, Path]:
    seed_dir = OUT / f"seed_{seed}"
    phase_root = seed_dir / "config_evolution"
    model_slug = re.sub(r"[^a-zA-Z0-9]+", "_", model).strip("_").lower()
    run_id = (
        f"native_config_loop_{model_slug}_seed_{seed}"
        if fresh_extraction
        else "native_config_loop"
    )
    run_dir = phase_root / run_id
    summary_path = run_dir / "evolution_summary.json"
    extracted_copy = seed_dir / "stage1_extracted_memories.json"
    if summary_path.exists():
        if fresh_extraction and not extracted_copy.exists():
            extraction_cache = (
                ROOT / "evolution_cache" / "locomo" / run_id
                / "extracted_memories.json"
            )
            if not extraction_cache.exists():
                raise RuntimeError(
                    f"completed config phase lacks extracted memories: {extraction_cache}"
                )
            shutil.copy2(extraction_cache, extracted_copy)
        base_path = extracted_copy if fresh_extraction else BASE_MEMORIES
        return run_dir, json.loads(summary_path.read_text()), base_path

    command = [
        sys.executable,
        str(ROOT / "run_benchmark.py"),
        "locomo",
        "--data", str(memory_loop.DATA),
        "--initial", "weak",
        "--max-rounds", "8",
        "--max-consec-noaccept", "5",
        "--freeze-memories",
        "--answer-model", model,
        "--embed-model", str(memory_loop.EMBED),
        "--api-concurrency", str(concurrency),
        "--llm-temperature", "0",
        "--llm-seed", str(seed),
        "--key-file", str(key_file),
        "--output-root", str(phase_root),
        "--run-id", run_id,
        "--verbose",
    ]
    if not fresh_extraction:
        command.extend(["--cache", str(BASE_MEMORIES)])
    if reasoning_effort is not None:
        command.extend(["--reasoning-effort", reasoning_effort])
    if run_dir.exists():
        command.extend(["--resume", "--allow-max-rounds-extension"])
    seed_dir.mkdir(parents=True, exist_ok=True)
    with (seed_dir / "config_evolution.log").open("a") as log:
        log.write(f"\n{time.strftime('%Y-%m-%dT%H:%M:%S%z')} COMMAND: {' '.join(command)}\n")
        log.flush()
        completed = subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode != 0 or not summary_path.exists():
        raise RuntimeError(
            f"seed {seed} configuration phase failed with {completed.returncode}; "
            f"see {seed_dir / 'config_evolution.log'}"
        )
    if fresh_extraction:
        extraction_cache = (
            ROOT / "evolution_cache" / "locomo" / run_id
            / "extracted_memories.json"
        )
        if not extraction_cache.exists():
            raise RuntimeError(
                f"fresh extraction did not produce {extraction_cache}"
            )
        shutil.copy2(extraction_cache, extracted_copy)
        base_path = extracted_copy
    else:
        base_path = BASE_MEMORIES
    return run_dir, json.loads(summary_path.read_text()), base_path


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
    model: str,
    key_file: Path,
    reasoning_effort: str | None,
    use_shadow: bool = True,
    resume_from_round: int = 0,
    force_all_rounds: bool = False,
) -> dict:
    phase_out = OUT / f"seed_{seed}" / "memory_evolution"
    status_path = phase_out / "status.json"
    if (resume_from_round or force_all_rounds) and use_shadow:
        raise ValueError("Explicit continuation currently supports no-shadow runs only")
    if not 0 <= resume_from_round <= max_memory_rounds:
        raise ValueError("resume_from_round must be within the requested round budget")
    if status_path.exists():
        saved_status = json.loads(status_path.read_text())
        finished = max((d["round"] for d in saved_status.get("decisions", [])), default=0)
        if not resume_from_round or finished >= max_memory_rounds:
            return saved_status

    memory_loop.OUT = phase_out
    memory_loop.SEED = seed
    memory_loop.NAMESPACE = f"evolvemem2-full-system-seed-{seed}"
    memory_loop.MODEL = model
    memory_loop.KEY_FILE = key_file
    memory_loop.REASONING_EFFORT = reasoning_effort
    allowed = set(RetrievalConfig.__dataclass_fields__)
    clean_config = {key: value for key, value in final_config.items() if key in allowed}
    RetrievalConfig(**clean_config)
    config_by_qid = {
        memory_loop.qid_of(qa): clean_config for qa in qa_items
    }
    all_qids = set(config_by_qid)
    memories = list(base_memories)

    if resume_from_round:
        baseline_rows = memory_loop.load_jsonl(
            phase_out / "EvolveMem2/round_0_frozen_config_baseline/query_results.jsonl"
        )
        decisions = [json.loads((phase_out / f"round_{r}_decision.json").read_text())
                     for r in range(1, resume_from_round + 1)]
        memories = json.loads((phase_out / f"round_{resume_from_round}_committed_memories.json").read_text())
        promoted_round = max((d["round"] for d in decisions if d.get("sg_promoted")), default=0)
        rows = (memory_loop.load_jsonl(
            phase_out / "EvolveMem2" / f"round_{promoted_round}_candidate/query_results.jsonl"
        ) if promoted_round else baseline_rows)
        for name, loaded in (("baseline", baseline_rows), ("committed", rows)):
            if len(loaded) != len(qa_items) or {str(r["qid"]) for r in loaded} != all_qids:
                raise RuntimeError(f"Invalid {name} checkpoint: query set mismatch")
    else:
        baseline_rows = memory_loop.evaluate(
            arm="EvolveMem2",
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
                    exposed_qids.add(str(row["qid"]))
                    exposures += 1
        return {
            "non_target_queries": len(candidate_rows) - len(target_qids),
            "non_target_queries_exposed": len(exposed_qids),
            "non_target_scoped_memory_exposures": exposures,
            "zero_non_target_scoped_memory_exposure": exposures == 0,
            "identity": "content, session_id, and dia_ids",
        }

    write_json(phase_out / "manifest.json", {
        "experiment": "EvolveMem-2.0 memory phase",
        "seed": seed,
        "configuration_phase_best_round": config_summary["best_round"],
        "configuration_phase_best_f1": config_summary["best_primary"],
        "frozen_config": clean_config,
        "base_memory_count": len(base_memories),
        "maximum_sg_rounds": max_memory_rounds,
        "comparison_protocol": (
            "same-round-no-change-shadow"
            if use_shadow else "direct-candidate-minus-previous-committed"
        ),
        "admission": (
            "candidate-minus-same-round-no-change-shadow paired effect; "
            "target answer-in-context false-to-true exceeds true-to-false; "
            "non-target content/provenance context audit"
            if use_shadow else
            "candidate-minus-previous-committed paired effect; target "
            "answer-in-context false-to-true exceeds true-to-false; "
            "non-target content/provenance context audit"
        ),
        "stop_rule": ("disabled for explicitly requested continuation; admission unchanged"
                      if force_all_rounds else
                      "net gain < +0.01 or block-bootstrap 95% CI contains zero"),
        "resume_from_round": resume_from_round,
        "force_all_rounds": force_all_rounds,
        "cache_policy": (
            "provider prefix/KV cache allowed; no cross-pass local answer replay; "
            + ("every baseline, shadow, candidate, and no-op pass calls the API"
               if use_shadow else
               "baseline and candidate passes call the API; no shadow or no-op pass")
        ),
    })

    for round_id in range(resume_from_round + 1, max_memory_rounds + 1):
        previous_rows = rows
        if not sg_active:
            if not use_shadow:
                break
            rows = memory_loop.evaluate(
                arm="EvolveMem2",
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
                "fresh_no_op_vs_previous": memory_loop.paired_summary(
                    previous_rows, rows, bootstrap_seed=seed + round_id
                ),
                "committed_memory_count": len(memories),
            }
            decisions.append(decision)
            write_json(phase_out / f"round_{round_id}_decision.json", decision)
            continue

        additions, target_qids = memory_loop.sg_scoped_additions(
            arm="EvolveMem2",
            round_id=round_id,
            rows=previous_rows,
            memories=memories,
            sessions=sessions,
            locator_concurrency=locator_concurrency,
            extraction_concurrency=extraction_concurrency,
            batch_size=extraction_batch_size,
        )
        if not use_shadow:
            candidate_memories = memories + additions
            candidate_rows = memory_loop.evaluate(
                arm="EvolveMem2",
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
            net = memory_loop.paired_summary(
                previous_rows,
                candidate_rows,
                bootstrap_seed=seed + 100 + round_id,
            )
            targets = memory_loop.paired_summary(
                previous_rows,
                candidate_rows,
                qids=target_qids,
                bootstrap_seed=seed + 200 + round_id,
            )
            non_targets = memory_loop.paired_summary(
                previous_rows,
                candidate_rows,
                qids=non_target_qids,
                bootstrap_seed=seed + 300 + round_id,
            )
            transitions = memory_loop.answer_context_transitions(
                previous_rows, candidate_rows, target_qids
            )
            context_audit = memory_loop.retrieval_context_audit(
                previous_rows, candidate_rows, non_target_qids
            )
            exposure_audit = scoped_exposure_audit(
                candidate_rows, additions, target_qids
            )
            promoted = should_promote_without_shadow(
                additions_count=len(additions),
                mean_delta_f1=net["mean_delta_f1"],
                false_to_true=transitions.get("false->true", 0),
                true_to_false=transitions.get("true->false", 0),
                safety_pass=bool(
                    exposure_audit["zero_non_target_scoped_memory_exposure"]
                ),
            )
            if promoted:
                memories = candidate_memories
                rows = candidate_rows
            else:
                rows = previous_rows
            net_ci = net["conversation_block_bootstrap_95_ci"]
            stop = bool(
                promoted
                and (
                    net["mean_delta_f1"] < 0.01
                    or net_ci[0] <= 0.0 <= net_ci[1]
                )
            )
            if not promoted or stop:
                sg_active = force_all_rounds
            decision = {
                "round": round_id,
                "comparison_protocol": "direct-candidate-minus-previous-committed",
                "sg_proposed": bool(additions),
                "sg_new_memories": len(additions),
                "sg_target_queries": len(target_qids),
                "sg_promoted": promoted,
                "sg_active_next_round": sg_active,
                "candidate_minus_previous": net,
                "target_candidate_minus_previous": targets,
                "non_target_candidate_minus_previous": non_targets,
                "non_target_context_audit": context_audit,
                "non_target_scoped_memory_exposure_audit": exposure_audit,
                "target_answer_in_context_transitions": transitions,
                "stop_for_small_or_uncertain_gain": stop,
                "early_stop_overridden": force_all_rounds and (not promoted or stop),
                "candidate_memory_count": len(candidate_memories),
                "committed_memory_count": len(memories),
            }
            decisions.append(decision)
            write_json(phase_out / f"round_{round_id}_decision.json", decision)
            write_json(
                phase_out / f"round_{round_id}_committed_memories.json", memories
            )
            print(
                f"seed={seed} SG R{round_id}: previous="
                f"{net['previous_mean_f1']:.6f} candidate="
                f"{net['current_mean_f1']:.6f} "
                f"net={net['mean_delta_f1']:+.6f} promoted={promoted} stop={stop}",
                flush=True,
            )
            if not sg_active:
                break
            continue
        shadow_rows = memory_loop.evaluate(
            arm="EvolveMem2",
            round_id=round_id,
            label="no_change_shadow",
            memories=memories,
            qa_items=qa_items,
            configs=config_by_qid,
            embedder=embedder,
            concurrency=concurrency,
            query_scoped=bool(len(memories) > len(base_memories)),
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
            concurrency=concurrency,
            query_scoped=True,
        )

        non_target_qids = all_qids - target_qids
        net = memory_loop.paired_summary(
            shadow_rows, candidate_rows, bootstrap_seed=seed + 100 + round_id
        )
        targets = memory_loop.paired_summary(
            shadow_rows,
            candidate_rows,
            qids=target_qids,
            bootstrap_seed=seed + 200 + round_id,
        )
        non_targets = memory_loop.paired_summary(
            shadow_rows,
            candidate_rows,
            qids=non_target_qids,
            bootstrap_seed=seed + 300 + round_id,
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
        safety_pass = bool(
            exposure_audit["zero_non_target_scoped_memory_exposure"]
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
                previous_rows, shadow_rows, bootstrap_seed=seed + 400 + round_id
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
        write_json(phase_out / f"round_{round_id}_decision.json", decision)
        write_json(
            phase_out / f"round_{round_id}_committed_memories.json", memories
        )

    status = {
        "status": "COMPLETE",
        "seed": seed,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config_best_round": config_summary["best_round"],
        "config_best_f1": config_summary["best_primary"],
        "memory_baseline_f1": statistics.fmean(
            float(row["f1"]) for row in baseline_rows
        ),
        "terminal_f1": statistics.fmean(float(row["f1"]) for row in rows),
        "final_memory_count": len(memories),
        "decisions": decisions,
    }
    write_json(status_path, status)
    return status


def main() -> None:
    global OUT, BASE_MEMORIES
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS)
    )
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--locator-concurrency", type=int, default=64)
    parser.add_argument("--extraction-concurrency", type=int, default=64)
    parser.add_argument("--extraction-batch-size", type=int, default=8)
    parser.add_argument("--memory-rounds", type=int, default=3)
    parser.add_argument(
        "--no-shadow",
        action="store_true",
        help="compare each SG candidate directly with the previous committed pass",
    )
    parser.add_argument("--model", default="qwen3.6-flash")
    parser.add_argument("--key-file", type=Path, default=ROOT / "openai_key.yaml")
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--base-memories",
        type=Path,
        default=None,
        help="reuse this frozen Stage 1 memory file instead of extracting again",
    )
    parser.add_argument(
        "--fresh-extraction",
        action="store_true",
        help="run Stage 1 memory extraction with the selected model before evolution",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    OUT = args.output_dir.expanduser().resolve()
    if args.base_memories is not None:
        if args.fresh_extraction:
            raise ValueError("--base-memories and --fresh-extraction are mutually exclusive")
        BASE_MEMORIES = args.base_memories.expanduser().resolve()
        if not BASE_MEMORIES.exists():
            raise FileNotFoundError(BASE_MEMORIES)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("provide one or more unique seeds")

    manifest = {
        "experiment": "EvolveMem-2.0 full-system experiment",
        "date": time.strftime("%Y-%m-%d"),
        "planned_seeds": seeds,
        "active_batch_seeds": seeds,
        "configuration_phase": (
            ("fresh Stage 1 memory extraction; " if args.fresh_extraction else "")
            + "weak initial baseline; R0-R7 native global configuration evolution; "
            "memories frozen during retrieval evolution; native coverage disabled"
        ),
        "memory_phase": (
            "freeze each seed's final incumbent; SG-scoped only; same-round "
            + (
                f"no-change shadow admission; maximum {args.memory_rounds} rounds"
                if not args.no_shadow else
                f"direct candidate-vs-previous admission; no shadow; maximum "
                f"{args.memory_rounds} rounds"
            )
        ),
        "shadow_passes": not args.no_shadow,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "temperature": 0.0,
        "api_concurrency": args.concurrency,
        "cache_policy": (
            "provider prefix/KV cache allowed; no cross-pass local answer replay"
        ),
        "base_memories": (
            None if args.fresh_extraction else str(BASE_MEMORIES)
        ),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "manifest.json", manifest)
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    samples = LoCoMoAdapter().load(str(memory_loop.DATA))
    sessions, qa_items = _merge_samples_for_evolution(samples)
    if len(qa_items) != 1986:
        raise ValueError("full-LoCoMo QA inputs changed")

    statuses = []
    for seed in seeds:
        print(f"seed={seed}: starting configuration phase", flush=True)
        _, config_summary, base_memories_path = config_phase(
            seed,
            args.concurrency,
            model=args.model,
            key_file=args.key_file,
            reasoning_effort=args.reasoning_effort,
            fresh_extraction=args.fresh_extraction,
        )
        print(
            f"seed={seed}: configuration phase complete; "
            f"best_round={config_summary['best_round']} "
            f"best_f1={config_summary['best_primary']:.6f}",
            flush=True,
        )
        embedder = SentenceTransformer(str(memory_loop.EMBED), device="cpu")
        base_memories = json.loads(base_memories_path.read_text())
        if not base_memories:
            raise ValueError(f"empty Stage 1 memory file: {base_memories_path}")
        status = memory_phase(
            seed=seed,
            final_config=config_summary["final_config"],
            config_summary=config_summary,
            qa_items=qa_items,
            sessions=sessions,
            base_memories=base_memories,
            embedder=embedder,
            concurrency=args.concurrency,
            locator_concurrency=args.locator_concurrency,
            extraction_concurrency=args.extraction_concurrency,
            extraction_batch_size=args.extraction_batch_size,
            max_memory_rounds=args.memory_rounds,
            model=args.model,
            key_file=args.key_file,
            reasoning_effort=args.reasoning_effort,
            use_shadow=not args.no_shadow,
        )
        statuses.append(status)
        print(
            f"seed={seed}: terminal_f1={status['terminal_f1']:.6f}", flush=True
        )

    completed_statuses = []
    for seed in seeds:
        seed_status = OUT / f"seed_{seed}" / "memory_evolution" / "status.json"
        if seed_status.exists():
            completed_statuses.append(json.loads(seed_status.read_text()))
    terminal = [float(status["terminal_f1"]) for status in completed_statuses]
    write_json(OUT / "status.json", {
        "status": "COMPLETE",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "planned_seeds": seeds,
        "completed_seeds": [status["seed"] for status in completed_statuses],
        "seeds": completed_statuses,
        "terminal_mean": statistics.fmean(terminal),
        "terminal_std": statistics.stdev(terminal) if len(terminal) > 1 else 0.0,
    })


if __name__ == "__main__":
    main()
