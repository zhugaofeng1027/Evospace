#!/usr/bin/env python3
"""Full-LoCoMo Table-7 evolution-order ablation.

This runner intentionally keeps the two factors separate:

* ``m_only``: weak retrieval configuration is frozen; R1--R7 each run the
  self-guided (SG) memory proposal/guard.
* ``naive_alternating``: R0 is the weak baseline, then odd rounds update the
  retrieval configuration and even rounds run the SG memory proposal/guard.

The existing EvolveMem-2 runner first evolves theta and only then runs a short
SG phase.  That is a different protocol and is therefore not reused here.

The code is deliberately resumable at round boundaries.  The answer/model
passes are always fresh API calls (provider-side prompt caching may still be
used by the API wrapper); no prior answer file is silently replayed as a new
evaluation.  Every committed round has a memory snapshot, query rows, hashes,
and a decision record.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sentence_transformers import SentenceTransformer

import run_frozen_memory_mechanism_ablation as memory_loop
from evolvemem.api_cache import APICacheTracker, make_tracked_llm_call
from evolvemem.benchmarks import LoCoMoAdapter
from evolvemem.diagnosis import MemoryDiagnostics, QAResult
from evolvemem.evolution import weak_initial_config
from evolvemem.multi_retriever import RetrievalConfig
from run_benchmark import _load_key_config, _merge_samples_for_evolution


DATA = ROOT / "data/locomo10.json"
BASE_MEMORIES = ROOT / "data/Users/zhugaofeng/project/EvolveMemory-cluster/data/extracted_memories.json"
EMBED = ROOT / "model/embedding"
DEFAULT_OUT = ROOT / "experiments/table7_locomo_order_ablation"
DEFAULT_MODEL = "qwen3.6-flash"
DEFAULT_SEED = 20260916
ROUNDS = 8  # R0..R7
THETA_THRESHOLD = 0.003


def _json_default(value: Any) -> str:
    return str(value)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=_json_default) + "\n"
    )
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n" for row in rows)
    )
    os.replace(temporary, path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def value_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=_json_default)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def qid_of(qa: dict[str, Any]) -> str:
    return str((qa.get("meta") or {}).get("qid") or "")


def sample_id_of(row: dict[str, Any]) -> str:
    trajectory = row.get("trajectory") or {}
    inputs = trajectory.get("input") or {}
    return str(inputs.get("sample_id") or row.get("sample_id") or "")


def rows_score(rows: list[dict[str, Any]]) -> float:
    return statistics.fmean(float(row.get("f1") or 0.0) for row in rows) if rows else 0.0


def row_to_qaresult(row: dict[str, Any]) -> QAResult:
    trajectory = row.get("trajectory") or {}
    retrieval = trajectory.get("retrieval") or {}
    retrieved = retrieval.get("final_retrieved") or []
    return QAResult(
        question=str(row.get("question") or ""),
        prediction=str(row.get("prediction") or ""),
        reference=str(row.get("reference") or ""),
        f1=float(row.get("f1") or 0.0),
        category=int(row.get("category") or 0),
        retrieved_count=len(retrieved),
        qid=str(row.get("qid") or ""),
        qtype=str(row.get("qtype") or ""),
        metrics=dict(row.get("metrics") or {}),
        subcategory=tuple(row.get("subcategory") or ()),
        retrieved_sources=[str(item.get("source") or "") for item in retrieved],
        retrieved_memory_ids=[str(item.get("memory_id") or "") for item in retrieved],
        retrieved_ids_sha256=str(row.get("retrieved_ids_sha256") or ""),
        context_sha256=str(row.get("context_sha256") or ""),
        trajectory=trajectory,
    )


def normalize_memory_ids(memories: list[dict[str, Any]], arm: str, round_id: int) -> list[dict[str, Any]]:
    """Assign deterministic IDs without changing retrieval-visible content."""
    result = []
    for index, value in enumerate(memories):
        memory = dict(value)
        if not memory.get("memory_id"):
            token = value_hash({
                "arm": arm,
                "round": round_id,
                "index": index,
                "content": memory.get("content"),
                "session_id": memory.get("session_id"),
                "dia_ids": memory.get("dia_ids") or [],
                "target_qids": memory.get("target_qids") or [],
            })[:20]
            memory["memory_id"] = f"{arm}-r{round_id}-{token}"
        result.append(memory)
    return result


def scoped_exposure_audit(
    candidate_rows: list[dict[str, Any]],
    additions: list[dict[str, Any]],
    target_qids: set[str],
) -> dict[str, Any]:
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
        qid = str(row.get("qid") or "")
        if qid in target_qids:
            continue
        retrieved = ((row.get("trajectory") or {}).get("retrieval") or {}).get(
            "final_retrieved", []
        )
        for memory in retrieved:
            signature = (
                memory.get("content"),
                memory.get("session_id"),
                tuple(memory.get("dia_ids") or []),
            )
            if signature in signatures:
                exposed_qids.add(qid)
                exposures += 1
    return {
        "non_target_queries": len(candidate_rows) - len(target_qids),
        "non_target_queries_exposed": len(exposed_qids),
        "non_target_scoped_memory_exposures": exposures,
        "zero_non_target_scoped_memory_exposure": exposures == 0,
        "identity": "content, session_id, and dia_ids",
    }


def load_inputs(max_qa_total: int | None) -> tuple[list, list[tuple], list[dict], Path]:
    adapter = LoCoMoAdapter()
    samples = adapter.load(str(DATA))
    sessions, qa_items = _merge_samples_for_evolution(samples)
    if max_qa_total is not None:
        if max_qa_total <= 0:
            raise ValueError("--max-qa-total must be positive")
        qa_items = qa_items[:max_qa_total]
        allowed = {qid_of(qa) for qa in qa_items}
        # Keep all sessions: SG localization must still see the complete
        # conversation, while evaluation is restricted to the smoke qids.
    else:
        allowed = {qid_of(qa) for qa in qa_items}
    memories = json.loads(BASE_MEMORIES.read_text())
    if max_qa_total is None and len(qa_items) != 1986:
        raise ValueError(f"expected full LoCoMo 1986 QA, got {len(qa_items)}")
    if len(memories) != 5149:
        raise ValueError(f"expected 5149 base memories, got {len(memories)}")
    return samples, sessions, qa_items, BASE_MEMORIES


def config_table(qa_items: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {qid_of(qa): config for qa in qa_items}


def evaluate(
    *,
    arm: str,
    round_id: int,
    label: str,
    memories: list[dict[str, Any]],
    qa_items: list[dict[str, Any]],
    config: dict[str, Any],
    embedder: Any,
    concurrency: int,
    query_scoped: bool,
) -> list[dict[str, Any]]:
    clean = {key: value for key, value in config.items() if key in RetrievalConfig.__dataclass_fields__}
    RetrievalConfig(**clean)
    return memory_loop.evaluate(
        arm=arm,
        round_id=round_id,
        label=label,
        memories=memories,
        qa_items=qa_items,
        configs=config_table(qa_items, clean),
        embedder=embedder,
        concurrency=concurrency,
        query_scoped=query_scoped,
    )


def diagnose_propose(
    *,
    arm_root: Path,
    round_id: int,
    rows: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    current_config: dict[str, Any],
    attempt_history: list[dict[str, Any]],
    model: str,
    key_file: Path,
    seed: int,
    reasoning_effort: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the native diagnosis/proposal step and persist its evidence."""
    diagnosis_dir = arm_root / "rounds" / f"r{round_id}" / "theta_diagnosis"
    proposal_path = diagnosis_dir / "proposal.json"
    if proposal_path.exists():
        saved = json.loads(proposal_path.read_text())
        return dict(saved["proposed_config"]), dict(saved.get("delta") or {})

    tracker = APICacheTracker(
        ledger_path=diagnosis_dir / "api_calls.jsonl",
        summary_path=diagnosis_dir / "api_cache_summary.json",
    )
    key_cfg = dict(_load_key_config(str(key_file)))
    key_cfg.update({
        "model": model,
        "temperature": 0.0,
        "seed": seed,
        "cache_bypass": False,
    })
    if reasoning_effort is not None:
        key_cfg["reasoning_effort"] = reasoning_effort
    llm = make_tracked_llm_call(key_cfg, tracker)
    report = MemoryDiagnostics(llm).diagnose(
        [row_to_qaresult(row) for row in rows],
        memories,
        benchmark_name="locomo",
        current_config=current_config,
        attempt_history=attempt_history,
    )
    clean_current = {
        key: value for key, value in current_config.items()
        if key in RetrievalConfig.__dataclass_fields__
    }
    proposed = MemoryDiagnostics().suggest_config_update(
        report,
        clean_current,
        benchmark="locomo",
        max_changes=2,
    )
    proposed = {
        key: value for key, value in proposed.items()
        if key in RetrievalConfig.__dataclass_fields__
    }
    # A malformed nested proposal must not poison the next round.
    proposed_config = asdict(RetrievalConfig(**proposed))
    delta = {
        key: [clean_current.get(key), value]
        for key, value in proposed_config.items()
        if clean_current.get(key) != value
    }
    tracker.write_summary()
    write_json(diagnosis_dir / "report.json", asdict(report))
    write_json(proposal_path, {
        "round": round_id,
        "current_config": clean_current,
        "proposed_config": proposed_config,
        "delta": delta,
        "diagnosis_summary": report.summary(),
        "api_summary": tracker.snapshot(),
    })
    return proposed_config, delta


def sg_step(
    *,
    arm_key: str,
    arm_root: Path,
    round_id: int,
    previous_rows: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    sessions: list[tuple],
    qa_items: list[dict[str, Any]],
    theta: dict[str, Any],
    embedder: Any,
    concurrency: int,
    locator_concurrency: int,
    extraction_concurrency: int,
    extraction_batch_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Execute one SG proposal and its guarded commit."""
    additions, target_qids = memory_loop.sg_scoped_additions(
        arm=arm_key,
        round_id=round_id,
        rows=previous_rows,
        memories=memories,
        sessions=sessions,
        locator_concurrency=locator_concurrency,
        extraction_concurrency=extraction_concurrency,
        batch_size=extraction_batch_size,
    )
    additions = normalize_memory_ids(additions, arm_key, round_id)
    shadow_rows = evaluate(
        arm=arm_key,
        round_id=round_id,
        label="no_change_shadow",
        memories=memories,
        qa_items=qa_items,
        config=theta,
        embedder=embedder,
        concurrency=concurrency,
        query_scoped=bool(any(memory.get("target_qids") for memory in memories)),
    )
    if not additions:
        decision = {
            "operation": "M",
            "round": round_id,
            "sg_proposed": False,
            "sg_new_memories": 0,
            "sg_target_queries": len(target_qids),
            "sg_promoted": False,
            "committed_memory_count": len(memories),
            "shadow_f1": rows_score(shadow_rows),
            "candidate_f1": rows_score(shadow_rows),
            "note": "SG selected no new memory; fresh no-change evaluation recorded",
        }
        return shadow_rows, memories, decision

    candidate_memories = memories + additions
    candidate_rows = evaluate(
        arm=arm_key,
        round_id=round_id,
        label="candidate",
        memories=candidate_memories,
        qa_items=qa_items,
        config=theta,
        embedder=embedder,
        concurrency=concurrency,
        query_scoped=True,
    )
    all_qids = {str(row.get("qid") or "") for row in previous_rows}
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
    exposure = scoped_exposure_audit(candidate_rows, additions, target_qids)
    false_true = transitions.get("false->true", 0)
    true_false = transitions.get("true->false", 0)
    promoted = bool(
        additions
        and net["mean_delta_f1"] >= 0.0
        and false_true > true_false
        and exposure["zero_non_target_scoped_memory_exposure"]
    )
    committed_memories = candidate_memories if promoted else memories
    committed_rows = candidate_rows if promoted else shadow_rows
    decision = {
        "operation": "M",
        "round": round_id,
        "sg_proposed": True,
        "sg_new_memories": len(additions),
        "sg_target_queries": len(target_qids),
        "sg_promoted": promoted,
        "candidate_memory_count": len(candidate_memories),
        "committed_memory_count": len(committed_memories),
        "shadow_f1": rows_score(shadow_rows),
        "candidate_f1": rows_score(candidate_rows),
        "candidate_minus_shadow": net,
        "target_candidate_minus_shadow": targets,
        "non_target_candidate_minus_shadow": non_targets,
        "target_answer_in_context_transitions": transitions,
        "non_target_scoped_memory_exposure_audit": exposure,
        "admission_rule": "nonnegative paired F1; false->true > true->false; zero non-target exposure",
        "theta_hash": value_hash(theta),
    }
    return committed_rows, committed_memories, decision


def save_round(
    *,
    arm_root: Path,
    round_id: int,
    operation: str,
    rows: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    theta: dict[str, Any],
    decision: dict[str, Any],
    candidate_score: float | None = None,
    committed_score: float | None = None,
) -> None:
    round_root = arm_root / "rounds" / f"r{round_id}"
    write_jsonl(round_root / "committed_rows.jsonl", rows)
    write_json(round_root / "committed_memories.json", memories)
    write_json(round_root / "theta.json", theta)
    write_json(round_root / "decision.json", decision)
    summary = {
        "round": round_id,
        "operation": operation,
        "committed_f1": rows_score(rows) if committed_score is None else committed_score,
        "candidate_f1": candidate_score,
        "memory_count": len(memories),
        "qa_count": len(rows),
        "theta_hash": value_hash(theta),
        "memory_hash": value_hash(memories),
        "decision_hash": value_hash(decision),
    }
    write_json(round_root / "summary.json", summary)
    write_json(arm_root / "latest_state.json", {
        "round": round_id,
        "operation": operation,
        "theta": theta,
        "theta_hash": summary["theta_hash"],
        "memory_hash": summary["memory_hash"],
        "memory_count": len(memories),
        "committed_f1": summary["committed_f1"],
    })


def load_completed_round(arm_root: Path, max_round: int) -> tuple[int, list[dict], list[dict], dict[str, Any], list[dict[str, Any]]]:
    """Load the newest committed round and the complete decision history.

    A previous implementation returned only the newest ``decision.json``.
    That was sufficient to resume computation, but it made the terminal
    status misleading and discarded the audit trail after a restart.  The
    round files are the source of truth, so recover every decision up to the
    newest contiguous committed round.
    """
    for round_id in range(max_round, -1, -1):
        round_root = arm_root / "rounds" / f"r{round_id}"
        rows_path = round_root / "committed_rows.jsonl"
        mem_path = round_root / "committed_memories.json"
        theta_path = round_root / "theta.json"
        decision_path = round_root / "decision.json"
        if rows_path.exists() and mem_path.exists() and theta_path.exists() and decision_path.exists():
            decisions = []
            for prior_round in range(round_id + 1):
                prior_decision = arm_root / "rounds" / f"r{prior_round}" / "decision.json"
                if not prior_decision.exists():
                    # A non-contiguous directory is not a valid resumable
                    # state; let the caller fall back to a clean run.
                    raise FileNotFoundError(
                        f"missing decision for committed round R{prior_round} under {arm_root}"
                    )
                decisions.append(json.loads(prior_decision.read_text()))
            return (
                round_id,
                load_jsonl(rows_path),
                json.loads(mem_path.read_text()),
                json.loads(theta_path.read_text()),
                decisions,
            )
    raise FileNotFoundError(f"no completed round found under {arm_root}")


def run_arm(
    *,
    arm_key: str,
    out_root: Path,
    shared_rows: list[dict[str, Any]],
    qa_items: list[dict[str, Any]],
    sessions: list[tuple],
    base_memories: list[dict[str, Any]],
    embedder: Any,
    seed: int,
    model: str,
    key_file: Path,
    reasoning_effort: str | None,
    rounds: int,
    concurrency: int,
    locator_concurrency: int,
    extraction_concurrency: int,
    extraction_batch_size: int,
    resume: bool,
) -> dict[str, Any]:
    arm_root = out_root / arm_key
    arm_root.mkdir(parents=True, exist_ok=True)
    status_path = arm_root / "status.json"
    if status_path.exists():
        saved_status = json.loads(status_path.read_text())
        # ``COMPLETE`` is relative to the requested round horizon.  A
        # round-wise deployment may first finalize R0--R3 and later extend
        # the same arm to R4--R7; do not mistake the shorter horizon for a
        # terminal experiment.
        saved_completed = int(saved_status.get("completed_round", -1))
        if (
            saved_status.get("status") == "COMPLETE"
            and saved_completed >= rounds - 1
        ):
            return saved_status

    weak = asdict(weak_initial_config())
    memory_loop.OUT = out_root
    memory_loop.SEED = seed
    memory_loop.NAMESPACE = f"table7-locomo-{arm_key}-{seed}"
    memory_loop.MODEL = model
    memory_loop.KEY_FILE = key_file
    memory_loop.REASONING_EFFORT = reasoning_effort

    completed_round = -1
    rows = list(shared_rows)
    memories = copy.deepcopy(base_memories)
    theta = copy.deepcopy(weak)
    decisions: list[dict[str, Any]] = []
    attempt_history: list[dict[str, Any]] = []
    pending_theta = copy.deepcopy(theta)

    if resume:
        try:
            completed_round, rows, memories, theta, old_decisions = load_completed_round(arm_root, rounds - 1)
            decisions = old_decisions
            if completed_round >= 0:
                pending_path = arm_root / "rounds" / f"r{completed_round}" / "theta_proposal.json"
                if pending_path.exists():
                    pending_theta = json.loads(pending_path.read_text()).get("proposed_config", theta)
                else:
                    pending_theta = copy.deepcopy(theta)
                # Reconstruct the proposal history across process restarts.
                # This is used only as diagnosis context; the round files
                # remain the source of truth for the committed state.
                attempt_history = [
                    {
                        "round": item.get("round"),
                        "operation": item.get("operation"),
                        "delta": item.get("delta") or item.get("theta_delta") or {},
                        "f1": item.get("f1", item.get("committed_f1")),
                        "accepted": item.get(
                            "accepted",
                            item.get("sg_promoted", True),
                        ),
                    }
                    for item in decisions
                    if int(item.get("round", 0) or 0) > 0
                ]
                if completed_round == 0:
                    # The R0 diagnosis proposal is generated below if needed.
                    pass
                print(f"{arm_key}: resuming after R{completed_round}", flush=True)
        except FileNotFoundError:
            pass

    # A short-horizon invocation may intentionally stop immediately after an
    # M round.  If a later invocation extends that horizon, make sure the next
    # theta round has the same diagnosis proposal it would have received in a
    # single uninterrupted run.  Without this preflight, R3/R5/R7 could
    # silently evaluate the incumbent theta when the proposal file was not
    # created before the earlier process exited.
    if (
        arm_key == "naive_alternating"
        and completed_round >= 0
        and completed_round + 1 < rounds
        and (completed_round + 1) % 2 == 1
    ):
        proposal_path = arm_root / "rounds" / f"r{completed_round}" / "theta_proposal.json"
        if not proposal_path.exists():
            pending_theta, delta = diagnose_propose(
                arm_root=arm_root,
                round_id=completed_round,
                rows=rows,
                memories=memories,
                current_config=theta,
                attempt_history=attempt_history,
                model=model,
                key_file=key_file,
                seed=seed,
                reasoning_effort=reasoning_effort,
            )
            write_json(proposal_path, {
                "proposed_config": pending_theta,
                "delta": delta,
            })

    if completed_round < 0:
        r0_decision = {
            "operation": "BASELINE",
            "round": 0,
            "schedule": "M-only" if arm_key == "m_only" else "naive alternating (theta on odd, M on even)",
            "theta_frozen": arm_key == "m_only",
            "theta_hash": value_hash(theta),
            "memory_hash": value_hash(memories),
            "f1": rows_score(rows),
        }
        save_round(
            arm_root=arm_root,
            round_id=0,
            operation="BASELINE",
            rows=rows,
            memories=memories,
            theta=theta,
            decision=r0_decision,
            candidate_score=rows_score(rows),
            committed_score=rows_score(rows),
        )
        decisions.append(r0_decision)
        completed_round = 0
        if arm_key == "naive_alternating":
            pending_theta, delta = diagnose_propose(
                arm_root=arm_root,
                round_id=0,
                rows=rows,
                memories=memories,
                current_config=theta,
                attempt_history=attempt_history,
                model=model,
                key_file=key_file,
                seed=seed,
                reasoning_effort=reasoning_effort,
            )
            write_json(arm_root / "rounds" / "r0" / "theta_proposal.json", {
                "proposed_config": pending_theta,
                "delta": delta,
            })

    for round_id in range(completed_round + 1, rounds):
        previous_rows = rows
        previous_theta = copy.deepcopy(theta)
        previous_memories = memories
        if arm_key == "m_only" or round_id % 2 == 0:
            operation = "M"
            rows, memories, decision = sg_step(
                arm_key=arm_key,
                arm_root=arm_root,
                round_id=round_id,
                previous_rows=previous_rows,
                memories=memories,
                sessions=sessions,
                qa_items=qa_items,
                theta=theta,
                embedder=embedder,
                concurrency=concurrency,
                locator_concurrency=locator_concurrency,
                extraction_concurrency=extraction_concurrency,
                extraction_batch_size=extraction_batch_size,
                seed=seed,
            )
            decision["theta_before_hash"] = value_hash(previous_theta)
            decision["theta_after_hash"] = value_hash(theta)
            decision["memory_changed"] = value_hash(previous_memories) != value_hash(memories)
            save_round(
                arm_root=arm_root,
                round_id=round_id,
                operation=operation,
                rows=rows,
                memories=memories,
                theta=theta,
                decision=decision,
                candidate_score=decision.get("candidate_f1"),
                committed_score=rows_score(rows),
            )
        else:
            operation = "THETA"
            proposed = pending_theta
            candidate_rows = evaluate(
                arm=arm_key,
                round_id=round_id,
                label="theta_candidate",
                memories=memories,
                qa_items=qa_items,
                config=proposed,
                embedder=embedder,
                concurrency=concurrency,
                query_scoped=bool(any(memory.get("target_qids") for memory in memories)),
            )
            candidate_score = rows_score(candidate_rows)
            incumbent_score = rows_score(previous_rows)
            delta_score = candidate_score - incumbent_score
            accepted = delta_score > 0.0
            if accepted:
                theta = copy.deepcopy(proposed)
                rows = candidate_rows
            else:
                theta = copy.deepcopy(previous_theta)
                rows = previous_rows
            decision = {
                "operation": "THETA",
                "round": round_id,
                "candidate_f1": candidate_score,
                "incumbent_f1": incumbent_score,
                "delta_f1": delta_score,
                "acceptance_threshold": THETA_THRESHOLD,
                "decision": "apply" if delta_score > THETA_THRESHOLD else "soft_apply" if accepted else "revert",
                "accepted": accepted,
                "theta_before": previous_theta,
                "theta_proposed": proposed,
                "theta_after": theta,
                "theta_before_hash": value_hash(previous_theta),
                "theta_proposed_hash": value_hash(proposed),
                "theta_after_hash": value_hash(theta),
                "memory_before_hash": value_hash(previous_memories),
                "memory_after_hash": value_hash(memories),
                "memory_changed": value_hash(previous_memories) != value_hash(memories),
            }
            save_round(
                arm_root=arm_root,
                round_id=round_id,
                operation=operation,
                rows=rows,
                memories=memories,
                theta=theta,
                decision=decision,
                candidate_score=candidate_score,
                committed_score=rows_score(rows),
            )

        decisions.append(decision)
        completed_round = round_id
        if arm_key == "naive_alternating" and round_id < rounds - 1:
            proposed_next, delta = diagnose_propose(
                arm_root=arm_root,
                round_id=round_id,
                rows=rows,
                memories=memories,
                current_config=theta,
                attempt_history=attempt_history,
                model=model,
                key_file=key_file,
                seed=seed,
                reasoning_effort=reasoning_effort,
            )
            pending_theta = proposed_next
            write_json(arm_root / "rounds" / f"r{round_id}" / "theta_proposal.json", {
                "proposed_config": proposed_next,
                "delta": delta,
            })
            attempt_history.append({
                "round": round_id,
                "operation": operation,
                "delta": delta,
                "f1": rows_score(rows),
                "accepted": decision.get("accepted", decision.get("sg_promoted", True)),
            })

        print(
            f"{arm_key} R{round_id}: op={operation} f1={rows_score(rows):.6f} "
            f"mem={len(memories)} theta={value_hash(theta)[:10]} memhash={value_hash(memories)[:10]}",
            flush=True,
        )

    status = {
        "status": "COMPLETE" if completed_round >= rounds - 1 else "IN_PROGRESS",
        "arm": arm_key,
        "completed_round": completed_round,
        "rounds": rounds,
        "seed": seed,
        "model": model,
        "qa_count": len(qa_items),
        "terminal_f1": rows_score(rows),
        "final_memory_count": len(memories),
        "final_theta": theta,
        "final_theta_hash": value_hash(theta),
        "final_memory_hash": value_hash(memories),
        "theta_hashes": [
            json.loads((arm_root / "rounds" / f"r{r}" / "summary.json").read_text())["theta_hash"]
            for r in range(completed_round + 1)
            if (arm_root / "rounds" / f"r{r}" / "summary.json").exists()
        ],
        "memory_hashes": [
            json.loads((arm_root / "rounds" / f"r{r}" / "summary.json").read_text())["memory_hash"]
            for r in range(completed_round + 1)
            if (arm_root / "rounds" / f"r{r}" / "summary.json").exists()
        ],
        "decisions": decisions,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    write_json(status_path, status)
    return status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("m_only", "naive_alternating", "both"), default="both")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--max-qa-total", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--key-file", type=Path, default=ROOT / "openai_key.yaml")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--locator-concurrency", type=int, default=64)
    parser.add_argument("--extraction-concurrency", type=int, default=64)
    parser.add_argument("--extraction-batch-size", type=int, default=8)
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or args.rounds > ROUNDS:
        raise ValueError(f"--rounds must be in [1,{ROUNDS}]")
    out_root = args.output_dir.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    if not args.key_file.exists():
        raise FileNotFoundError(args.key_file)

    # Override the legacy helper's workstation-specific defaults.  This keeps
    # the helper reusable on the server without copying credentials into code.
    memory_loop.ROOT = ROOT
    memory_loop.DATA = DATA
    memory_loop.MEMORIES = BASE_MEMORIES
    memory_loop.EMBED = EMBED
    memory_loop.KEY_FILE = args.key_file

    samples, sessions, qa_items, memory_path = load_inputs(args.max_qa_total)
    base_memories = json.loads(memory_path.read_text())
    if not EMBED.exists():
        raise FileNotFoundError(f"embedding model directory missing: {EMBED}")

    manifest = {
        "experiment": "Table 7 evolution-order ablation",
        "protocol_version": "table7_locomo_order_v1",
        "arms": {
            "m_only": "weak theta frozen; SG memory operation on R1-R7",
            "naive_alternating": "R0 weak baseline; odd rounds THETA, even rounds SG M",
        },
        "schedule": ["R0:baseline", "R1:theta", "R2:M", "R3:theta", "R4:M", "R5:theta", "R6:M", "R7:theta"],
        "data": str(DATA),
        "data_sha256": sha256_file(DATA),
        "base_memories": str(BASE_MEMORIES),
        "base_memories_sha256": sha256_file(BASE_MEMORIES),
        "base_memory_count": len(base_memories),
        "qa_count": len(qa_items),
        "conversation_count": len(samples),
        "rounds": args.rounds,
        "seed": args.seed,
        "model": args.model,
        "temperature": 0.0,
        "theta_threshold": THETA_THRESHOLD,
        "sg_admission": "paired fresh shadow; nonnegative F1; target false->true > true->false; zero non-target scoped exposure",
        "answer_replay": False,
        "provider_cache": "allowed; each evaluation pass still calls the API and records a ledger",
        "code_files": {
            "runner": sha256_file(Path(__file__)),
            "evolution": sha256_file(ROOT / "evolvemem/evolution.py"),
            "retriever": sha256_file(ROOT / "evolvemem/multi_retriever.py"),
            "sg_helper": sha256_file(ROOT / "scripts/run_frozen_memory_mechanism_ablation.py"),
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    write_json(out_root / "manifest.json", manifest)
    if args.validate_only:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    embedder = SentenceTransformer(str(EMBED), device="cpu")
    weak = asdict(weak_initial_config())
    shared_dir = out_root / "shared"
    shared_path = shared_dir / "round_0_baseline" / "query_results.jsonl"
    if shared_path.exists() and len(load_jsonl(shared_path)) == len(qa_items):
        shared_rows = load_jsonl(shared_path)
    else:
        memory_loop.OUT = out_root
        memory_loop.SEED = args.seed
        memory_loop.NAMESPACE = f"table7-locomo-shared-{args.seed}"
        memory_loop.MODEL = args.model
        memory_loop.KEY_FILE = args.key_file
        memory_loop.REASONING_EFFORT = args.reasoning_effort
        shared_rows = evaluate(
            arm="shared",
            round_id=0,
            label="baseline",
            memories=base_memories,
            qa_items=qa_items,
            config=weak,
            embedder=embedder,
            concurrency=args.concurrency,
            query_scoped=False,
        )
    if len(shared_rows) != len(qa_items):
        raise RuntimeError(f"shared baseline row count mismatch: {len(shared_rows)} != {len(qa_items)}")
    write_json(shared_dir / "baseline_meta.json", {
        "qa_count": len(shared_rows),
        "f1": rows_score(shared_rows),
        "theta": weak,
        "theta_hash": value_hash(weak),
        "memory_hash": value_hash(base_memories),
        "rows_sha256": value_hash(shared_rows),
    })

    arms = ["m_only", "naive_alternating"] if args.arm == "both" else [args.arm]
    statuses = []
    for arm_key in arms:
        statuses.append(run_arm(
            arm_key=arm_key,
            out_root=out_root,
            shared_rows=shared_rows,
            qa_items=qa_items,
            sessions=sessions,
            base_memories=base_memories,
            embedder=embedder,
            seed=args.seed,
            model=args.model,
            key_file=args.key_file,
            reasoning_effort=args.reasoning_effort,
            rounds=args.rounds,
            concurrency=args.concurrency,
            locator_concurrency=args.locator_concurrency,
            extraction_concurrency=args.extraction_concurrency,
            extraction_batch_size=args.extraction_batch_size,
            resume=args.resume,
        ))
    write_json(out_root / "status.json", {
        "status": "COMPLETE" if all(item.get("status") == "COMPLETE" for item in statuses) else "IN_PROGRESS",
        "arms": statuses,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })


if __name__ == "__main__":
    main()
