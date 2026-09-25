#!/usr/bin/env python3
"""Run the live paired Dynamic (D) and Full-9 (F9) Scaffold experiment.

Unlike ``run_scaffold_evolution.py``, this executable calls the real LoCoMo
retrieval, answer, diagnosis, and SG memory paths.  It supports both the
conversation-disjoint split protocol and ``native_full``, which follows the
native EvolveMem full-pool loop: all 1,986 QA rows are used for diagnosis,
candidate evaluation, strict-improvement commit/revert, and reporting.

Arm D starts with the two native EvolveMem routes and may promote any of the
remaining seven routes.  Arm F9 starts with all nine scope x mechanism routes.
Both arms fork the exact same R0 within a seed.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("QWEN_EXPLICIT_CACHE_PAD", "0")

SOURCE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = SOURCE_ROOT / "scripts"
sys.path[:0] = [
    str(SOURCE_ROOT),
    str(SCRIPTS),
    str(SCRIPTS / "ablation"),
    str(SCRIPTS / "coevo_qa300"),
]

from evolvemem.cluster_candidates import ActionCandidate
from evolvemem.scaffold_actions import memory_action_candidate
from evolvemem.scaffold_live import (
    ALL_ROUTE_KEYS,
    ARM_DYNAMIC,
    ARM_FULL9,
    ARM_ORDER,
    LiveArmState,
    RouteTarget,
    bind_and_apply,
    build_split_manifest,
    category_of,
    changed_qids,
    configs_for_qa,
    initial_active_routes,
    merge_target_rows,
    predecessor_status,
    proposal_eligibility,
    promote_route,
    promotion_guard,
    qid_of,
    route_by_key,
    scope_memory_additions,
    target_for_route,
)

MODEL = "Qwen/Qwen3.5-35B-A3B"
SEED = 20260919
DEFAULT_SEEDS = (20260919, 20260920, 20260921)
ROUNDS = 8
CONCURRENCY = 8
SG_LOCATOR_CONCURRENCY = 8
SG_EXTRACTION_CONCURRENCY = 8
SG_EXTRACTION_BATCH_SIZE = 8
MAX_HARM_RATE = 0.10
MIN_VALIDATION_SUPPORT = 10
DYNAMIC_EXPANSION_PATIENCE = 2
F9_GLOBAL_PATIENCE = 2
REPAIR_CAP = 150  # imported runtime compatibility only; complete SG is uncapped
TEMPERATURE = 0.0
DATA_FLOW_SPLIT = "split"
DATA_FLOW_NATIVE_FULL = "native_full"

_prm = None


def load_prm():
    """Load the qualified full-LoCoMo runtime without duplicating it."""

    global _prm
    if _prm is not None:
        return _prm
    path = SCRIPTS / "ablation" / "prm_arm_full_locomo_full_sg.py"
    spec = importlib.util.spec_from_file_location("scaffold_prm_runtime", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load qualified runtime: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _prm = module
    return module


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_rows(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(value, ensure_ascii=False, default=str) + "\n" for value in values),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def stable_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def attempt_history_diff(
    current_config: dict[str, Any],
    patch: dict[str, Any],
) -> dict[str, list[Any]]:
    """Serialize an action patch using the native diagnosis old/new contract."""

    return {
        key: [copy.deepcopy(current_config.get(key)), copy.deepcopy(value)]
        for key, value in patch.items()
    }


def score(values: list[dict[str, Any]]) -> float:
    return statistics.fmean(float(row.get("f1", 0.0)) for row in values) if values else 0.0


def uses_native_full(args: argparse.Namespace) -> bool:
    return str(getattr(args, "data_flow", DATA_FLOW_SPLIT)) == DATA_FLOW_NATIVE_FULL


def protocol_name(args: argparse.Namespace) -> str:
    if uses_native_full(args):
        return "live_scaffold_dynamic_vs_full9_native_full_v3"
    return "live_scaffold_dynamic_vs_full9_v2"


def full_population_manifest(qa: list[dict[str, Any]], *, seed: int) -> dict[str, Any]:
    qids = [qid_of(item) for item in qa]
    if len(qids) != len(set(qids)):
        raise ValueError("QA input contains duplicate qids")
    payload = {
        "schema_version": 1,
        "data_flow": DATA_FLOW_NATIVE_FULL,
        "seed": int(seed),
        "qa_count": len(qids),
        "qid_sha256": stable_hash(sorted(qids)),
        "diagnosis_population": "all_qids",
        "candidate_evaluation_population": "route_target_within_all_qids",
        "acceptance_population": "all_qids",
        "reporting_population": "all_qids",
        "split_performed": False,
    }
    payload["sha256"] = stable_hash(payload)
    return payload


def full_pool_guard(
    before: list[dict[str, Any]], candidate: list[dict[str, Any]]
) -> dict[str, Any]:
    """Apply native EvolveMem's strict full-pool Token-F1 commit rule."""

    before_by_qid = {qid_of(row): row for row in before}
    candidate_by_qid = {qid_of(row): row for row in candidate}
    if len(before_by_qid) != len(before) or len(candidate_by_qid) != len(candidate):
        raise ValueError("full-pool rows contain duplicate qids")
    if set(before_by_qid) != set(candidate_by_qid):
        raise RuntimeError("candidate full-pool qids differ from incumbent")
    deltas = {
        qid: float(candidate_by_qid[qid].get("f1", 0.0))
        - float(before_by_qid[qid].get("f1", 0.0))
        for qid in before_by_qid
    }
    before_score = score(before)
    candidate_score = score(candidate)
    gain_pp = 100.0 * (candidate_score - before_score)
    categories = sorted({category_of(row) for row in before})
    category_delta_pp = {
        category: 100.0
        * (
            score([row for row in candidate if category_of(row) == category])
            - score([row for row in before if category_of(row) == category])
        )
        for category in categories
    }
    return {
        "rule": "strict_full_pool_token_f1_gain",
        "accepted": gain_pp > 0.0,
        "population_count": len(before),
        "population_qids_sha256": stable_hash(sorted(before_by_qid)),
        "incumbent_f1": before_score,
        "candidate_f1": candidate_score,
        "mean_gain_pp": gain_pp,
        "candidate_gain_pp": gain_pp,
        "harm_count": sum(delta < 0.0 for delta in deltas.values()),
        "improved_count": sum(delta > 0.0 for delta in deltas.values()),
        "unchanged_count": sum(delta == 0.0 for delta in deltas.values()),
        "category_delta_pp": category_delta_pp,
    }


def subset_by_qids(values: list[dict[str, Any]], selected: set[str]) -> list[dict[str, Any]]:
    result = [row for row in values if qid_of(row) in selected]
    if {qid_of(row) for row in result} != selected:
        raise RuntimeError("requested qid subset is not present in source rows")
    return result


def qa_subset(qa: list[dict[str, Any]], selected: set[str]) -> list[dict[str, Any]]:
    result = [item for item in qa if qid_of(item) in selected]
    if {qid_of(item) for item in result} != selected:
        raise RuntimeError("requested qid subset is not present in canonical QA")
    return result


def candidate_from_delta(
    mechanism: str,
    payload: dict[str, Any],
    *,
    round_no: int,
) -> ActionCandidate:
    if mechanism == "memory":
        return memory_action_candidate(
            f"cluster-sg-r{round_no}",
            operation="ADD",
            payload={"reason": "gold-free self-guided targeted extraction"},
            source="run_frozen_memory_mechanism_ablation.sg_scoped_additions",
        )
    return ActionCandidate(
        action_id=f"native-{mechanism}-r{round_no}-{stable_hash(payload['delta'])[:12]}",
        source=f"native_{mechanism}_diagnosis",
        patch=copy.deepcopy(payload["delta"]),
        resulting_config=copy.deepcopy(payload["candidate_theta"]),
        native_rank=0,
        native_score=0.0,
        provenance="MemoryDiagnostics.suggest_config_update",
    )


def harness_category(candidate: ActionCandidate, fallback: str) -> str:
    nested = candidate.patch.get("per_category_overrides")
    if isinstance(nested, dict) and nested:
        return sorted(str(value) for value in nested)[0]
    return fallback


def retarget_category(
    target: RouteTarget,
    *,
    category: str,
    qa: list[dict[str, Any]],
) -> RouteTarget:
    route = route_by_key(target.route_key)
    if route.scope == "global":
        return target
    selected = frozenset(qid_of(item) for item in qa if category_of(item) == category)
    if not selected:
        raise RuntimeError(f"native harness proposed absent category {category}")
    policy = (
        "native_diagnosis_category"
        if route.scope == "category"
        else "per_query_in_native_diagnosis_category"
    )
    return RouteTarget(route.key, policy, category, selected)


def build_route_candidates(
    *,
    ctx: Any,
    directory: Path,
    state: LiveArmState,
    report: Any,
    attempts: list[dict[str, Any]],
    round_no: int,
    qa: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    prm = load_prm()
    theta = state.configuration.global_config
    native_payloads: dict[str, dict[str, Any]] = {
        "memory": {
            "candidate_theta": copy.deepcopy(theta),
            "delta": {"operation": "ADD"},
            "signature": f"memory:cluster_sg:r{round_no}",
        },
    }
    unavailable_mechanisms: dict[str, str] = {}
    for mechanism, setting in (
        ("retrieval", "theta_global"),
        ("harness", "harness_category"),
    ):
        try:
            native_payloads[mechanism] = prm.route_candidate(
                ctx, directory, setting, report, theta, attempts
            )
        except RuntimeError as exc:
            # One exhausted native proposer is not a failed evolution round.
            # Keep its typed routes in the policy action space, record why no
            # executable action exists this round, and let the manager choose
            # among the remaining feasible eligible routes.
            unavailable_mechanisms[mechanism] = f"{type(exc).__name__}: {exc}"
    native_candidates = {
        mechanism: candidate_from_delta(mechanism, payload, round_no=round_no)
        for mechanism, payload in native_payloads.items()
    }
    result: dict[str, dict[str, Any]] = {}
    for route_key in ALL_ROUTE_KEYS:
        route = route_by_key(route_key)
        if route.mechanism not in native_candidates:
            continue
        target = target_for_route(route_key, qa_items=qa, train_rows=train_rows)
        candidate = native_candidates[route.mechanism]
        if route.mechanism == "harness":
            if route.scope == "global":
                nested = candidate.patch.get("per_category_overrides")
                if isinstance(nested, dict) and nested:
                    # A native harness proposal is often encoded inside one
                    # or more category overrides.  Record which diagnosis-
                    # selected patch is lifted to global scope instead of
                    # choosing an arbitrary mapping entry inside the adapter.
                    target = RouteTarget(
                        target.route_key,
                        target.selector_policy,
                        harness_category(candidate, ""),
                        target.target_qids,
                    )
            else:
                target = retarget_category(
                    target,
                    category=harness_category(candidate, str(target.category)),
                    qa=qa,
                )
        candidate_configuration, actions = bind_and_apply(
            state.configuration,
            route_key=route_key,
            candidate=candidate,
            target=target,
        )
        result[route_key] = {
            "route_key": route_key,
            "scope": route.scope,
            "mechanism": route.mechanism,
            "active": route_key in state.active_routes,
            "native_candidate": candidate,
            "native_payload": native_payloads[route.mechanism],
            "target": target,
            "candidate_configuration": candidate_configuration,
            "bound_action_count": len(actions),
            "signature": (
                f"{route_key}:{native_payloads[route.mechanism]['signature']}:"
                f"{stable_hash(target.to_dict())[:12]}"
            ),
        }
    expected_available = {
        route_key
        for route_key in ALL_ROUTE_KEYS
        if route_by_key(route_key).mechanism not in unavailable_mechanisms
    }
    if set(result) != expected_available:
        raise RuntimeError("live candidate availability does not match proposer outcomes")
    return result, {
        "available_routes": list(result),
        "unavailable_mechanisms": unavailable_mechanisms,
        "unavailable_routes": [
            route_key
            for route_key in ALL_ROUTE_KEYS
            if route_by_key(route_key).mechanism in unavailable_mechanisms
        ],
    }


def manager_decision(
    *,
    ctx: Any,
    directory: Path,
    arm: str,
    round_no: int,
    state: LiveArmState,
    train_rows: list[dict[str, Any]],
    candidates: dict[str, dict[str, Any]],
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    prm = load_prm()
    saved = directory / "manager_decision.json"
    if saved.exists():
        decision = load(saved)["parsed"]
        if decision.get("selected_route") not in candidates:
            raise RuntimeError("saved manager decision escaped the route registry")
        return decision
    candidate_view = [
        {
            "route": route_key,
            "scope": value["scope"],
            "mechanism": value["mechanism"],
            "currently_active": value["active"],
            "signature": value["signature"],
            "changed_keys": sorted(value["native_candidate"].patch),
            "selector_policy": value["target"].selector_policy,
            "selector_category": value["target"].category,
            "target_count": len(value["target"].target_qids),
        }
        for route_key, value in candidates.items()
    ]
    payload = {
        "role": "scheduler for a self-evolving Scaffold QA system",
        "task": (
            "Choose exactly one route-bound native action. Never combine actions and never "
            "emit STOP. In arm D, an inactive route is a proposal and enters the active "
            "Scaffold only if the independent validation gate accepts it. Maximize future "
            "Token-F1 using only the observable train state and chronological episodes."
        ),
        "arm": arm,
        "round": round_no,
        "active_routes": list(state.active_routes),
        "observable_train_state": {
            "queries": len(train_rows),
            "mean_f1": score(train_rows),
            "category_f1": {
                category: statistics.fmean(
                    float(row.get("f1", 0.0))
                    for row in train_rows
                    if category_of(row) == category
                )
                for category in sorted({category_of(row) for row in train_rows})
            },
        },
        "candidates": candidate_view,
        "experience": copy.deepcopy(episodes),
        "output_schema": {
            "selected_route": "one exact route value from candidates",
            "expected_gain_pp": "number",
            "rationale": "string <= 80 words",
        },
    }
    llm = ctx.api(directory / "manager" / "requests", 3, TEMPERATURE)
    raw = llm(
        [
            {"role": "system", "content": "Return exactly one valid JSON object. No markdown."},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        768,
        TEMPERATURE,
    )
    (directory / "manager_raw_response.txt").write_text(raw, encoding="utf-8")
    parsed = prm.parse_json_object(raw)
    if parsed.get("selected_route") not in candidates:
        raise ValueError(f"invalid manager route: {parsed.get('selected_route')!r}")
    if not isinstance(parsed.get("expected_gain_pp"), (int, float)):
        raise ValueError("manager expected_gain_pp must be numeric")
    if not isinstance(parsed.get("rationale"), str):
        raise ValueError("manager rationale must be a string")
    save(saved, {"payload": payload, "parsed": parsed})
    return parsed


def filter_manager_candidates(
    candidates: dict[str, dict[str, Any]],
    proposal_policy: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Apply a validated proposal policy to the complete candidate registry."""

    eligible = tuple(str(value) for value in proposal_policy.get("eligible_routes") or ())
    if not eligible or len(set(eligible)) != len(eligible):
        raise ValueError("proposal policy must contain unique eligible routes")
    available = [route_key for route_key in eligible if route_key in candidates]
    if not available:
        raise RuntimeError("no executable candidates remain inside the proposal policy")
    return {route_key: candidates[route_key] for route_key in available}


def gold_free_memory_targets(values: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Make SG target every selected query without exposing score/reference fields."""

    result = copy.deepcopy(values)
    for row in result:
        row["f1"] = 0.0
        row.pop("reference", None)
        row.pop("gold_answer", None)
        trajectory = row.setdefault("trajectory", {})
        layer_metrics = trajectory.setdefault("layer_metrics", {})
        layer_metrics["failure_layer"] = "unknown_gold_free_targeting"
    return result


def extract_scoped_memories(
    *,
    ctx: Any,
    arm: str,
    round_no: int,
    route_key: str,
    target: RouteTarget,
    target_rows: list[dict[str, Any]],
    memories: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    runtime = load_prm().load_base()
    stage_arm = f"arm_{arm}_{route_key.replace(':', '_')}"
    additions, observed_qids = runtime.memory_runtime.sg_scoped_additions(
        arm=stage_arm,
        round_id=round_no,
        rows=gold_free_memory_targets(target_rows),
        memories=memories,
        sessions=ctx.sessions,
        locator_concurrency=int(ctx.sg_locator_concurrency),
        extraction_concurrency=int(ctx.sg_extraction_concurrency),
        batch_size=int(ctx.sg_extraction_batch_size),
    )
    expected = {qid_of(row) for row in target_rows}
    if set(observed_qids) != expected:
        raise RuntimeError("SG executor did not process the exact selected target set")
    scoped = scope_memory_additions(additions, route_key=route_key, target=target)
    return scoped, {
        "implementation": "run_frozen_memory_mechanism_ablation.sg_scoped_additions",
        "gold_fields_present": False,
        "target_count": len(expected),
        "target_qids_sha256": stable_hash(sorted(expected)),
        "new_memory_count": len(scoped),
    }


def has_query_scoped_memories(memories: list[dict[str, Any]]) -> bool:
    return any(bool(memory.get("target_qids")) for memory in memories)


def evaluate_candidate(
    *,
    args: argparse.Namespace,
    ctx: Any,
    embedder: Any,
    arm: str,
    round_no: int,
    candidate: dict[str, Any],
    qa: list[dict[str, Any]],
    current_rows: list[dict[str, Any]],
    memories: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    runtime = load_prm().load_base()
    target: RouteTarget = candidate["target"]
    all_qids = {qid_of(item) for item in qa}
    future_qids = (
        set()
        if uses_native_full(args)
        else set(args.split_manifest.qids("future_test"))
    )
    evaluated_qids = set(target.target_qids) - future_qids
    if not evaluated_qids:
        raise RuntimeError("candidate has no non-future target qids")
    target_qa = qa_subset(qa, evaluated_qids)
    candidate_memories = copy.deepcopy(memories)
    memory_receipt: dict[str, Any] | None = None
    if candidate["mechanism"] == "memory":
        if uses_native_full(args):
            extraction_qids = evaluated_qids
            extraction_population = "native_full_route_target"
        else:
            # Memory extraction consumes raw conversations, so keep later
            # validation slices untouched.  The action may read train inputs
            # and this round's fresh slice only.
            extraction_qids = evaluated_qids & (
                set(args.split_manifest.qids("evolution_train"))
                | set(
                    args.split_manifest.qids(
                        "promotion_validation", validation_slice=round_no - 1
                    )
                )
            )
            extraction_population = "train_plus_current_validation_slice"
        if not extraction_qids:
            raise RuntimeError("memory candidate has no eligible targets")
        additions, memory_receipt = extract_scoped_memories(
            ctx=ctx,
            arm=arm,
            round_no=round_no,
            route_key=candidate["route_key"],
            target=target,
            target_rows=subset_by_qids(current_rows, extraction_qids),
            memories=memories,
        )
        candidate_memories.extend(additions)
        memory_receipt["extraction_population"] = extraction_population
    configs = configs_for_qa(candidate["candidate_configuration"], target_qa)
    candidate_target_rows = runtime.memory_runtime.evaluate(
        arm=f"arm_{arm}",
        round_id=round_no,
        label=f"{candidate['route_key'].replace(':', '_')}_candidate",
        memories=candidate_memories,
        qa_items=target_qa,
        configs=configs,
        embedder=embedder,
        concurrency=int(args.concurrency),
        query_scoped=has_query_scoped_memories(candidate_memories),
    )
    merged = merge_target_rows(
        current_rows,
        candidate_target_rows,
        target_qids=evaluated_qids,
    )
    non_targets = all_qids - evaluated_qids
    escaped = changed_qids(current_rows, merged) & non_targets
    if escaped:
        raise RuntimeError(f"candidate changed non-target qids: {sorted(escaped)[:5]}")
    return merged, candidate_memories, {
        "evaluated_target_count": len(evaluated_qids),
        "evaluated_target_qids_sha256": stable_hash(sorted(evaluated_qids)),
        "memory": memory_receipt,
    }


def round_complete(directory: Path) -> bool:
    return all(
        (directory / name).exists()
        for name in (
            "eval.jsonl",
            "memory_snapshot.json",
            "episodes.json",
            "summary.json",
            "scaffold_state.json",
            "completed.json",
        )
    )


def write_checkpoint(
    directory: Path,
    *,
    current_rows: list[dict[str, Any]],
    state: LiveArmState,
    memories: list[dict[str, Any]],
    episodes: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    write_rows(directory / "eval.jsonl", current_rows)
    save(directory / "theta.json", state.configuration.global_config)
    save(directory / "memory_snapshot.json", memories)
    save(directory / "episodes.json", episodes)
    save(directory / "summary.json", summary)
    save(directory / "scaffold_state.json", state.to_dict())
    save(directory / "completed.json", {"status": "completed", "round": summary["round"]})


def arm_manifest(
    args: argparse.Namespace,
    *,
    arm: str,
    package: Path,
    output_root: Path,
) -> dict[str, Any]:
    runtime = load_prm().load_base()
    manifest = {
        "protocol": protocol_name(args),
        "data_flow": str(args.data_flow),
        "arm": arm,
        "seed": int(args.seed),
        "model": str(args.model),
        "temperature": 0.0,
        "rounds": int(args.rounds),
        "round_numbering": "R0 baseline; R1..R7 one route-bound action each",
        "initial_active_routes": list(initial_active_routes(arm)),
        "candidate_registry": list(ALL_ROUTE_KEYS),
        "proposal_policy": {
            "dynamic": {
                "rule": "active_only_until_consecutive_rejections",
                "patience": int(args.dynamic_expansion_patience),
                "acceptance_resets_to_active_only": True,
            },
            "full9": {
                "rule": "global_only_until_consecutive_global_rejections",
                "patience": int(args.f9_global_patience),
                "lower_scope_unlock_is_sticky": True,
            },
        },
        "action_budget_per_round": 1,
        "input_sha256": {
            "qa": runtime.sha256(package / "inputs/locomo_qa.json"),
            "sessions": runtime.sha256(package / "inputs/locomo_sessions.json"),
            "M0": runtime.sha256(package / "memory/M0.json"),
            "shared_r0_eval": runtime.sha256(
                output_root / "shared_r0/rounds/r0/eval.jsonl"
            ),
        },
        "code_sha256": {
            "runner": runtime.sha256(Path(__file__).resolve()),
            "live_core": runtime.sha256(SOURCE_ROOT / "evolvemem/scaffold_live.py"),
            "scaffold_actions": runtime.sha256(SOURCE_ROOT / "evolvemem/scaffold_actions.py"),
            "qualified_runtime": runtime.sha256(
                SCRIPTS / "ablation/prm_arm_full_locomo_full_sg.py"
            ),
            "memory_runtime": runtime.sha256(
                SCRIPTS / "run_frozen_memory_mechanism_ablation.py"
            ),
        },
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
    }
    if uses_native_full(args):
        manifest.update({
            "full_population_manifest_sha256": args.full_population_manifest["sha256"],
            "full_population_count": int(args.full_population_manifest["qa_count"]),
            "split_performed": False,
            "promotion_guard": {
                "rule": "strict_full_pool_token_f1_gain",
                "mean_gain": "> 0",
                "population": "all_1986_qids",
                "harm_rate_constraint": None,
            },
            "future_test_used_for_evolution": None,
            "memory_targeting": (
                "question-only; gold/reference removed; complete route target within "
                "the native full 1,986-QA pool"
            ),
        })
    else:
        manifest.update({
            "split_manifest_sha256": args.split_manifest.sha256,
            "promotion_guard": {
                "mean_gain": "> 0",
                "max_harm_rate": float(args.max_harm_rate),
                "min_support": int(args.min_validation_support),
                "validation_slice_reuse": False,
            },
            "future_test_used_for_evolution": False,
            "memory_targeting": (
                "question-only; gold/reference removed; train plus one fresh validation "
                "slice during promotion; accepted policy replayed on future"
            ),
        })
    return manifest


def repair_resume_manifest_compatible(
    previous: dict[str, Any], current: dict[str, Any]
) -> bool:
    """Allow a resume only when the audit repair is the sole manifest change."""

    previous_without_code = copy.deepcopy(previous)
    current_without_code = copy.deepcopy(current)
    previous_code = previous_without_code.pop("code_sha256", {})
    current_code = current_without_code.pop("code_sha256", {})
    if previous_without_code != current_without_code:
        return False
    if set(previous_code) != set(current_code):
        return False
    changed = {
        name
        for name in previous_code
        if previous_code[name] != current_code[name]
    }
    return bool(changed) and changed <= {"runner", "memory_runtime"}


def replay_future_memory_actions(
    *,
    ctx: Any,
    arm: str,
    current_rows: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    episodes: list[dict[str, Any]],
    future_qids: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute accepted memory policies on future inputs without future labels."""

    result = copy.deepcopy(memories)
    receipts: list[dict[str, Any]] = []
    for episode in episodes:
        if not episode.get("accepted") or episode.get("mechanism") != "memory":
            continue
        target_payload = episode["target"]
        target = RouteTarget(
            route_key=str(target_payload["route_key"]),
            selector_policy=str(target_payload["selector_policy"]),
            category=target_payload.get("category"),
            target_qids=frozenset(str(qid) for qid in target_payload["target_qids"]),
        )
        selected = set(target.target_qids) & future_qids
        if not selected:
            receipts.append({"round": episode["round"], "target_count": 0, "skipped": True})
            continue
        selected_rows = subset_by_qids(current_rows, selected)
        additions, receipt = extract_scoped_memories(
            ctx=ctx,
            arm=f"{arm}_future_r{episode['round']}",
            round_no=0,
            route_key=target.route_key,
            target=target,
            target_rows=selected_rows,
            memories=result,
        )
        result.extend(additions)
        receipts.append({"round": episode["round"], "route": target.route_key, **receipt})
    return result, receipts


def run_arm(
    args: argparse.Namespace,
    *,
    arm: str,
    output_root: Path,
    package: Path,
    embedder: Any,
    qa: list[dict[str, Any]],
    sessions: list[Any],
    r0_rows: list[dict[str, Any]],
    r0_theta: dict[str, Any],
    r0_memories: list[dict[str, Any]],
) -> dict[str, Any]:
    prm = load_prm()
    runtime = prm.load_base()
    arm_dir = output_root / f"arm_{arm}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    manifest = arm_manifest(args, arm=arm, package=package, output_root=output_root)
    manifest_path = arm_dir / "run_manifest.json"
    if manifest_path.exists():
        previous_manifest = load(manifest_path)
        if previous_manifest != manifest:
            if not repair_resume_manifest_compatible(previous_manifest, manifest):
                raise RuntimeError(f"resume manifest mismatch for arm {arm}")
            save(arm_dir / "repair_resume_manifest.json", {
                "status": "compatible_audit_repair_resume",
                "initial_manifest_sha256": stable_hash(previous_manifest),
                "resume_manifest_sha256": stable_hash(manifest),
                "changed_code_sha256": {
                    name: {
                        "before": previous_manifest["code_sha256"][name],
                        "after": manifest["code_sha256"][name],
                    }
                    for name in previous_manifest["code_sha256"]
                    if previous_manifest["code_sha256"][name]
                    != manifest["code_sha256"][name]
                },
                "semantic_parameters_unchanged": True,
            })
    else:
        save(manifest_path, manifest)

    ctx = runtime.build_context(arm_dir, embedder, qa, sessions, copy.deepcopy(r0_memories))
    ctx.sg_locator_concurrency = int(args.sg_locator_concurrency)
    ctx.sg_extraction_concurrency = int(args.sg_extraction_concurrency)
    ctx.sg_extraction_batch_size = int(args.sg_extraction_batch_size)

    state = LiveArmState.initial(arm, r0_theta)
    current_rows = copy.deepcopy(r0_rows)
    memories = copy.deepcopy(r0_memories)
    episodes: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    trajectory: list[dict[str, Any]] = []
    r0_dir = arm_dir / "rounds/r0"
    if not round_complete(r0_dir):
        summary = {
            "round": 0,
            "action": "baseline",
            "f1": score(current_rows),
            "memory_count": len(memories),
            "active_routes": list(state.active_routes),
            "state_sha256": stable_hash(state.to_dict()),
        }
        write_checkpoint(
            r0_dir,
            current_rows=current_rows,
            state=state,
            memories=memories,
            episodes=episodes,
            summary=summary,
        )

    latest = 0
    for round_no in range(1, int(args.rounds)):
        directory = arm_dir / f"rounds/r{round_no}"
        if not round_complete(directory):
            break
        latest = round_no
        current_rows = rows(directory / "eval.jsonl")
        memories = load(directory / "memory_snapshot.json")
        episodes = load(directory / "episodes.json")
        state = LiveArmState.from_dict(load(directory / "scaffold_state.json"))
    for round_no in range(0, latest + 1):
        summary = load(arm_dir / f"rounds/r{round_no}/summary.json")
        trajectory.append(summary)
        if round_no:
            previous_theta = load(
                arm_dir / f"rounds/r{round_no - 1}/theta.json"
            )
            attempts.append({
                "round": round_no,
                "action": summary["route"],
                "diff": attempt_history_diff(
                    previous_theta, summary.get("native_patch") or {}
                ),
                "delta": float(summary["guard"]["mean_gain_pp"]) / 100.0,
                "accepted": bool(summary["accepted"]),
            })

    all_qids = {qid_of(item) for item in qa}
    if uses_native_full(args):
        train_qids = all_qids
        future_qids: set[str] = set()
    else:
        train_qids = args.split_manifest.qids("evolution_train")
        future_qids = args.split_manifest.qids("future_test")
    for round_no in range(latest + 1, int(args.rounds)):
        directory = arm_dir / f"rounds/r{round_no}"
        directory.mkdir(parents=True, exist_ok=True)
        train_rows = subset_by_qids(current_rows, train_qids)
        save(arm_dir / "status.json", {
            "status": "running",
            "round": round_no,
            "stage": "diagnosis",
            "train_f1": score(train_rows),
            "active_routes": list(state.active_routes),
        })
        report = prm.diagnosis_report(
            ctx,
            directory,
            train_rows,
            memories,
            state.configuration.global_config,
            attempts,
        )
        proposal_policy = proposal_eligibility(
            arm,
            active_routes=state.active_routes,
            episodes=episodes,
            dynamic_expansion_patience=int(args.dynamic_expansion_patience),
            f9_global_patience=int(args.f9_global_patience),
        )
        save(directory / "proposal_eligibility.json", proposal_policy)
        candidates, candidate_availability = build_route_candidates(
            ctx=ctx,
            directory=directory,
            state=state,
            report=report,
            attempts=attempts,
            round_no=round_no,
            qa=qa,
            train_rows=train_rows,
        )
        eligible_candidates = filter_manager_candidates(candidates, proposal_policy)
        candidate_availability.update({
            "policy_eligible_routes": list(proposal_policy["eligible_routes"]),
            "manager_routes": list(eligible_candidates),
        })
        save(directory / "candidate_availability.json", candidate_availability)
        decision = manager_decision(
            ctx=ctx,
            directory=directory,
            arm=arm,
            round_no=round_no,
            state=state,
            train_rows=train_rows,
            candidates=eligible_candidates,
            episodes=episodes,
        )
        selected = str(decision["selected_route"])
        candidate = eligible_candidates[selected]
        attempt_diff = attempt_history_diff(
            state.configuration.global_config,
            candidate["native_candidate"].patch,
        )
        save(arm_dir / "status.json", {
            "status": "running",
            "round": round_no,
            "stage": f"evaluate_{selected}",
            "active_routes": list(state.active_routes),
            "proposal_mode": proposal_policy["mode"],
            "eligible_routes": list(proposal_policy["eligible_routes"]),
        })
        candidate_rows, candidate_memories, executor_receipt = evaluate_candidate(
            args=args,
            ctx=ctx,
            embedder=embedder,
            arm=arm,
            round_no=round_no,
            candidate=candidate,
            qa=qa,
            current_rows=current_rows,
            memories=memories,
        )
        if uses_native_full(args):
            guard = full_pool_guard(current_rows, candidate_rows)
        else:
            validation_qids = args.split_manifest.qids(
                "promotion_validation", validation_slice=round_no - 1
            )
            guard = promotion_guard(
                current_rows,
                candidate_rows,
                validation_qids=validation_qids,
                target_qids=candidate["target"].target_qids,
                max_harm_rate=float(args.max_harm_rate),
                min_support=int(args.min_validation_support),
            )
        accepted = bool(guard["accepted"])
        was_active = selected in state.active_routes
        if accepted:
            current_rows = candidate_rows
            memories = candidate_memories
            state.configuration = candidate["candidate_configuration"]
            state.active_routes = promote_route(state.active_routes, selected, arm=arm)
            route_outcome = "ACTION_ACCEPTED"
            if arm == ARM_DYNAMIC and not was_active:
                route_outcome = "ROUTE_PROMOTED_AND_ACTION_ACCEPTED"
        else:
            route_outcome = "REJECT_REVERT"
        route_event = {
            "round": round_no,
            "route": selected,
            "was_active": was_active,
            "active_after": selected in state.active_routes,
            "outcome": route_outcome,
            "guard": copy.deepcopy(guard),
        }
        state.route_events.append(route_event)
        usage = runtime.summarize_usage(directory)
        episode = {
            "round": round_no,
            "route": selected,
            "scope": candidate["scope"],
            "mechanism": candidate["mechanism"],
            "signature": candidate["signature"],
            "native_patch": copy.deepcopy(candidate["native_candidate"].patch),
            "target": candidate["target"].to_dict(),
            "was_active": was_active,
            "accepted": accepted,
            "outcome": route_outcome,
            "proposal_policy": copy.deepcopy(proposal_policy),
            "candidate_availability": copy.deepcopy(candidate_availability),
            "guard": guard,
            "executor": executor_receipt,
            "cost": {
                key: int(usage.get(key) or 0)
                for key in ("attempts", "prompt_tokens", "completion_tokens", "total_tokens")
            },
        }
        episodes = episodes + [episode]
        attempts.append({
            "round": round_no,
            "action": selected,
            "diff": attempt_diff,
            "delta": float(guard["mean_gain_pp"]) / 100.0,
            "accepted": accepted,
        })
        summary = {
            "round": round_no,
            "route": selected,
            "scope": candidate["scope"],
            "mechanism": candidate["mechanism"],
            "signature": candidate["signature"],
            "native_patch": copy.deepcopy(candidate["native_candidate"].patch),
            "target": candidate["target"].to_dict(),
            "accepted": accepted,
            "outcome": route_outcome,
            "proposal_policy": copy.deepcopy(proposal_policy),
            "candidate_availability": copy.deepcopy(candidate_availability),
            "guard": guard,
            "manager": decision,
            "f1_full" if uses_native_full(args) else "f1_non_future": score(
                current_rows
                if uses_native_full(args)
                else [row for row in current_rows if qid_of(row) not in future_qids]
            ),
            "memory_count": len(memories),
            "active_routes": list(state.active_routes),
            "state_sha256": stable_hash(state.to_dict()),
            "cost": episode["cost"],
        }
        write_checkpoint(
            directory,
            current_rows=current_rows,
            state=state,
            memories=memories,
            episodes=episodes,
            summary=summary,
        )
        trajectory.append(summary)
        save(arm_dir / "status.json", {
            "status": "running",
            "round": round_no,
            "stage": "round_complete",
            "route": selected,
            "outcome": route_outcome,
            "active_routes": list(state.active_routes),
        })
        harm_text = (
            f"harm_count={guard['harm_count']}"
            if uses_native_full(args)
            else f"harm_rate={guard['harm_rate']:.3f}"
        )
        print(
            f"arm={arm} R{round_no}/R{int(args.rounds)-1} route={selected} "
            f"gain={guard['mean_gain_pp']:+.3f}pp {harm_text} "
            f"outcome={route_outcome}",
            flush=True,
        )

    report = {
        "status": "completed",
        "protocol": protocol_name(args),
        "data_flow": str(args.data_flow),
        "arm": arm,
        "seed": int(args.seed),
        "model": str(args.model),
        "r0_full_f1": score(r0_rows),
        "committed_memory_count": len(memories),
        "final_active_routes": list(state.active_routes),
        "route_events": copy.deepcopy(state.route_events),
        "trajectory": trajectory,
        "actions_evaluated": len(episodes),
        "proposal_policy": {
            "dynamic_expansion_patience": int(args.dynamic_expansion_patience),
            "f9_global_patience": int(args.f9_global_patience),
        },
        "usage": runtime.summarize_usage(arm_dir),
    }
    if uses_native_full(args):
        if len(current_rows) != len(all_qids) or {qid_of(row) for row in current_rows} != all_qids:
            raise RuntimeError("native-full final rows do not match the complete QA pool")
        write_rows(arm_dir / "final/query_results.jsonl", current_rows)
        report.update({
            "split_performed": False,
            "full_population_count": len(current_rows),
            "full_population_qids_sha256": stable_hash(sorted(all_qids)),
            "final_full_f1": score(current_rows),
            "full_gain_pp": 100.0 * (score(current_rows) - score(r0_rows)),
            "final_full_category_f1": {
                category: score(
                    [row for row in current_rows if category_of(row) == category]
                )
                for category in sorted({category_of(row) for row in current_rows})
            },
        })
    else:
        future_dir = arm_dir / "future"
        final_memories, future_memory_receipts = replay_future_memory_actions(
            ctx=ctx,
            arm=arm,
            current_rows=current_rows,
            memories=memories,
            episodes=episodes,
            future_qids=future_qids,
        )
        future_qa = qa_subset(qa, future_qids)
        future_configs = configs_for_qa(state.configuration, future_qa)
        final_future_rows = runtime.memory_runtime.evaluate(
            arm=f"arm_{arm}",
            round_id=int(args.rounds),
            label="frozen_future_test",
            memories=final_memories,
            qa_items=future_qa,
            configs=future_configs,
            embedder=embedder,
            concurrency=int(args.concurrency),
            query_scoped=has_query_scoped_memories(final_memories),
        )
        final_rows = merge_target_rows(
            current_rows,
            final_future_rows,
            target_qids=future_qids,
        )
        r0_future = subset_by_qids(r0_rows, future_qids)
        category_f1 = {
            category: score(
                [row for row in final_future_rows if category_of(row) == category]
            )
            for category in sorted({category_of(row) for row in final_future_rows})
        }
        write_rows(future_dir / "query_results.jsonl", final_future_rows)
        save(future_dir / "memory_replay.json", future_memory_receipts)
        save(future_dir / "memory_snapshot.json", final_memories)
        write_rows(arm_dir / "final/query_results.jsonl", final_rows)
        report.update({
            "r0_future_f1": score(r0_future),
            "final_future_f1": score(final_future_rows),
            "future_gain_pp": 100.0 * (score(final_future_rows) - score(r0_future)),
            "secondary_final_full_f1": score(final_rows),
            "future_category_f1": category_f1,
            "future_evaluation_memory_count": len(final_memories),
            "future_memory_replay": future_memory_receipts,
        })
    save(arm_dir / "REPORT.json", report)
    save(arm_dir / "completed.json", {
        "status": "completed",
        "report_sha256": runtime.sha256(arm_dir / "REPORT.json"),
    })
    status = {
        "status": "completed",
        "final_active_routes": report["final_active_routes"],
    }
    if uses_native_full(args):
        status["final_full_f1"] = report["final_full_f1"]
    else:
        status["future_f1"] = report["final_future_f1"]
    save(arm_dir / "status.json", status)
    return report


def run_seed(args: argparse.Namespace, *, seed: int, output_root: Path) -> dict[str, Any]:
    predecessor = predecessor_status(args.predecessor_root)
    if not predecessor["ready"]:
        raise RuntimeError(f"predecessor experiment is not complete: {predecessor}")
    package = args.package_root.resolve()
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seed_args = copy.copy(args)
        seed_args.seed = int(seed)
        seed_args.output_root = output_root
        prm = load_prm()
        runtime = prm.configure_runtime(seed_args, output_root)
        qa = load(package / "inputs/locomo_qa.json")
        sessions = load(package / "inputs/locomo_sessions.json")
        memories_initial = load(package / "memory/M0.json")
        runtime.validate_inputs(qa, sessions, memories_initial, full=True)
        split_manifest = None
        population_manifest = None
        if uses_native_full(seed_args):
            population_manifest = full_population_manifest(qa, seed=int(seed))
            if population_manifest["qa_count"] != 1986:
                raise RuntimeError("native-full data flow requires exactly 1,986 QA rows")
            seed_args.full_population_manifest = population_manifest
            save(output_root / "full_population_manifest.json", population_manifest)
        else:
            split_manifest = build_split_manifest(
                qa, seed=int(seed), action_rounds=int(args.rounds) - 1
            )
            seed_args.split_manifest = split_manifest
            save(output_root / "split_manifest.json", split_manifest.to_dict())
        save(output_root / "predecessor_receipt.json", predecessor)

        if args.shared_r0_source is not None:
            prm.import_shared_r0(output_root, args.shared_r0_source, memories_initial)
        api_key = os.environ.get("OPENAI_API_KEY", "")
        base_url = os.environ.get("OPENAI_API_BASE", "")
        if not api_key or not base_url:
            raise RuntimeError("OPENAI_API_KEY and OPENAI_API_BASE are required")
        endpoint = runtime.endpoint_metadata(base_url, api_key)
        if str(args.model) not in endpoint["models"]:
            raise RuntimeError(
                f"served model mismatch: requested={args.model}, served={endpoint['models']}"
            )
        from sentence_transformers import SentenceTransformer

        embed_path = args.embed.resolve()
        embedder = SentenceTransformer(str(embed_path), device="cpu")
        witness = embedder.encode(["witness", "witness"], normalize_embeddings=True)
        cosine = float((witness[0] * witness[1]).sum())
        if abs(cosine - 1.0) > 1e-5:
            raise RuntimeError(f"embedding witness failed: cosine={cosine}")
        ctx = runtime.build_context(
            output_root / "shared_r0", embedder, qa, sessions, memories_initial
        )
        save(output_root / "status.json", {
            "status": "running", "stage": "shared_r0", "seed": int(seed)
        })
        expected = None if args.expected_r0_percent is None else float(args.expected_r0_percent)
        r0_rows, r0_theta, r0_memories = prm.ensure_shared_r0(
            ctx,
            output_root,
            qa,
            memories_initial,
            expected,
            float(args.r0_tolerance_pp),
        )
        reports: dict[str, dict[str, Any]] = {}
        selected_arms = parse_arm_order(args.arms)
        for arm in selected_arms:
            save(output_root / "status.json", {
                "status": "running",
                "stage": "arm",
                "arm": arm,
                "seed": int(seed),
                "r0_f1": score(r0_rows),
            })
            reports[arm] = run_arm(
                seed_args,
                arm=arm,
                output_root=output_root,
                package=package,
                embedder=embedder,
                qa=qa,
                sessions=sessions,
                r0_rows=r0_rows,
                r0_theta=r0_theta,
                r0_memories=r0_memories,
            )
        aggregate: dict[str, Any] = {
            "status": "completed",
            "protocol": protocol_name(seed_args),
            "data_flow": str(seed_args.data_flow),
            "seed": int(seed),
            "model": str(args.model),
            "selected_arms": list(selected_arms),
            "r0_f1": score(r0_rows),
            "endpoint": endpoint,
            "embedding": {"path": str(embed_path), "device": "cpu", "witness_cosine": cosine},
            "predecessor": predecessor,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        if uses_native_full(seed_args):
            assert population_manifest is not None
            aggregate.update({
                "split_performed": False,
                "full_population_manifest_sha256": population_manifest["sha256"],
                "full_population_count": population_manifest["qa_count"],
                "arms": {
                    arm: {
                        "final_full_f1": report["final_full_f1"],
                        "full_gain_pp": report["full_gain_pp"],
                        "final_active_routes": report["final_active_routes"],
                    }
                    for arm, report in reports.items()
                },
            })
        else:
            assert split_manifest is not None
            aggregate.update({
                "split_manifest_sha256": split_manifest.sha256,
                "arms": {
                    arm: {
                        "final_future_f1": report["final_future_f1"],
                        "future_gain_pp": report["future_gain_pp"],
                        "secondary_final_full_f1": report["secondary_final_full_f1"],
                        "final_active_routes": report["final_active_routes"],
                    }
                    for arm, report in reports.items()
                },
            })
        save(output_root / "REPORT.json", aggregate)
        save(output_root / "completed.json", {"status": "completed"})
        save(output_root / "status.json", aggregate)
        return aggregate


def parse_seeds(value: str) -> tuple[int, ...]:
    seeds = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if len(seeds) != len(set(seeds)) or not seeds:
        raise ValueError("--seeds must contain unique comma-separated integers")
    return seeds


def parse_arm_order(value: str) -> tuple[str, ...]:
    arms = tuple(item.strip() for item in value.split(",") if item.strip())
    if not arms:
        raise ValueError("--arms must select at least one arm")
    if len(arms) != len(set(arms)):
        raise ValueError(f"--arms contains duplicates: {value!r}")
    unsupported = [arm for arm in arms if arm not in ARM_ORDER]
    if unsupported:
        raise ValueError(
            f"--arms contains unsupported arms: {unsupported}; "
            f"expected a subset of {list(ARM_ORDER)}"
        )
    return arms


def run_seed_guarded(
    args: argparse.Namespace,
    *,
    seed: int,
    output_root: Path,
) -> dict[str, Any]:
    try:
        report = run_seed(args, seed=seed, output_root=output_root)
        (output_root / "FAILED.json").unlink(missing_ok=True)
        return report
    except Exception as exc:
        # The predecessor gate intentionally runs before output creation.  Do
        # not create a misleading failed run directory when that gate blocks.
        if output_root.exists():
            failure = {
                "status": "failed",
                "seed": int(seed),
                "error": f"{type(exc).__name__}: {exc}",
                "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            save(output_root / "FAILED.json", failure)
            save(output_root / "status.json", failure)
        raise


def run_all(args: argparse.Namespace) -> None:
    report = run_seed_guarded(
        args, seed=int(args.seed), output_root=args.output_root
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def run_seeds(args: argparse.Namespace) -> None:
    seeds = parse_seeds(args.seeds)
    if len(seeds) < 2:
        raise ValueError("run-seeds requires at least two seeds")
    if args.shared_r0_source is not None:
        raise ValueError(
            "--shared-r0-source is not allowed for run-seeds; each seed must create its own R0"
        )
    predecessor = predecessor_status(args.predecessor_root)
    if not predecessor["ready"]:
        raise RuntimeError(f"predecessor experiment is not complete: {predecessor}")
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    save(root / "status.json", {
        "status": "running",
        "stage": "seed",
        "seeds": list(seeds),
        "model": str(args.model),
    })
    reports: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        seed_root = root / f"seed_{seed}"
        completed_path = seed_root / "completed.json"
        report_path = seed_root / "REPORT.json"
        if completed_path.exists() and report_path.exists():
            completed = load(completed_path)
            completed_report = load(report_path)
            if (
                completed.get("status") == "completed"
                and completed_report.get("status") == "completed"
                and int(completed_report.get("seed")) == int(seed)
                and str(completed_report.get("model")) == str(args.model)
            ):
                reports[str(seed)] = completed_report
                continue
        save(root / "status.json", {
            "status": "running",
            "stage": "seed",
            "seed": seed,
            "completed_seeds": [int(value) for value in reports],
            "seeds": list(seeds),
            "model": str(args.model),
        })
        try:
            reports[str(seed)] = run_seed_guarded(
                args,
                seed=seed,
                output_root=seed_root,
            )
        except Exception as exc:
            failure = {
                "status": "failed",
                "stage": "seed",
                "seed": seed,
                "completed_seeds": [int(value) for value in reports],
                "error": f"{type(exc).__name__}: {exc}",
                "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            save(root / "FAILED.json", failure)
            save(root / "status.json", failure)
            raise
    aggregate = {
        "status": "completed",
        "protocol": protocol_name(args),
        "data_flow": str(args.data_flow),
        "seeds": list(seeds),
        "model": str(args.model),
        "reports": reports,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    save(root / "REPORT.json", aggregate)
    save(root / "completed.json", {"status": "completed"})
    save(root / "status.json", aggregate)
    (root / "FAILED.json").unlink(missing_ok=True)
    print(json.dumps(aggregate, ensure_ascii=False, indent=2), flush=True)


def preflight(args: argparse.Namespace) -> None:
    package = args.package_root.resolve()
    qa = load(package / "inputs/locomo_qa.json")
    sessions = load(package / "inputs/locomo_sessions.json")
    memories = load(package / "memory/M0.json")
    if (len(qa), len(sessions), len(memories)) != (1986, 272, 5149):
        raise RuntimeError(
            f"unexpected inputs qa={len(qa)} sessions={len(sessions)} memories={len(memories)}"
        )
    from evolvemem.evolution import weak_initial_config

    theta = asdict(weak_initial_config())
    load_prm().assert_r0_theta(theta)
    manifest = None
    population_manifest = None
    if uses_native_full(args):
        population_manifest = full_population_manifest(qa, seed=int(args.seed))
        if population_manifest["qa_count"] != 1986:
            raise RuntimeError("native-full data flow requires exactly 1,986 QA rows")
        train_qa = qa
    else:
        manifest = build_split_manifest(
            qa, seed=int(args.seed), action_rounds=int(args.rounds) - 1
        )
        split_conversations = {
            split: {
                conversation
                for conversation, assigned in manifest.conversation_to_split.items()
                if assigned == split
            }
            for split in ("evolution_train", "promotion_validation", "future_test")
        }
        if any(
            split_conversations[left] & split_conversations[right]
            for left, right in (
                ("evolution_train", "promotion_validation"),
                ("evolution_train", "future_test"),
                ("promotion_validation", "future_test"),
            )
        ):
            raise RuntimeError("conversation leakage in split manifest")
        train_qa = qa_subset(qa, manifest.qids("evolution_train"))
    smoke_rows = [
        {
            "qid": qid_of(item),
            "category": category_of(item),
            "f1": (int(category_of(item)) % 5) / 10.0,
        }
        for item in train_qa
    ]
    smoke_candidates = {
        "retrieval": ActionCandidate(
            action_id="preflight-retrieval",
            source="preflight",
            patch={"semantic_top_k": 1, "fusion_mode": "rrf"},
            resulting_config={},
            native_rank=0,
            native_score=0.0,
            provenance="provider_free_preflight",
        ),
        "harness": ActionCandidate(
            action_id="preflight-harness",
            source="preflight",
            patch={"answer_style": "concise"},
            resulting_config={},
            native_rank=0,
            native_score=0.0,
            provenance="provider_free_preflight",
        ),
        "memory": memory_action_candidate(
            "preflight-memory",
            operation="ADD",
            payload={"reason": "provider-free route binding smoke"},
            source="preflight",
        ),
    }
    smoke_state = LiveArmState.initial(ARM_DYNAMIC, theta)
    smoke_routes: list[str] = []
    for route_key in ALL_ROUTE_KEYS:
        route = route_by_key(route_key)
        target = target_for_route(route_key, qa_items=qa, train_rows=smoke_rows)
        materialized, actions = bind_and_apply(
            smoke_state.configuration,
            route_key=route_key,
            candidate=smoke_candidates[route.mechanism],
            target=target,
        )
        if not actions:
            raise RuntimeError(f"route did not materialize an action: {route_key}")
        configs = configs_for_qa(materialized, qa[:2])
        if len(configs) != 2:
            raise RuntimeError(f"route did not materialize native configs: {route_key}")
        smoke_routes.append(route_key)
    predecessor = (
        predecessor_status(args.predecessor_root)
        if args.predecessor_root is not None
        else {"ready": None, "reason": "not_checked"}
    )
    result = {
        "status": "PREFLIGHT_PASS",
        "provider_calls": 0,
        "protocol": protocol_name(args),
        "data_flow": str(args.data_flow),
        "qa": len(qa),
        "sessions": len(sessions),
        "memories": len(memories),
        "model": str(args.model),
        "selected_arms": list(parse_arm_order(args.arms)),
        "arms": {
            ARM_DYNAMIC: {
                "initial": list(initial_active_routes(ARM_DYNAMIC)),
                "discoverable": list(ALL_ROUTE_KEYS),
                "initially_eligible": list(proposal_eligibility(
                    ARM_DYNAMIC,
                    active_routes=initial_active_routes(ARM_DYNAMIC),
                    episodes=[],
                    dynamic_expansion_patience=int(args.dynamic_expansion_patience),
                    f9_global_patience=int(args.f9_global_patience),
                )["eligible_routes"]),
            },
            ARM_FULL9: {
                "initial": list(initial_active_routes(ARM_FULL9)),
                "discoverable": list(ALL_ROUTE_KEYS),
                "initially_eligible": list(proposal_eligibility(
                    ARM_FULL9,
                    active_routes=initial_active_routes(ARM_FULL9),
                    episodes=[],
                    dynamic_expansion_patience=int(args.dynamic_expansion_patience),
                    f9_global_patience=int(args.f9_global_patience),
                )["eligible_routes"]),
            },
        },
        "proposal_policy": {
            "dynamic_expansion_patience": int(args.dynamic_expansion_patience),
            "f9_global_patience": int(args.f9_global_patience),
        },
        "route_count": len(ALL_ROUTE_KEYS),
        "route_binding_smoke": smoke_routes,
        "rounds": int(args.rounds),
        "action_evaluations": int(args.rounds) - 1,
        "seeds": list(parse_seeds(args.seeds)),
        "predecessor": predecessor,
    }
    if uses_native_full(args):
        assert population_manifest is not None
        result.update({
            "split_performed": False,
            "full_population_count": population_manifest["qa_count"],
            "full_population_qids_sha256": population_manifest["qid_sha256"],
            "full_population_manifest_sha256": population_manifest["sha256"],
            "diagnosis_qid_count": len(train_qa),
            "acceptance_population": "all_1986_qids",
        })
    else:
        assert manifest is not None
        result.update({
            "split_manifest_sha256": manifest.sha256,
            "split_qid_counts": {
                split: len(manifest.qids(split))
                for split in ("evolution_train", "promotion_validation", "future_test")
            },
        })
    print(json.dumps(result, ensure_ascii=False, indent=2))


def print_status(args: argparse.Namespace) -> None:
    path = args.output_root.resolve() / "status.json"
    if not path.exists():
        raise FileNotFoundError(path)
    print(json.dumps(load(path), ensure_ascii=False, indent=2))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("command", choices=("preflight", "run-all", "run-seeds", "status"))
    result.add_argument("--package-root", type=Path, required=True)
    result.add_argument("--embed", type=Path, required=True)
    result.add_argument("--output-root", type=Path)
    result.add_argument("--predecessor-root", type=Path)
    result.add_argument(
        "--key-file",
        type=Path,
        default=Path("__env_only_key_file_does_not_exist__.yaml"),
    )
    result.add_argument("--model", default=MODEL)
    result.add_argument(
        "--data-flow",
        choices=(DATA_FLOW_SPLIT, DATA_FLOW_NATIVE_FULL),
        default=DATA_FLOW_SPLIT,
        help=(
            "split uses train/validation/future; native_full uses the complete "
            "1,986-QA pool for every native evolution decision"
        ),
    )
    result.add_argument("--seed", type=int, default=SEED)
    result.add_argument(
        "--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS)
    )
    result.add_argument("--arms", default=",".join(ARM_ORDER))
    result.add_argument("--rounds", type=int, default=ROUNDS)
    result.add_argument("--concurrency", type=int, default=CONCURRENCY)
    result.add_argument("--sg-locator-concurrency", type=int, default=SG_LOCATOR_CONCURRENCY)
    result.add_argument("--sg-extraction-concurrency", type=int, default=SG_EXTRACTION_CONCURRENCY)
    result.add_argument("--sg-extraction-batch-size", type=int, default=SG_EXTRACTION_BATCH_SIZE)
    result.add_argument("--max-harm-rate", type=float, default=MAX_HARM_RATE)
    result.add_argument("--min-validation-support", type=int, default=MIN_VALIDATION_SUPPORT)
    result.add_argument(
        "--dynamic-expansion-patience",
        type=int,
        default=DYNAMIC_EXPANSION_PATIENCE,
        help=(
            "Arm D exposes inactive route proposals after this many consecutive "
            "rejected actions (default: 2)"
        ),
    )
    result.add_argument(
        "--f9-global-patience",
        type=int,
        default=F9_GLOBAL_PATIENCE,
        help=(
            "Arm F9 unlocks category/query proposals after this many consecutive "
            "rejected global actions (default: 2)"
        ),
    )
    result.add_argument("--repair-cap", type=int, default=REPAIR_CAP, help=argparse.SUPPRESS)
    result.add_argument("--shared-r0-source", type=Path)
    result.add_argument("--expected-r0-percent", type=float)
    result.add_argument("--r0-tolerance-pp", type=float, default=0.05)
    result.add_argument("--resume", action="store_true")
    return result


def main() -> None:
    args = parser().parse_args()
    parse_arm_order(args.arms)
    if not 2 <= int(args.rounds) <= 8:
        raise ValueError("--rounds must be in [2, 8]")
    if not 1 <= int(args.concurrency) <= 64:
        raise ValueError("--concurrency must be in [1, 64]")
    if not 0.0 <= float(args.max_harm_rate) <= 1.0:
        raise ValueError("--max-harm-rate must be in [0, 1]")
    if int(args.min_validation_support) < 1:
        raise ValueError("--min-validation-support must be positive")
    if int(args.dynamic_expansion_patience) < 1:
        raise ValueError("--dynamic-expansion-patience must be positive")
    if int(args.f9_global_patience) < 1:
        raise ValueError("--f9-global-patience must be positive")
    for value in (
        args.sg_locator_concurrency,
        args.sg_extraction_concurrency,
        args.sg_extraction_batch_size,
    ):
        if not 1 <= int(value) <= 64:
            raise ValueError("SG concurrency/batch arguments must be in [1, 64]")
    if args.command == "preflight":
        preflight(args)
        return
    if args.output_root is None:
        raise ValueError("--output-root is required")
    if args.command in {"run-all", "run-seeds"} and args.predecessor_root is None:
        raise ValueError("--predecessor-root is required for launch")
    if args.command == "status":
        print_status(args)
    elif args.command == "run-all":
        run_all(args)
    else:
        run_seeds(args)


if __name__ == "__main__":
    main()
