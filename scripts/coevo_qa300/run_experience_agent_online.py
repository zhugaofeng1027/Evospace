#!/usr/bin/env python3
"""Online QA300 seven-transition experience-agent arm.

The runner is resumable at completed round boundaries. It intentionally reuses
the established QA300 theta and scoped-memory operators; only dimension choice
and dimension-specific guards are new.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import re
import statistics
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("E3_TRANSCRIPT_LOCATOR", "1")
os.environ.setdefault("E3_TRANSCRIPT_SUPPLEMENTS", "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/coevo_qa300")]

import run_quick_a1_a3 as q
import run_staged_a1r2_m as mstep

RUN_NAME = os.environ.get("EXPERIENCE_AGENT_RUN_NAME", "experience_agent_online_20260914")
if not re.fullmatch(r"[A-Za-z0-9_.-]+", RUN_NAME):
    raise ValueError("EXPERIENCE_AGENT_RUN_NAME must be a safe directory name")
OUT = ROOT / "experiments/coevo_qa300" / RUN_NAME
_prereg_value = os.environ.get(
    "EXPERIENCE_AGENT_PREREG",
    "experiments/coevo_qa300/EXPERIENCE_AGENT_ONLINE_PREREGISTRATION.md",
)
PREREG = Path(_prereg_value)
if not PREREG.is_absolute():
    PREREG = ROOT / PREREG
BOOK_DIR = ROOT / "experiments/coevo_qa300/experience_book_offline_20260914"
BOOK = BOOK_DIR / "experience_book.json"
EPISODES = BOOK_DIR / "episodes.jsonl"
LOO = BOOK_DIR / "loo_backtest.json"
REJECTION = BOOK_DIR / "rejection_aware_loo_backtest.json"
SUBSET = ROOT / "refine-logs/subset_ablation_20260910_v3"
M0_PATH = ROOT / "refine-logs/repair_strategy_step0_v2_20260907/inputs/M0.json"
R0_PATH = ROOT / os.environ.get(
    "EXPERIENCE_AGENT_R0_PATH",
    "experiments/coevo_qa300/quick_r0_minimal_20260912/rounds/r0/eval.jsonl",
)
ADAPTIVE = ROOT / "experiments/coevo_qa300/qa300_seven_round_20260912/seed_20260910/adaptive/completed.json"
SEED = int(os.environ.get("EXPERIENCE_AGENT_SEED", "20260910"))
MODEL = "qwen3.6-flash"
POLICY = os.environ.get("EXPERIENCE_AGENT_POLICY", "v1")
FRESH_R0 = os.environ.get("EXPERIENCE_AGENT_FRESH_R0", "0") == "1"
ROUNDS = 8
THETA_CATEGORY_FLOOR = -0.05
SUBSTANTIVE_REJECT_PP = -0.3
MEMORY_PRIORS = [3.757170018, 1.178399397, 0.736449730, 0.510366072]

GLOBAL_KEYS = {
    "enable_answer_verification", "fusion_mode", "keyword_top_k", "semantic_top_k",
    "structured_top_k", "max_context", "weight_semantic", "weight_keyword",
    "weight_structured", "enable_intent_planning", "enable_entity_swap",
    "enable_query_decomposition", "enable_coverage_reflection", "enable_kg_expansion",
}

COHERENT_RETRIEVAL_KEYS = {
    "enable_answer_verification", "fusion_mode", "keyword_top_k", "semantic_top_k",
    "structured_top_k", "max_context", "weight_semantic", "weight_keyword",
    "weight_structured",
}


def load(path: Path):
    return json.loads(path.read_text())


def rows(path: Path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def action_family(components: list[str]) -> str:
    cat = any(x.startswith("locomo_cat") or x == "per_category_overrides" for x in components)
    glob = any(x in GLOBAL_KEYS for x in components)
    if cat and glob:
        return "mixed_global_category"
    if cat:
        return "category"
    if glob:
        return "global"
    return "unknown"


def parse_json_object(text: str) -> dict:
    text = text.strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("manager output is not an object")
    return value


def validate_manager_payload(decision: dict, state: dict) -> None:
    if decision.get("selected_dimension") not in {"theta", "memory"}:
        raise ValueError("invalid manager dimension")
    if not isinstance(decision.get("evidence_ids"), list) or not isinstance(decision.get("rationale"), str):
        raise ValueError("invalid manager evidence/rationale")
    if not isinstance(decision.get("stop_recommended"), bool):
        raise ValueError("invalid manager stop flag")
    if not isinstance(decision.get("expected_gain_pp"), (int, float)):
        raise ValueError("invalid manager expected gain")
    if decision["selected_dimension"] == "theta" and not state["theta_prior"].get("available", True):
        raise ValueError("manager selected unavailable theta dimension")
    if decision["selected_dimension"] == "memory" and not state["memory_prior"]["available"]:
        raise ValueError("manager selected unavailable memory dimension")


def compact_experience() -> dict:
    book = load(BOOK)
    return {
        "rules": [{"id": x["id"], "rule": x["rule"], "status": x["status"]} for x in book["rules"]],
        "calibrated_numbers": book["calibrated_numbers"],
        "negative_trials": [{"trial_id": x["trial_id"], "status": x["status"], "observation": x["observation"]}
                            for x in book["negative_and_refuted_trials"]],
        "claim_boundary": book["agent_readiness"],
    }


def rejected_theta_trials(online_history: list[dict]) -> list[dict]:
    """Return actual rejected theta trials, including component-option trials."""
    rejected: list[dict] = []
    for record in online_history:
        if record.get("action") != "theta":
            continue
        trials = (record.get("details") or {}).get("theta_trials") or []
        if trials:
            for trial in trials:
                if trial.get("evaluated") and not trial.get("guard_pass", False):
                    rejected.append({
                        "round": record.get("round"),
                        "components": trial.get("components") or [],
                        "signature": trial.get("signature"),
                        "realized_gain_pp": float(trial.get("candidate_gain_pp", 0.0)),
                    })
        elif not record.get("accepted"):
            raw_gain = ((record.get("details") or {}).get("gain"))
            rejected.append({
                "round": record.get("round"),
                "components": record.get("components") or [],
                "signature": record.get("signature"),
                "realized_gain_pp": 100.0 * float(raw_gain) if raw_gain is not None else float(record.get("realized_gain_pp", 0.0)),
            })
    return rejected


def action_prior(delta: dict, online_history: list[dict]) -> dict:
    components = sorted(delta)
    signature = "|".join(components) or "empty"
    fam = action_family(components)
    episodes = [json.loads(x) for x in EPISODES.read_text().splitlines() if x.strip()]
    full_theta = [x for x in episodes if x["dataset"] == "locomo_full" and x["phase"] == "theta"]
    exact = [x["reward"]["gain_pp"] for x in full_theta if x["action_signature"] == signature]
    values = exact
    source = "exact_signature"
    if not values:
        values = [x["reward"]["gain_pp"] for x in full_theta if x["dimension"] == fam]
        source = "family_fallback"
    base = statistics.fmean(values) if values else -999.0
    rejected = rejected_theta_trials(online_history)
    overlapping = [x for x in rejected if set(components).intersection(x.get("components") or [])]
    rejected_components = set().union(*(set(x.get("components") or []) for x in overlapping)) if overlapping else set()
    overlap = len(set(components).intersection(rejected_components)) / max(1, len(components))
    reject_mean = statistics.fmean(x["realized_gain_pp"] for x in overlapping) if overlapping else None
    adjusted = source == "family_fallback" and overlap >= 0.5 and reject_mean is not None and reject_mean <= SUBSTANTIVE_REJECT_PP
    predicted = min(base, reject_mean) if adjusted else base
    exact_rejected_before = any(x.get("signature") == signature for x in rejected)
    available = bool(components)
    unavailable_reason = None
    if POLICY == "component_guard_v2" and exact_rejected_before:
        available = False
        predicted = -999.0
        unavailable_reason = "exact signature was already rejected in this rollout"
    return {
        "components": components, "signature": signature, "family": fam,
        "source": source, "support_n": len(values), "base_gain_pp": base,
        "prior_rejected_rounds": [x["round"] for x in overlapping],
        "rejected_component_overlap": overlap, "prior_reject_mean_gain_pp": reject_mean,
        "rejection_adjustment_active": adjusted, "predicted_gain_pp": predicted,
        "exact_rejected_before": exact_rejected_before,
        "available": available, "unavailable_reason": unavailable_reason,
    }


def theta_options(theta: dict, proposal: dict, delta: dict, online_history: list[dict]) -> list[dict]:
    """Build preregistered coherent/atomic theta options for component_guard_v2."""
    keys = sorted(delta)
    if POLICY != "component_guard_v2" or len(keys) <= 1:
        groups = [keys]
    else:
        retrieval = [key for key in keys if key in COHERENT_RETRIEVAL_KEYS]
        groups = [retrieval] if retrieval else []
        groups.extend([[key] for key in keys if key not in COHERENT_RETRIEVAL_KEYS])
    options = []
    for index, group in enumerate(groups, 1):
        option_delta = {key: delta[key] for key in group}
        candidate_theta = copy.deepcopy(theta)
        for key in group:
            candidate_theta[key] = proposal[key]
        prior = action_prior(option_delta, online_history)
        options.append({
            "option_id": f"option_{index:02d}",
            "candidate_theta": candidate_theta,
            "delta": option_delta,
            "prior": prior,
        })
    return options


def aggregate_theta_prior(options: list[dict]) -> dict:
    available = [option for option in options if option["prior"].get("available", True)]
    if not available:
        return {
            "available": False, "predicted_gain_pp": -999.0, "components": [],
            "signature": "none_available", "family": "none", "source": "component_guard_v2",
            "options": [{**option["prior"], "option_id": option["option_id"]} for option in options],
        }
    best = max(available, key=lambda option: float(option["prior"]["predicted_gain_pp"]))
    return {
        **best["prior"],
        "available": True,
        "source": "best_available_component_prior",
        "options": [{**option["prior"], "option_id": option["option_id"]} for option in options],
    }


def memory_prior(memory_steps: int, memory_stopped: bool) -> dict:
    if memory_stopped:
        return {"available": False, "memory_step": memory_steps + 1, "predicted_gain_pp": -999.0, "reason": "prior memory step had zero hits"}
    i = min(memory_steps, len(MEMORY_PRIORS) - 1)
    return {"available": True, "memory_step": memory_steps + 1, "predicted_gain_pp": MEMORY_PRIORS[i],
            "source": f"three-seed scoped_memory_repair_r{i+1} mean"}


def manager_decision(ctx, rd: Path, state: dict) -> dict:
    completed = rd / "manager_decision.json"
    if completed.exists():
        saved = load(completed)
        validate_manager_payload(saved["parsed"], saved["state"])
        return saved["parsed"]
    allowed_dimensions = []
    if state["theta_prior"].get("available", True):
        allowed_dimensions.append("theta")
    if state["memory_prior"]["available"]:
        allowed_dimensions.append("memory")
    if not allowed_dimensions:
        raise ValueError("manager called with no available dimension")
    prompt = {
        "role": "You manage a self-evolution loop using a frozen, sourced experience book.",
        "task": "Choose exactly one available dimension for this transition. Optimize expected paired F1 gain while respecting negative experience and rejection history. Do not claim counterfactual certainty. Keep rationale under 60 words.",
        "allowed_dimensions": allowed_dimensions,
        "disabled_dimensions": {"answer_side": "T4 FAIL", "pin_existing": "T5 FAIL"},
        "state": state,
        "experience": compact_experience(),
        "output_schema": {"selected_dimension": "theta|memory", "expected_gain_pp": "number",
                          "evidence_ids": ["R1"], "rationale": "string", "stop_recommended": "boolean"},
    }
    prior_log = rd / "manager" / "requests" / "provider_attempts.jsonl"
    prior_outputs = []
    if prior_log.exists():
        prior_outputs = [x.get("output") for x in rows(prior_log) if x.get("event") == "finish" and x.get("success") and x.get("output")]
    if prior_outputs:
        raw = prior_outputs[-1]
    else:
        llm = ctx.api(rd / "manager" / "requests", 3, 0.0)
        raw = llm([
            {"role": "system", "content": "Return one valid JSON object only. Never add markdown."},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ], 512, 0.0)
    (rd / "manager_raw_response.txt").write_text(raw)
    parse_error = None
    try:
        decision = parse_json_object(raw)
        validate_manager_payload(decision, state)
    except (json.JSONDecodeError, ValueError) as exc:
        parse_error = f"{type(exc).__name__}: {exc}"
        q.save(rd / "manager_parse_failure.json", {"error": parse_error, "raw_sha256": hashlib.sha256(raw.encode()).hexdigest()})
        allowed = allowed_dimensions
        repair_prompt = {
            "task": "Repair the malformed and internally inconsistent manager response below. Reconcile it using the frozen state. Select only an available dimension. Preserve the intended scientific choice; do not invent a third option.",
            "available_dimensions": allowed,
            "theta_predicted_gain_pp": state["theta_prior"]["predicted_gain_pp"],
            "memory_prior": state["memory_prior"],
            "original_response": raw,
            "output_schema": {"selected_dimension": "theta|memory", "expected_gain_pp": "number",
                              "evidence_ids": ["rule id"], "rationale": "at most 60 words", "stop_recommended": "boolean"},
        }
        repair_llm = ctx.api(rd / "manager_repair" / "requests", 3, 0.0)
        repaired_raw = repair_llm([
            {"role": "system", "content": "Return one compact valid JSON object only. No markdown. Escape all strings."},
            {"role": "user", "content": json.dumps(repair_prompt, ensure_ascii=False)},
        ], 512, 0.0)
        (rd / "manager_repaired_raw_response.txt").write_text(repaired_raw)
        decision = parse_json_object(repaired_raw)
        validate_manager_payload(decision, state)
        q.save(rd / "manager_recovery.json", {"original_error": parse_error,
                                               "original_raw_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                                               "repaired_raw_sha256": hashlib.sha256(repaired_raw.encode()).hexdigest(),
                                               "repaired": decision})
    q.save(rd / "manager_decision.json", {"state": state, "raw_response": raw, "parsed": decision,
                                           "recovered_after_parse_failure": parse_error is not None})
    return decision


def diagnose_proposal(ctx, rd: Path, current: list[dict], memories: list[dict], theta: dict, history: list[dict]):
    saved = rd / "theta_proposal.json"
    if saved.exists() and (rd / "diagnosis.json").exists():
        value = load(saved)
        return value["proposed_theta"], value["delta"]
    from evolvemem.diagnosis import MemoryDiagnostics
    diagnostics = MemoryDiagnostics(ctx.api(rd / "diagnosis" / "requests", 10, 0.0))
    report = diagnostics.diagnose([q.qaresult(x) for x in current], memories, benchmark_name="locomo",
                                  current_config=theta, attempt_history=history)
    q.save(rd / "diagnosis.json", q.asdict(report))
    proposer = MemoryDiagnostics(ctx.api(rd / "diagnosis_proposal" / "requests", 10, 0.0))
    proposal = proposer.suggest_config_update(report, theta, benchmark="locomo", max_changes=2)
    delta = {k: [theta.get(k), v] for k, v in proposal.items() if theta.get(k) != v}
    q.save(rd / "theta_proposal.json", {"delta": delta, "proposed_theta": proposal,
                                         "diagnosis_failure_categories": report.category_weaknesses})
    return proposal, delta


def category_deltas(before: list[dict], after: list[dict]) -> dict[str, float]:
    old = {x["qid"]: x for x in before}
    cats = sorted({int(x["category"]) for x in after})
    return {str(c): statistics.fmean(float(x["f1"]) - float(old[x["qid"]]["f1"]) for x in after if int(x["category"]) == c) for c in cats}


def usage(path: Path):
    from table4_qa300.components import summarize_usage
    return summarize_usage(path)


def prepare() -> None:
    required = [PREREG, BOOK, EPISODES, LOO, REJECTION, M0_PATH,
                SUBSET / "locomo_qa.json", SUBSET / "locomo_sessions.json", ADAPTIVE,
                Path(__file__).resolve(), ROOT / "scripts/coevo_qa300/run_qa300_seven_round.py",
                ROOT / "scripts/coevo_qa300/run_staged_a1r2_m.py"]
    if not FRESH_R0:
        required.append(R0_PATH)
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    m0 = load(M0_PATH)
    r0 = rows(R0_PATH) if not FRESH_R0 else None
    if (r0 is not None and len(r0) != 300) or len(m0) != 5149:
        raise RuntimeError("unexpected frozen start")
    manifest = {
        "experiment": f"qa300_experience_agent_online_{POLICY}", "run_name": RUN_NAME,
        "prepared_at": time.time(),
        "seed": SEED, "model": MODEL, "temperature": 0.0,
        "policy": POLICY, "fresh_r0": FRESH_R0,
        "source_f1": q.score(r0) if r0 is not None else None,
        "source_memory_count": len(m0),
        "files": {str(p.relative_to(ROOT)): sha256(p) for p in required},
        "provider_calls_before_prepare": 0,
    }
    q.save(OUT / "freeze_manifest.json", manifest)
    q.save(OUT / "manager_experience_view.json", compact_experience())
    q.save(OUT / "status.json", {"status": "prepared", "round": 0, "stage": "awaiting_launch", "time": time.time()})
    print(json.dumps({"status": "prepared", "run_name": RUN_NAME, "seed": SEED,
                      "policy": POLICY, "fresh_r0": FRESH_R0,
                      "source_f1": manifest["source_f1"], "files": len(required)}, indent=2))


def verify_freeze():
    manifest = load(OUT / "freeze_manifest.json")
    for rel, expected in manifest["files"].items():
        actual = sha256(ROOT / rel)
        if actual != expected:
            amendment_path = OUT / "RECOVERY_AMENDMENT.json"
            amendment = load(amendment_path) if amendment_path.exists() else {}
            allowed = amendment.get("allowed_runner_hash_transition") or {}
            if not (rel == "scripts/coevo_qa300/run_experience_agent_online.py"
                    and allowed.get("before") == expected and allowed.get("after") == actual):
                raise RuntimeError("freeze mismatch: " + rel)
    return manifest


def run() -> None:
    import fcntl
    from evolvemem.evolution import weak_initial_config
    from sentence_transformers import SentenceTransformer
    import run_frozen_memory_mechanism_ablation as base

    verify_freeze()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        qa = load(SUBSET / "locomo_qa.json")
        sessions = load(SUBSET / "locomo_sessions.json")
        embed = SentenceTransformer(str(base.EMBED), device="cpu")
        witness = embed.encode(["witness", "witness"], normalize_embeddings=True)
        if abs(float((witness[0] * witness[1]).sum()) - 1.0) > 1e-5:
            raise RuntimeError("embedding witness failed")
        initial_memories = copy.deepcopy(load(M0_PATH))
        mstep.SEED = SEED
        ctx = mstep.context(OUT, embed, qa, sessions, initial_memories)
        ctx.seed = SEED
        complete_rounds = []
        for rr in range(ROUNDS):
            if (OUT / f"rounds/r{rr}/summary.json").exists() and (OUT / f"rounds/r{rr}/eval.jsonl").exists():
                complete_rounds.append(rr)
            else:
                break
        last_complete = max(complete_rounds) if complete_rounds else -1
        if last_complete >= 0:
            current = rows(OUT / f"rounds/r{last_complete}/eval.jsonl")
            theta = load(OUT / f"rounds/r{last_complete}/theta.json") if (OUT / f"rounds/r{last_complete}/theta.json").exists() else q.asdict(weak_initial_config())
            memories = (load(OUT / f"rounds/r{last_complete}/memory_snapshot.json")
                        if (OUT / f"rounds/r{last_complete}/memory_snapshot.json").exists() else copy.deepcopy(load(M0_PATH)))
            trajectory = [load(OUT / f"rounds/r{rr}/summary.json") for rr in complete_rounds]
            history = load(OUT / "decision_history.json") if (OUT / "decision_history.json").exists() else []
            memory_steps = sum(x.get("action") == "memory" for x in history)
            memory_rows = [x for x in history if x.get("action") == "memory"]
            memory_stopped = bool(memory_rows and memory_rows[-1].get("details", {}).get("memory_stopped_after_zero_hit"))
            print(f"EXPERIENCE_AGENT resume from completed R{last_complete}; no prior round is re-executed", flush=True)
        else:
            memories = initial_memories
            theta = q.asdict(weak_initial_config())
            history = []
            memory_steps = 0
            memory_stopped = False
            if FRESH_R0:
                q.save(OUT / "status.json", {"status": "running", "round": 0,
                                               "stage": "fresh_r0_evaluation", "time": time.time()})
                current = q.eval_phase(ctx, "rounds/r0/baseline_eval", memories, qa, theta, None)
            else:
                current = rows(R0_PATH)
            trajectory = [{"round": 0, "f1": q.score(current), "action": "baseline", "memory_count": len(memories)}]
            r0d = OUT / "rounds/r0"; r0d.mkdir(parents=True, exist_ok=True)
            q.write_rows(r0d / "eval.jsonl", current); q.save(r0d / "theta.json", theta)
            q.save(r0d / "memory_snapshot.json", memories); q.save(r0d / "summary.json", trajectory[0])
            last_complete = 0
        if last_complete >= ROUNDS - 1:
            print("EXPERIENCE_AGENT already complete", flush=True)
            return

        for r in range(last_complete + 1, ROUNDS):
            rd = OUT / f"rounds/r{r}"; rd.mkdir(parents=True, exist_ok=True)
            q.save(OUT / "status.json", {"status": "running", "round": r, "stage": "diagnosis", "time": time.time(), "f1": q.score(current)})
            proposal, delta = diagnose_proposal(ctx, rd, current, memories, theta, history)
            candidate_options = theta_options(theta, proposal, delta, history)
            theta_prior = aggregate_theta_prior(candidate_options)
            q.save(rd / "theta_options.json", {
                "policy": POLICY,
                "options": [{"option_id": x["option_id"], "delta": x["delta"], "prior": x["prior"]}
                            for x in candidate_options],
                "aggregate_prior": theta_prior,
            })
            mem_prior = memory_prior(memory_steps, memory_stopped)
            residual = len(q.eligible_targets(qa, current))
            state = {
                "round": r, "incumbent_f1_percent": 100 * q.score(current),
                "residual_non_cat5_zero": residual, "theta_prior": theta_prior,
                "memory_prior": mem_prior, "memory_steps_completed": memory_steps,
                "online_history": history,
            }
            available_predictions = []
            if theta_prior.get("available", True):
                available_predictions.append(theta_prior["predicted_gain_pp"])
            if mem_prior["available"]:
                available_predictions.append(mem_prior["predicted_gain_pp"])
            if not available_predictions:
                decision = {
                    "selected_dimension": "none", "expected_gain_pp": -999.0,
                    "evidence_ids": ["R10"],
                    "rationale": "All theta options were previously rejected and memory stopped after zero hits.",
                    "stop_recommended": True,
                }
                q.save(rd / "manager_decision.json", {"state": state, "raw_response": None,
                                                        "parsed": decision, "deterministic_no_action_stop": True})
                for hold_round in range(r, ROUNDS):
                    hold_dir = OUT / f"rounds/r{hold_round}"; hold_dir.mkdir(parents=True, exist_ok=True)
                    q.write_rows(hold_dir / "eval.jsonl", current); q.save(hold_dir / "theta.json", theta)
                    q.save(hold_dir / "memory_snapshot.json", memories)
                    hold = {"round": hold_round, "action": "stop_hold", "components": [], "signature": "stop_hold",
                            "predicted_gain_pp": -999.0, "realized_gain_pp": 0.0, "accepted": True,
                            "manager": decision if hold_round == r else {"inherited_from_stop_round": r},
                            "details": {"reason": "no preregistered non-repeated action remains"}}
                    history.append(hold)
                    summary = {"round": hold_round, "f1": q.score(current), "memory_count": len(memories), **hold}
                    q.save(hold_dir / "summary.json", summary); trajectory.append(summary)
                q.save(OUT / "decision_history.json", history)
                q.save(OUT / "status.json", {"status": "running", "round": 7, "stage": "stopped_and_held",
                                               "time": time.time(), "f1": q.score(current)})
                print(f"EXPERIENCE_AGENT R{r}: no non-repeated action remains; held through R7 F1={100*q.score(current):.2f}%", flush=True)
                break
            q.save(OUT / "status.json", {"status": "running", "round": r, "stage": "manager_decision", "time": time.time(), "f1": q.score(current)})
            decision = manager_decision(ctx, rd, state)
            action = decision["selected_dimension"]
            if bool(decision.get("stop_recommended")) and max(available_predictions) < 1.4:
                for hold_round in range(r, ROUNDS):
                    hold_dir = OUT / f"rounds/r{hold_round}"; hold_dir.mkdir(parents=True, exist_ok=True)
                    q.write_rows(hold_dir / "eval.jsonl", current); q.save(hold_dir / "theta.json", theta)
                    hold = {"round": hold_round, "action": "stop_hold", "components": [], "signature": "stop_hold",
                            "predicted_gain_pp": max(available_predictions), "realized_gain_pp": 0.0, "accepted": True,
                            "manager": decision if hold_round == r else {"inherited_from_stop_round": r},
                            "details": {"reason": "manager stop and all available priors below QA300 1.4pp gate"}}
                    history.append(hold)
                    summary = {"round": hold_round, "f1": q.score(current), "memory_count": len(memories), **hold}
                    q.save(hold_dir / "summary.json", summary); trajectory.append(summary)
                q.save(OUT / "decision_history.json", history)
                q.save(OUT / "status.json", {"status": "running", "round": 7, "stage": "stopped_and_held", "time": time.time(), "f1": q.score(current)})
                print(f"EXPERIENCE_AGENT R{r}: manager stop; inherited state held through R7 F1={100*q.score(current):.2f}%", flush=True)
                break
            before = current
            before_score = q.score(before)
            accepted = False
            details = {}
            selected_components = theta_prior.get("components", [])
            selected_signature = theta_prior.get("signature", "none")
            selected_predicted_gain = theta_prior.get("predicted_gain_pp", -999.0)
            if action == "theta":
                q.save(OUT / "status.json", {"status": "running", "round": r, "stage": "theta_evaluation", "time": time.time(), "f1": before_score})
                trials = []
                trial_rows: dict[str, list[dict]] = {}
                for option in candidate_options:
                    prior = option["prior"]
                    if not prior.get("available", True):
                        trials.append({
                            "option_id": option["option_id"], "components": prior["components"],
                            "signature": prior["signature"], "predicted_gain_pp": prior["predicted_gain_pp"],
                            "evaluated": False, "guard_pass": False,
                            "skip_reason": prior.get("unavailable_reason") or "unavailable",
                        })
                        continue
                    label = f"rounds/r{r}/theta_candidates/{option['option_id']}"
                    option_rows = q.eval_phase(ctx, label, memories, qa, option["candidate_theta"], None)
                    gain = q.score(option_rows) - before_score
                    cat_delta = category_deltas(before, option_rows)
                    category_ok = min(cat_delta.values()) >= THETA_CATEGORY_FLOOR
                    guard_pass = gain > 0 and category_ok
                    trial = {
                        "option_id": option["option_id"], "components": prior["components"],
                        "signature": prior["signature"], "predicted_gain_pp": prior["predicted_gain_pp"],
                        "evaluated": True, "candidate_f1": q.score(option_rows),
                        "candidate_gain_pp": 100.0 * gain, "category_delta": cat_delta,
                        "category_guard_ok": category_ok, "guard_pass": guard_pass,
                        "decision": "eligible" if guard_pass else "revert",
                    }
                    trials.append(trial)
                    trial_rows[option["option_id"]] = option_rows
                evaluated = [trial for trial in trials if trial.get("evaluated")]
                if not evaluated:
                    raise RuntimeError("theta selected but no theta option was evaluated")
                eligible = [trial for trial in evaluated if trial["guard_pass"]]
                chosen = max(eligible, key=lambda trial: trial["candidate_gain_pp"]) if eligible else max(
                    evaluated, key=lambda trial: trial["candidate_gain_pp"]
                )
                chosen_option = next(option for option in candidate_options if option["option_id"] == chosen["option_id"])
                candidate = trial_rows[chosen["option_id"]]
                gain = chosen["candidate_gain_pp"] / 100.0
                accepted = bool(eligible)
                soft = accepted and gain <= 0.003
                if accepted:
                    current, theta = candidate, chosen_option["candidate_theta"]
                    chosen["decision"] = "soft_accept" if soft else "accept"
                else:
                    current = copy.deepcopy(before)
                q.write_rows(rd / "eval_candidate.jsonl", candidate)
                selected_components = chosen["components"]
                selected_signature = chosen["signature"]
                selected_predicted_gain = chosen["predicted_gain_pp"]
                details = {
                    "candidate_f1": chosen["candidate_f1"], "gain": gain,
                    "category_delta": chosen["category_delta"],
                    "category_guard_ok": chosen["category_guard_ok"],
                    "decision": chosen["decision"], "selected_option_id": chosen["option_id"],
                    "theta_trials": trials,
                }
            else:
                targets = q.eligible_targets(qa, before)
                q.save(rd / "repair_targets.json", targets)
                cap = max(150, 6 * len(targets))
                mstep.OUT = rd; mstep.CAP = cap; mstep.SEED = SEED
                q.save(OUT / "status.json", {"status": "running", "round": r, "stage": "memory_repair", "time": time.time(), "f1": before_score,
                                               "targets": len(targets), "cap": cap})
                repaired = mstep.repair(mstep.context(OUT, embed, qa, sessions, memories), targets, memories)
                candidate_memories = memories + repaired["new"]
                candidate = q.eval_phase(ctx, f"rounds/r{r}/eval_after_M", candidate_memories, qa, theta, before)
                gain = q.score(candidate) - before_score
                old = {x["qid"]: x for x in before}
                improved = [x["qid"] for x in candidate if float(x["f1"]) > float(old[x["qid"]]["f1"])]
                harmed = [x["qid"] for x in candidate if float(x["f1"]) < float(old[x["qid"]]["f1"])]
                target_ids = defaultdict(set)
                for memory in repaired["new"]:
                    for qid in memory.get("target_qids") or []:
                        target_ids[str(qid)].add(str(memory.get("memory_id")))
                delivery_misses = []
                for row in candidate:
                    expected = target_ids.get(str(row["qid"]), set())
                    if not expected:
                        continue
                    final_ids = {str(x.get("memory_id")) for x in row["trajectory"]["retrieval"]["final_retrieved"]}
                    if not expected.issubset(final_ids):
                        delivery_misses.append(row["qid"])
                non_target_changes = [
                    x["qid"] for x in candidate
                    if x["qid"] not in target_ids
                    and (x["prediction"] != old[x["qid"]]["prediction"]
                         or float(x["f1"]) != float(old[x["qid"]]["f1"]))
                ]
                accepted = not harmed
                if accepted:
                    current, memories = candidate, candidate_memories
                else:
                    current = copy.deepcopy(before)
                memory_steps += 1
                memory_stopped = len(improved) == 0
                q.write_rows(rd / "eval_candidate.jsonl", candidate)
                details = {"candidate_f1": q.score(candidate), "gain": gain, "improved": improved,
                           "harmed": harmed, "new_memory_count": len(repaired["new"]),
                           "processed_targets": repaired["processed_targets"], "attempts": repaired["attempts"],
                           "cap": cap, "decision": "accept" if accepted else "revert",
                           "delivery_targets": len(target_ids), "delivery_misses": delivery_misses,
                           "delivery_rate": ((len(target_ids) - len(delivery_misses)) / len(target_ids)) if target_ids else 1.0,
                           "non_target_changes": non_target_changes,
                           "memory_stopped_after_zero_hit": memory_stopped}
            q.write_rows(rd / "eval.jsonl", current); q.save(rd / "theta.json", theta)
            q.save(rd / "memory_snapshot.json", memories)
            realized_pp = 100 * (q.score(current) - before_score)
            record = {"round": r, "action": action, "components": selected_components if action == "theta" else ["scoped_memory_repair"],
                      "signature": selected_signature if action == "theta" else f"scoped_memory_repair_r{memory_steps}",
                      "predicted_gain_pp": selected_predicted_gain if action == "theta" else mem_prior["predicted_gain_pp"],
                      "realized_gain_pp": realized_pp, "accepted": accepted, "manager": decision, "details": details}
            history.append(record)
            summary = {"round": r, "f1": q.score(current), "memory_count": len(memories), **record}
            q.save(rd / "summary.json", summary); trajectory.append(summary)
            q.save(OUT / "decision_history.json", history)
            q.save(OUT / "status.json", {"status": "running", "round": r, "stage": "round_complete", "time": time.time(),
                                           "f1": q.score(current), "action": action, "realized_gain_pp": realized_pp})
            print(f"EXPERIENCE_AGENT R{r}/R7 action={action} predicted={record['predicted_gain_pp']:+.2f}pp realized={realized_pp:+.2f}pp F1={100*q.score(current):.2f}% accepted={accepted}", flush=True)

        q.save(OUT / "completed.json", {"status": "completed", "seed": SEED, "trajectory": trajectory, "usage": usage(OUT), "time": time.time()})
        q.save(OUT / "status.json", {"status": "completed", "round": 7, "stage": "completed", "time": time.time(), "f1": q.score(current)})


def analyze() -> dict:
    completed = load(OUT / "completed.json")
    trajectory = completed["trajectory"]
    ours_r7 = float(trajectory[-1]["f1"])
    history = load(OUT / "decision_history.json")
    action_rows = [x for x in history if x["action"] in {"theta", "memory"}]
    positive_rounds = sum(float(x["realized_gain_pp"]) > 0 for x in action_rows)
    meaningful_rounds = sum(float(x["realized_gain_pp"]) >= 1.4 for x in action_rows)
    gains = [100.0 * (float(trajectory[i]["f1"]) - float(trajectory[i - 1]["f1"]))
             for i in range(1, len(trajectory))]
    monotonic = all(gain >= -1e-12 for gain in gains)
    longest_plateau = 0
    current_plateau = 0
    for gain in gains:
        if abs(gain) <= 1e-12:
            current_plateau += 1
            longest_plateau = max(longest_plateau, current_plateau)
        else:
            current_plateau = 0
    evaluated_signatures = []
    for x in action_rows:
        for trial in (x.get("details") or {}).get("theta_trials") or []:
            if trial.get("evaluated"):
                evaluated_signatures.append(trial.get("signature"))
    repeated_evaluated_signatures = sorted(sig for sig, count in Counter(evaluated_signatures).items()
                                           if sig and count > 1)
    shape_pass = monotonic and positive_rounds >= 5 and longest_plateau <= 1 and not repeated_evaluated_signatures
    report = {
        "status": "completed", "decision": "PROCESS_PASS" if len(history) == 7 and monotonic else "FAIL",
        "ideal_shape_decision": "PASS" if shape_pass else "FAIL",
        "role": "QA300 mechanism/process validation; not 1-2pp effect-size validation",
        "run_name": RUN_NAME, "seed": SEED, "model": MODEL, "policy": POLICY, "rounds": 7,
        "r0_f1": trajectory[0]["f1"], "r7_f1": ours_r7,
        "gain_pp": 100 * (ours_r7 - trajectory[0]["f1"]),
        "actions": [x["action"] for x in history],
        "accepted_actions": sum(bool(x["accepted"]) for x in action_rows),
        "reverted_actions": sum(not bool(x["accepted"]) for x in action_rows),
        "shape_metrics": {
            "positive_transitions": positive_rounds,
            "meaningful_transitions_ge_1_4pp": meaningful_rounds,
            "monotonic_committed_f1": monotonic,
            "longest_plateau_transitions": longest_plateau,
            "repeated_evaluated_rejected_signatures": repeated_evaluated_signatures,
            "success_rule": "positive transitions >=5; longest plateau <=1; monotonic; no repeated evaluated theta signature",
        },
        "manager_decisions_complete": len(history) == 7,
        "usage": usage(OUT), "history": history,
        "claim_boundary": "Exploratory request-seed rollout on the same QA300 questions. Endpoint differences below 2pp are descriptive.",
    }
    q.save(OUT / "REPORT.json", report)
    lines = ["# QA300 online experience-agent rollout", "",
             f"Process: **{report['decision']}**; ideal-shape gate: **{report['ideal_shape_decision']}**.",
             f"F1 {100*report['r0_f1']:.2f}% → {100*report['r7_f1']:.2f}% ({report['gain_pp']:+.2f}pp).",
             f"Positive transitions: {positive_rounds}/7; longest plateau: {longest_plateau}; repeated evaluated signatures: {len(repeated_evaluated_signatures)}.", "",
             "| Round | Action | Predicted pp | Realized pp | Accepted | F1 |", "|---:|---|---:|---:|---|---:|"]
    for x, t in zip(history, trajectory[1:]):
        lines.append(f"| R{x['round']} | {x['action']} | {x['predicted_gain_pp']:+.2f} | {x['realized_gain_pp']:+.2f} | {'yes' if x['accepted'] else 'no'} | {100*t['f1']:.2f}% |")
    lines += ["", "QA300 is used here for mechanism and process acceptance, not to resolve 1--2pp effects.", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines))
    return report


def package() -> dict:
    if not (OUT / "completed.json").exists():
        raise RuntimeError("experiment incomplete")
    analyze()
    include = [p for p in OUT.rglob("*") if p.is_file() and p.name != "bundle_verification.json"]
    include += [PREREG, Path(__file__).resolve(), BOOK, EPISODES, LOO, REJECTION, M0_PATH,
                SUBSET / "locomo_qa.json", SUBSET / "locomo_sessions.json",
                ROOT / "scripts/coevo_qa300/run_qa300_seven_round.py", ROOT / "scripts/coevo_qa300/run_staged_a1r2_m.py",
                ROOT / "scripts/coevo_qa300/run_quick_a1_a3.py", ROOT / "scripts/table4_qa300/evaluate.py",
                ROOT / "scripts/run_table4_qa300.py", ROOT / "scripts/frozen_intent_plan.py",
                ROOT / "scripts/cookbook_membench/api.py", ROOT / "scripts/repair_scheduler_live_api.py"]
    if not FRESH_R0:
        include.append(R0_PATH)
    include = sorted(set(include))
    credential_names = re.compile(r"(^|/)([^/]*(key|secret|credential)[^/]*)$", re.I)
    if any(credential_names.search(str(p.relative_to(ROOT))) or p.suffix in {".yaml", ".yml", ".env"} for p in include):
        raise RuntimeError("credential-like file in bundle allowlist")
    manifest = {str(p.relative_to(ROOT)): sha256(p) for p in include}
    dest = ROOT / "artifacts/experiment_bundles" / f"coevo_qa300_{RUN_NAME}_ALL_DATA.tar.xz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:xz", preset=6) as tar:
        for p in include:
            tar.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        payload = json.dumps(manifest, indent=2, sort_keys=True).encode()
        info = tarfile.TarInfo("FILE_MANIFEST.json"); info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    if dest.stat().st_size > 100_000_000:
        raise RuntimeError("ALL_DATA exceeds 100MB")
    result = {"archive": str(dest), "bytes": dest.stat().st_size, "sha256": sha256(dest),
              "verified_files": len(manifest), "within_100MB": True, "credentials_included": False}
    q.save(OUT / "bundle_verification.json", result)
    return result


def status():
    print(json.dumps(load(OUT / "status.json"), indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "run", "analyze", "package", "status"])
    args = ap.parse_args()
    if args.command == "prepare": prepare()
    elif args.command == "run": run()
    elif args.command == "analyze": print(json.dumps(analyze(), indent=2))
    elif args.command == "package": print(json.dumps(package(), indent=2))
    else: status()


if __name__ == "__main__":
    main()
