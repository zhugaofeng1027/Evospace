#!/usr/bin/env python3
"""Paired QA300 arms with an exclusive three-setting action space.

E0 keeps its manager experience view empty forever.  E1 starts with the same
empty view and appends one outcome episode after every transition.  The
runner deliberately does not expose the gold-conditioned ``failure_layer``
field to either manager.  It reuses the established QA300 evaluation,
scoped-memory repair, and category guards; only the scheduler and the
global/category proposal split are new.

The ``prepare`` and ``dry-run`` commands make no provider calls.  A live run
requires a pre-existing freeze manifest produced by ``prepare``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import statistics
import sys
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


RUN_ROOT = ROOT / "experiments/coevo_qa300/experience_setting_arms_20260914"
PREREG = ROOT / "experiments/coevo_qa300/EXPERIENCE_SETTING_ARMS_PREREGISTRATION.md"
SUBSET = ROOT / "refine-logs/subset_ablation_20260910_v3"
M0_PATH = ROOT / "refine-logs/repair_strategy_step0_v2_20260907/inputs/M0.json"
R0_PATH = ROOT / "experiments/coevo_qa300/quick_r0_minimal_20260912/rounds/r0/eval.jsonl"
SEED = int(os.environ.get("EXPERIENCE_SETTING_SEED", "20260910"))
MODEL = "qwen3.6-flash"
TEMPERATURE = 0.0
ROUNDS = 8
NOISE_FLOOR_PP = 1.4
THETA_CATEGORY_FLOOR = -0.05
MEMORY_CAP_MIN = 150

GLOBAL_KEYS = {
    "enable_answer_verification", "fusion_mode", "keyword_top_k", "semantic_top_k",
    "structured_top_k", "max_context", "weight_semantic", "weight_keyword",
    "weight_structured", "enable_intent_planning", "enable_entity_swap",
    "enable_query_decomposition", "enable_coverage_reflection", "enable_kg_expansion",
}
CATEGORY_PREFIX = "locomo_cat"
FORBIDDEN_MANAGER_KEYS = {
    "failure_layer", "gold_evidence", "evidence_ids", "gold_answer",
    "reference_answer", "retrieval_gap", "extraction_gap", "answer_gap",
}


def load(path: Path):
    return json.loads(path.read_text())


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def write_rows(path: Path, values: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(v, ensure_ascii=False, default=str) + "\n" for v in values))
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def score(values: list[dict]) -> float:
    return statistics.fmean(float(value.get("f1", 0.0)) for value in values) if values else 0.0


def category_scores(values: list[dict]) -> dict[str, dict]:
    result = {}
    for category in sorted({str(value.get("category")) for value in values}):
        subset = [value for value in values if str(value.get("category")) == category]
        result[category] = {
            "n": len(subset),
            "f1": score(subset),
            "zero_f1": sum(float(value.get("f1", 0.0)) <= 0.0 for value in subset),
        }
    return result


def observable_state(values: list[dict], round_no: int) -> dict:
    """State visible to both managers; never include gold-layer labels."""
    retrieved_counts = []
    empty_context = 0
    empty_answers = 0
    for value in values:
        trajectory = value.get("trajectory") or {}
        retrieval = trajectory.get("retrieval") or {}
        final_retrieved = retrieval.get("final_retrieved") or []
        retrieved_counts.append(len(final_retrieved))
        empty_context += int(not final_retrieved)
        prediction = str(value.get("prediction") or "").strip().lower()
        empty_answers += int(not prediction or prediction in {
            "unknown", "not mentioned", "not specified", "none", "n/a",
        })
    return {
        "round": round_no,
        "incumbent_f1_percent": 100.0 * score(values),
        "question_count": len(values),
        "zero_f1_count": sum(float(value.get("f1", 0.0)) <= 0.0 for value in values),
        "category_summary": category_scores(values),
        "answer_empty_count": empty_answers,
        "retrieval_empty_count": empty_context,
        "retrieved_count_mean": statistics.fmean(retrieved_counts) if retrieved_counts else 0.0,
    }


def category_delta(before: list[dict], after: list[dict]) -> dict[str, float]:
    old = {str(value["qid"]): value for value in before}
    result = {}
    for category in sorted({str(value.get("category")) for value in after}):
        subset = [value for value in after if str(value.get("category")) == category]
        result[category] = statistics.fmean(
            float(value.get("f1", 0.0)) - float(old[str(value["qid"])].get("f1", 0.0))
            for value in subset
        )
    return result


def is_category_key(key: str) -> bool:
    return key.startswith(CATEGORY_PREFIX) or key == "per_category_overrides"


def split_delta(theta: dict, proposal: dict) -> dict[str, dict]:
    """Split one diagnostic proposal into mutually exclusive candidates."""
    global_delta = {}
    category_delta_values = {}
    for key, value in proposal.items():
        if theta.get(key) == value:
            continue
        if is_category_key(key):
            category_delta_values[key] = value
        elif key in GLOBAL_KEYS:
            global_delta[key] = value
        else:
            raise ValueError(f"unclassified theta key: {key}")

    result = {}
    if global_delta:
        candidate = copy.deepcopy(theta)
        candidate.update(global_delta)
        result["theta_global"] = {
            "candidate_theta": candidate,
            "delta": global_delta,
            "signature": "|".join(sorted(global_delta)),
        }
    if category_delta_values:
        candidate = copy.deepcopy(theta)
        candidate.update(category_delta_values)
        result["harness_category"] = {
            "candidate_theta": candidate,
            "delta": category_delta_values,
            "signature": "|".join(sorted(category_delta_values)),
        }
    return result


def target_categories(delta: dict) -> list[str]:
    cats = []
    for key in delta:
        match = re.search(r"locomo_cat([1-5])", key)
        if match:
            cats.append(match.group(1))
    return sorted(set(cats))


class Experience:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.episodes: list[dict] = []
        self.rejected_signatures = Counter()
        self.zero_hit_classes = Counter()

    def view(self) -> dict:
        if not self.enabled:
            return {"episodes": [], "rules": [], "estimates": {}}
        by_signature = defaultdict(list)
        by_class = defaultdict(list)
        for episode in self.episodes:
            by_signature[episode["signature"]].append(float(episode["realized_gain_pp"]))
            by_class[episode["action_class"]].append(float(episode["realized_gain_pp"]))
        estimates = {
            "signature": {
                signature: {"n": len(values), "mean_gain_pp": statistics.fmean(values)}
                for signature, values in by_signature.items()
            },
            "class": {
                action_class: {"n": len(values), "mean_gain_pp": statistics.fmean(values)}
                for action_class, values in by_class.items()
            },
        }
        return {
            "episodes": self.episodes,
            "rules": [
                {"rule": "avoid an exact rejected signature twice", "source": "online_history"},
                {"rule": "stop memory after zero-hit", "source": "online_history"},
            ],
            "estimates": estimates,
        }

    def predict(self, action_class: str, signature: str) -> float | None:
        if not self.enabled:
            return None
        exact = [float(x["realized_gain_pp"]) for x in self.episodes if x["signature"] == signature]
        if exact:
            return statistics.fmean(exact)
        family = [float(x["realized_gain_pp"]) for x in self.episodes if x["action_class"] == action_class]
        return statistics.fmean(family) if family else None

    def available(self, action_class: str, signature: str) -> tuple[bool, str | None]:
        if not self.enabled:
            return True, None
        if self.rejected_signatures.get(signature, 0) >= 2:
            return False, "exact_signature_rejected_twice"
        if action_class == "memory_question" and self.zero_hit_classes.get(action_class, 0) > 0:
            return False, "memory_zero_hit"
        return True, None

    def update(self, episode: dict) -> None:
        if not self.enabled:
            return
        self.episodes.append(copy.deepcopy(episode))
        if not episode.get("accepted", False):
            self.rejected_signatures[episode["signature"]] += 1
        if episode["action_class"] == "memory_question" and episode.get("improved_count", 0) == 0:
            self.zero_hit_classes[episode["action_class"]] += 1


def compact_state_for_prompt(state: dict) -> dict:
    # Defensive recursive check: a future state extension must not silently
    # reintroduce oracle/gold fields.
    text = json.dumps(state, ensure_ascii=False).lower()
    for key in FORBIDDEN_MANAGER_KEYS:
        if key.lower() in text:
            raise ValueError(f"forbidden manager-state token: {key}")
    return state


def parse_json_object(text: str) -> dict:
    try:
        value = json.loads(text.strip())
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("manager response is not an object")
    return value


def validate_decision(decision: dict, available: list[str]) -> None:
    if decision.get("selected_setting") not in available:
        raise ValueError(f"invalid selected_setting {decision.get('selected_setting')!r}; available={available}")
    if not isinstance(decision.get("expected_gain_pp"), (int, float)):
        raise ValueError("expected_gain_pp must be numeric")
    if not isinstance(decision.get("rationale"), str):
        raise ValueError("rationale must be a string")
    if not isinstance(decision.get("stop_recommended"), bool):
        raise ValueError("stop_recommended must be boolean")


def manager_decision(ctx, round_dir: Path, state: dict, candidates: dict, experience: Experience) -> dict:
    available = list(candidates)
    if not available:
        raise ValueError("no configuration or memory candidate available")
    state = compact_state_for_prompt(state)
    candidate_view = []
    for action_class in available:
        candidate = candidates[action_class]
        allowed, unavailable_reason = experience.available(action_class, candidate["signature"])
        candidate["available"] = allowed
        candidate["unavailable_reason"] = unavailable_reason
        candidate["online_estimate_pp"] = experience.predict(action_class, candidate["signature"])
        if allowed:
            candidate_view.append({
                "setting": action_class,
                "signature": candidate["signature"],
                "changed_keys": sorted(candidate["delta"]),
                "online_estimate_pp": candidate["online_estimate_pp"],
            })
    if not candidate_view:
        # The caller converts this into inherited hold rounds.  Keeping the
        # condition explicit prevents an accidental fallback to a forbidden
        # mixed or already-rejected action.
        raise RuntimeError("all candidates disabled by experience guard")
    prompt = {
        "role": "scheduler for a self-evolving QA system",
        "task": "Choose exactly one setting class. Never combine candidates. Use only the observable state and the supplied experience view.",
        "allowed_settings": [x["setting"] for x in candidate_view],
        "state": state,
        "candidates": candidate_view,
        "experience": experience.view(),
        "output_schema": {
            "selected_setting": "theta_global|harness_category|memory_question",
            "expected_gain_pp": "number",
            "rationale": "string <= 80 words",
            "stop_recommended": "boolean",
        },
    }
    request_dir = round_dir / "manager" / "requests"
    llm = ctx.api(request_dir, 3, TEMPERATURE)
    raw = llm([
        {"role": "system", "content": "Return exactly one valid JSON object. No markdown. Never mention gold evidence."},
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
    ], 768, TEMPERATURE)
    (round_dir / "manager_raw_response.txt").write_text(raw)
    decision = parse_json_object(raw)
    validate_decision(decision, [x["setting"] for x in candidate_view])
    save(round_dir / "manager_decision.json", {
        "state": state, "candidates": candidate_view, "parsed": decision,
        "experience_enabled": experience.enabled,
    })
    return decision


def build_context(arm_dir: Path, embed, qa_data: list[dict], sessions: list, memories: list[dict]):
    ctx = mstep.context(arm_dir, embed, qa_data, sessions, memories)
    ctx.seed = SEED
    return ctx


def required_files() -> list[Path]:
    return [
        PREREG, M0_PATH, R0_PATH, SUBSET / "locomo_qa.json",
        SUBSET / "locomo_sessions.json", Path(__file__).resolve(),
        ROOT / "scripts/coevo_qa300/run_quick_a1_a3.py",
        ROOT / "scripts/coevo_qa300/run_staged_a1r2_m.py",
    ]


def prepare() -> None:
    required = required_files()
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("missing required input: " + ", ".join(missing))
    r0 = rows(R0_PATH)
    m0 = load(M0_PATH)
    if len(r0) != 300 or len(m0) != 5149:
        raise RuntimeError(f"unexpected frozen start: r0={len(r0)} m0={len(m0)}")
    for arm in ("E0", "E1"):
        arm_dir = RUN_ROOT / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "experiment": "qa300_experience_setting_arms",
            "arm": arm,
            "seed": SEED,
            "model": MODEL,
            "temperature": TEMPERATURE,
            "experience_mode": "disabled" if arm == "E0" else "empty_then_online_update",
            "files": {str(path.relative_to(ROOT)): sha256(path) for path in required},
            "provider_calls_before_prepare": 0,
        }
        save(arm_dir / "freeze_manifest.json", manifest)
        save(arm_dir / "status.json", {"status": "prepared", "round": 0, "provider_calls": 0})
    print(json.dumps({"status": "prepared", "arms": ["E0", "E1"], "provider_calls": 0}, indent=2))


def verify_freeze(arm: str) -> dict:
    arm_dir = RUN_ROOT / arm
    manifest = load(arm_dir / "freeze_manifest.json")
    for relative, expected in manifest["files"].items():
        actual = sha256(ROOT / relative)
        if actual != expected:
            raise RuntimeError(f"freeze mismatch for {arm}: {relative}")
    return manifest


def dry_run() -> None:
    # Reuse the provider-free structural validator; it also checks historical
    # proposal splitting and manager-state leakage.
    validator = ROOT / "scripts/coevo_qa300/prepare_experience_setting_arms.py"
    namespace = {}
    exec(compile(validator.read_text(), str(validator), "exec"), namespace)
    namespace["main"]()
    report = load(RUN_ROOT.parent / "experience_setting_arms_20260914" / "DRY_RUN_REPORT.json")
    if report.get("status") != "DRY_RUN_PASS":
        raise RuntimeError("dry-run validator did not pass")
    for arm in ("E0", "E1"):
        verify_freeze(arm)
    print(json.dumps({"status": "DRY_RUN_PASS", "provider_calls": 0}, indent=2))


def diagnostic_proposal(ctx, round_dir: Path, current: list[dict], memories: list[dict], theta: dict, structural_history: list[dict]):
    """Use the existing diagnosis/proposal interface, without experience data."""
    from evolvemem.diagnosis import MemoryDiagnostics

    report_path = round_dir / "diagnosis.json"
    proposal_path = round_dir / "theta_proposal.json"
    if report_path.exists() and proposal_path.exists():
        saved = load(proposal_path)
        return saved["proposed_theta"], saved["delta"]
    diagnostics = MemoryDiagnostics(ctx.api(round_dir / "diagnosis" / "requests", 10, TEMPERATURE))
    report = diagnostics.diagnose(
        [q.qaresult(value) for value in current], memories,
        benchmark_name="locomo", current_config=theta,
        attempt_history=structural_history,
    )
    q.save(round_dir / "diagnosis.json", q.asdict(report))
    proposer = MemoryDiagnostics(ctx.api(round_dir / "diagnosis_proposal" / "requests", 10, TEMPERATURE))
    proposal = proposer.suggest_config_update(report, theta, benchmark="locomo", max_changes=2)
    delta = {key: [theta.get(key), value] for key, value in proposal.items() if theta.get(key) != value}
    q.save(round_dir / "theta_proposal.json", {
        "delta": delta, "proposed_theta": proposal,
        "diagnosis_failure_categories": report.category_weaknesses,
    })
    return proposal, delta


def evaluate_configuration(ctx, round_dir: Path, action_class: str, candidate_theta: dict,
                           action_delta: dict, memories: list[dict], qa_data: list[dict],
                           before: list[dict]) -> tuple[list[dict], dict]:
    candidate = q.eval_phase(ctx, f"rounds/{round_dir.name}/{action_class}/candidate_eval",
                             memories, qa_data, candidate_theta, None)
    gain_pp = 100.0 * (score(candidate) - score(before))
    deltas = category_delta(before, candidate)
    target = target_categories(action_delta)
    category_ok = min(deltas.values(), default=0.0) >= THETA_CATEGORY_FLOOR
    target_ok = all(deltas.get(category, 0.0) >= 0.0 for category in target) if action_class == "harness_category" else True
    accepted = gain_pp > 0.0 and category_ok and target_ok
    guard = {
        "gain_pp": gain_pp, "category_delta_pp": {key: 100.0 * value for key, value in deltas.items()},
        "category_guard_ok": category_ok, "target_category_guard_ok": target_ok,
        "accepted": accepted,
    }
    return candidate, guard


def run_arm(arm: str) -> None:
    if arm not in {"E0", "E1"}:
        raise ValueError(arm)
    manifest = verify_freeze(arm)
    arm_dir = RUN_ROOT / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    import fcntl
    from sentence_transformers import SentenceTransformer
    import run_frozen_memory_mechanism_ablation as base
    from evolvemem.evolution import weak_initial_config

    qa_data = load(SUBSET / "locomo_qa.json")
    sessions = load(SUBSET / "locomo_sessions.json")
    initial_memories = copy.deepcopy(load(M0_PATH))
    embed = SentenceTransformer(str(base.EMBED), device="cpu")
    witness = embed.encode(["witness", "witness"], normalize_embeddings=True)
    if abs(float((witness[0] * witness[1]).sum()) - 1.0) > 1e-5:
        raise RuntimeError("embedding witness failed")
    mstep.SEED = SEED
    ctx = build_context(arm_dir, embed, qa_data, sessions, initial_memories)
    experience = Experience(enabled=(arm == "E1"))
    structural_history: list[dict] = []
    trajectory = []
    theta = copy.deepcopy(q.asdict(weak_initial_config()))
    memories = initial_memories
    current = rows(R0_PATH)
    r0_dir = arm_dir / "rounds/r0"
    r0_dir.mkdir(parents=True, exist_ok=True)
    write_rows(r0_dir / "eval.jsonl", current)
    save(r0_dir / "theta.json", theta)
    save(r0_dir / "memory_snapshot.json", memories)
    r0_summary = {"round": 0, "f1": score(current), "action": "baseline", "memory_count": len(memories)}
    save(r0_dir / "summary.json", r0_summary)
    trajectory.append(r0_summary)

    lock_path = arm_dir / "run.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for round_no in range(1, ROUNDS):
            round_dir = arm_dir / f"rounds/r{round_no}"
            round_dir.mkdir(parents=True, exist_ok=True)
            save(arm_dir / "status.json", {"status": "running", "round": round_no,
                                             "stage": "diagnosis", "provider_calls": None})
            proposal, delta = diagnostic_proposal(ctx, round_dir, current, memories, theta, structural_history)
            split = split_delta(theta, proposal)
            candidates = dict(split)
            memory_signature = f"scoped_memory_repair_r{sum(x.get('action_class') == 'memory_question' for x in experience.episodes) + 1}"
            candidates["memory_question"] = {
                "delta": {}, "signature": memory_signature,
                "candidate_theta": copy.deepcopy(theta),
            }
            state = observable_state(current, round_no)
            state["proposal_keys"] = sorted(delta)
            state["candidate_classes"] = sorted(candidates)
            state["experience_mode"] = arm
            state["experience_episode_count"] = len(experience.episodes)
            usable = {
                action_class: candidate for action_class, candidate in candidates.items()
                if experience.available(action_class, candidate["signature"])[0]
            }
            if not usable:
                # No valid action remains under the preregistered guards.
                # Preserve an aligned R state instead of silently selecting a
                # rejected candidate.
                for hold_round in range(round_no, ROUNDS):
                    hold_dir = arm_dir / f"rounds/r{hold_round}"
                    hold_dir.mkdir(parents=True, exist_ok=True)
                    hold = {
                        "round": hold_round, "action": "stop_hold", "components": [],
                        "signature": "stop_hold", "predicted_gain_pp": -999.0,
                        "realized_gain_pp": 0.0, "accepted": True,
                        "details": {"reason": "all setting candidates disabled by experience guard"},
                    }
                    write_rows(hold_dir / "eval.jsonl", current)
                    save(hold_dir / "theta.json", theta)
                    save(hold_dir / "memory_snapshot.json", memories)
                    save(hold_dir / "summary.json", {"f1": score(current), "memory_count": len(memories), **hold})
                    trajectory.append({"f1": score(current), "memory_count": len(memories), **hold})
                break
            decision = manager_decision(ctx, round_dir, state, usable, experience)
            selected = decision["selected_setting"]
            selected_candidate = candidates[selected]
            before = copy.deepcopy(current)
            before_score = score(before)
            accepted = False
            details = {}
            improved_count = 0
            attempts = 0
            if selected in {"theta_global", "harness_category"}:
                candidate_rows, guard = evaluate_configuration(
                    ctx, round_dir, selected, selected_candidate["candidate_theta"],
                    selected_candidate["delta"], memories, qa_data, before,
                )
                accepted = bool(guard["accepted"])
                current = candidate_rows if accepted else before
                if accepted:
                    theta = selected_candidate["candidate_theta"]
                details = {"guard": guard, "delta": selected_candidate["delta"]}
                realized_pp = 100.0 * (score(current) - before_score)
            else:
                targets = q.eligible_targets(qa_data, before)
                save(round_dir / "repair_targets.json", targets)
                cap = max(MEMORY_CAP_MIN, 6 * len(targets))
                mstep.OUT = round_dir
                mstep.CAP = cap
                mstep.SEED = SEED
                repaired = mstep.repair(build_context(arm_dir, embed, qa_data, sessions, memories), targets, memories)
                attempts = int(repaired.get("attempts", 0))
                candidate_memories = memories + repaired.get("new", [])
                candidate_rows = q.eval_phase(ctx, f"rounds/r{round_no}/memory_question/eval_after_M",
                                              candidate_memories, qa_data, theta, before)
                old = {str(value["qid"]): value for value in before}
                improved = [value["qid"] for value in candidate_rows
                            if float(value.get("f1", 0.0)) > float(old[str(value["qid"])].get("f1", 0.0))]
                harmed = [value["qid"] for value in candidate_rows
                          if float(value.get("f1", 0.0)) < float(old[str(value["qid"])].get("f1", 0.0))]
                non_target_changes = []
                target_ids = {str(qid) for value in repaired.get("new", []) for qid in value.get("target_qids", [])}
                for value in candidate_rows:
                    qid = str(value["qid"])
                    if qid not in target_ids and (
                        value.get("prediction") != old[qid].get("prediction") or
                        float(value.get("f1", 0.0)) != float(old[qid].get("f1", 0.0))
                    ):
                        non_target_changes.append(qid)
                accepted = not harmed and not non_target_changes
                current = candidate_rows if accepted else before
                if accepted:
                    memories = candidate_memories
                improved_count = len(improved)
                details = {
                    "targets": len(targets), "improved": improved, "harmed": harmed,
                    "non_target_changes": non_target_changes, "new_memory_count": len(repaired.get("new", [])),
                    "attempts": attempts, "zero_hit": len(improved) == 0,
                }
                realized_pp = 100.0 * (score(current) - before_score)

            episode = {
                "round": round_no,
                "action_class": selected,
                "signature": selected_candidate["signature"],
                "predicted_gain_pp": float(decision["expected_gain_pp"]),
                "realized_gain_pp": realized_pp,
                "accepted": accepted,
                "category_delta_pp": details.get("guard", {}).get("category_delta_pp", {}),
                "improved_count": improved_count,
                "attempts": attempts,
            }
            if arm == "E1":
                experience.update(episode)
            save(round_dir / "experience_update.json", {
                "written": arm == "E1", "episode": episode,
                "next_view": experience.view(),
            })
            structural_history.append({
                "round": round_no, "proposal_keys": sorted(delta),
                "selected_setting": selected,
            })
            record = {
                "round": round_no, "action": selected, "components": sorted(selected_candidate["delta"]),
                "signature": selected_candidate["signature"], "predicted_gain_pp": float(decision["expected_gain_pp"]),
                "realized_gain_pp": realized_pp, "accepted": accepted, "manager": decision,
                "details": details,
            }
            summary = {"round": round_no, "f1": score(current), "memory_count": len(memories), **record}
            write_rows(round_dir / "eval.jsonl", current)
            save(round_dir / "theta.json", theta)
            save(round_dir / "memory_snapshot.json", memories)
            save(round_dir / "summary.json", summary)
            trajectory.append(summary)
            save(arm_dir / "decision_history.json", experience.episodes if arm == "E1" else structural_history)
            save(arm_dir / "status.json", {"status": "running", "round": round_no,
                                             "stage": "round_complete", "f1": score(current)})
            print(f"{arm} R{round_no} setting={selected} predicted={float(decision['expected_gain_pp']):+.2f}pp "
                  f"realized={realized_pp:+.2f}pp F1={100*score(current):.2f}% accepted={accepted}", flush=True)

    report = {
        "status": "completed", "arm": arm, "seed": SEED, "model": MODEL,
        "temperature": TEMPERATURE, "experience_enabled": arm == "E1",
        "trajectory": trajectory, "r0_f1": trajectory[0]["f1"], "r7_f1": trajectory[-1]["f1"],
        "gain_pp": 100.0 * (trajectory[-1]["f1"] - trajectory[0]["f1"]),
        "provider_calls": None, "claim_boundary": "paired QA300 process test; no effect-size claim",
    }
    save(arm_dir / "completed.json", {"status": "completed", "trajectory": trajectory})
    save(arm_dir / "REPORT.json", report)
    lines = [
        f"# QA300 three-setting arm {arm}", "",
        f"F1: {100*report['r0_f1']:.2f}% -> {100*report['r7_f1']:.2f}% ({report['gain_pp']:+.2f} pp).", "",
        "| Round | Setting | Predicted pp | Realized pp | Accepted | F1 |",
        "|---:|---|---:|---:|---|---:|",
    ]
    for value in trajectory[1:]:
        lines.append(f"| R{value['round']} | {value['action']} | {value['predicted_gain_pp']:+.2f} | "
                     f"{value['realized_gain_pp']:+.2f} | {'yes' if value['accepted'] else 'no'} | {100*value['f1']:.2f}% |")
    lines += ["", "This is a process/mechanism run; endpoint gaps below 2 pp are descriptive."]
    (arm_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    save(arm_dir / "status.json", {"status": "completed", "round": 7, "f1": score(current)})


def analyze() -> None:
    result = {"status": "incomplete", "arms": {}}
    for arm in ("E0", "E1"):
        report_path = RUN_ROOT / arm / "REPORT.json"
        if report_path.exists():
            result["arms"][arm] = load(report_path)
    if len(result["arms"]) == 2:
        result["status"] = "completed"
        result["paired_r7_delta_pp"] = 100.0 * (result["arms"]["E1"]["r7_f1"] - result["arms"]["E0"]["r7_f1"])
    save(RUN_ROOT / "REPORT.json", result)
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "dry-run", "run", "analyze"])
    parser.add_argument("--arm", choices=["E0", "E1", "both"], default="E0")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "dry-run":
        dry_run()
    elif args.command == "run":
        if not (RUN_ROOT / "E0/freeze_manifest.json").exists():
            raise RuntimeError("run prepare first")
        arms = ["E0", "E1"] if args.arm == "both" else [args.arm]
        for arm in arms:
            run_arm(arm)
    else:
        analyze()


if __name__ == "__main__":
    main()
