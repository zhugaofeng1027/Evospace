"""Observable state and action proposals for the LoCoMo live runners."""
from __future__ import annotations

import copy
import re
import statistics
from pathlib import Path

from . import phases as q

TEMPERATURE = 0.0

GLOBAL_KEYS = {
    "enable_answer_verification", "fusion_mode", "keyword_top_k", "semantic_top_k",
    "structured_top_k", "max_context", "weight_semantic", "weight_keyword",
    "weight_structured", "enable_intent_planning", "enable_entity_swap",
    "enable_query_decomposition", "enable_coverage_reflection", "enable_kg_expansion",
}
CATEGORY_PREFIX = "locomo_cat"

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

def diagnostic_proposal(ctx, round_dir: Path, current: list[dict], memories: list[dict], theta: dict, structural_history: list[dict]):
    """Use the existing diagnosis/proposal interface, without experience data."""
    from evolvemem.diagnosis import MemoryDiagnostics

    report_path = round_dir / "diagnosis.json"
    proposal_path = round_dir / "theta_proposal.json"
    if report_path.exists() and proposal_path.exists():
        saved = q.load(proposal_path)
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
