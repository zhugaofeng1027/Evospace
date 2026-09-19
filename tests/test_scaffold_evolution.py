from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from evolvemem.cluster_candidates import ActionCandidate
from evolvemem.scaffold_actions import ExistingActionSpace
from evolvemem.scaffold_evolution import (
    DEFAULT_CANDIDATE_ROUTES,
    EVOLVE_MEM_ROUTES,
    OURS_ROUTES,
    PromotionDecision,
    QueryRecord,
    ScaffoldExperimentRunner,
    ScaffoldRegistry,
    ScaffoldRoute,
    demo_records,
    run_all_strategies,
)


def test_route_score_merge_preserves_baseline_routes(tmp_path: Path) -> None:
    """Explicit candidate files overlay, rather than erase, baseline routes."""

    module_path = Path(__file__).parents[1] / "scripts" / "merge_scaffold_route_scores.py"
    spec = importlib.util.spec_from_file_location("merge_scaffold_route_scores", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    baseline = [{
        "qid": "q-1",
        "split": "future_test",
        "baseline_score": 0.4,
        "route_scores": {"global:retrieval": 0.55},
        "diagnosis": {"suggested_routes": ["query:memory"]},
    }]
    candidate = [{"qid": "q-1", "score": 0.8}]
    merged = module.merge_records(
        baseline,
        {"query:memory": candidate},
        costs={"query:memory": 1.5},
    )
    assert merged[0]["route_scores"] == {
        "global:retrieval": 0.55,
        "query:memory": 0.8,
    }


def test_route_identity_is_typed_and_validated() -> None:
    assert ScaffoldRoute("global", "retrieval").key == "global:retrieval"
    assert ScaffoldRoute.from_dict({"route_key": "query/memory"}).key == "query:memory"
    with pytest.raises(ValueError):
        ScaffoldRoute("session", "memory")
    with pytest.raises(ValueError):
        ScaffoldRoute("query", "planner")


def test_registry_transaction_promotes_and_records_diff() -> None:
    registry = ScaffoldRegistry(EVOLVE_MEM_ROUTES, run_id="unit")
    route = ScaffoldRoute("query", "memory", provenance="test")
    proposal = registry.propose(route, proposer="agent", rationale="query-local repair")
    registry.initialize(proposal.proposal_id)
    tentative = registry.apply(proposal.proposal_id)
    assert registry.current.version == 0
    assert route.key in {item.key for item in tentative.routes}
    registry.accept(
        proposal.proposal_id,
        PromotionDecision(
            proposal_id=proposal.proposal_id,
            accepted=True,
            mean_gain=0.1,
            harm_rate=0.0,
            support=4,
            total_validation=4,
            mean_cost=1.5,
            reason="passed_validation_gate",
            threshold=0.0,
            max_harm_rate=0.25,
        ),
    )
    promoted = registry.promote(proposal.proposal_id)
    assert promoted.version == 1
    assert registry.proposal_status(proposal.proposal_id) == "promoted"
    assert promoted.diff["added"] == [route.key]
    assert [event["event"] for event in registry.events] == [
        "propose", "initialize", "apply", "accept", "promote",
    ]


def test_registry_round_trip_restores_pending_proposal(tmp_path: Path) -> None:
    registry = ScaffoldRegistry(EVOLVE_MEM_ROUTES, run_id="round-trip")
    proposal = registry.propose(
        ScaffoldRoute("query", "memory", provenance="test"),
        proposer="agent",
    )
    registry.initialize(proposal.proposal_id, initializer="unit")
    registry.apply(proposal.proposal_id)
    path = tmp_path / "registry.json"
    registry.write_json(path)

    restored = ScaffoldRegistry.restore(path)
    assert restored.to_dict() == registry.to_dict()
    assert restored.run_id == "round-trip"
    assert restored.proposal_status(proposal.proposal_id) == "applied"

    with path.open("w") as handle:
        json.dump({"schema_version": 999}, handle)
    with pytest.raises(ValueError, match="unsupported Scaffold registry schema"):
        ScaffoldRegistry.restore(path)


def test_rejected_route_never_enters_active_scaffold() -> None:
    registry = ScaffoldRegistry(EVOLVE_MEM_ROUTES)
    route = ScaffoldRoute("query", "retrieval")
    proposal = registry.propose(route, proposer="random")
    registry.initialize(proposal.proposal_id)
    registry.apply(proposal.proposal_id)
    registry.accept(
        proposal.proposal_id,
        PromotionDecision(
            proposal_id=proposal.proposal_id,
            accepted=False,
            mean_gain=-0.01,
            harm_rate=0.5,
            support=4,
            total_validation=4,
            mean_cost=1.0,
            reason="harm_rate_above_limit",
            threshold=0.0,
            max_harm_rate=0.25,
        ),
    )
    assert route.key not in {item.key for item in registry.routes}
    assert registry.proposal_status(proposal.proposal_id) == "rejected"
    assert registry.events[-1]["event"] == "rollback"


def test_dynamic_arm_promotes_positive_candidate_without_future_leakage() -> None:
    records = demo_records(seed=7)
    results = run_all_strategies(records, seed=7, max_proposals=1)
    dynamic = results["dynamic"]
    fixed_em = results["fixed_em"]
    fixed_ours = results["fixed_ours"]
    assert dynamic["counts"]["promoted"] == 1
    assert "query:memory" in {
        route["route_key"] for route in dynamic["final_scaffold"]
    }
    assert dynamic["evaluations"]["future_test"]["gain"] > fixed_em["evaluations"]["future_test"]["gain"]
    assert {
        route["route_key"] for route in fixed_ours["final_scaffold"]
    } == {route.key for route in OURS_ROUTES}
    # The proposal decision only reads the train/validation partitions.  A
    # future-score perturbation must not change promotion status or registry.
    mutated = []
    for record in records:
        payload = record.to_dict()
        if payload["split"] == "future_test":
            payload["route_scores"]["query:memory"] = -10.0
        mutated.append(QueryRecord.from_dict(payload))
    mutated_result = ScaffoldExperimentRunner(
        strategy="dynamic",
        initial_routes=EVOLVE_MEM_ROUTES,
        candidate_routes=DEFAULT_CANDIDATE_ROUTES,
        seed=7,
        max_proposals=1,
    ).run(mutated)
    assert mutated_result["final_scaffold"] == dynamic["final_scaffold"]
    assert mutated_result["promotions"] == dynamic["promotions"]


def test_result_is_json_serializable() -> None:
    result = run_all_strategies(demo_records(seed=1), seed=1)
    encoded = json.dumps(result, ensure_ascii=False)
    assert "scaffold_evolution_v1" in encoded


def test_experience_ablation_is_explicit() -> None:
    records = demo_records(seed=3)
    empty = ScaffoldExperimentRunner(
        strategy="dynamic",
        initial_routes=EVOLVE_MEM_ROUTES,
        experience_mode="empty",
        max_proposals=1,
    ).run(records)
    raw = ScaffoldExperimentRunner(
        strategy="dynamic",
        initial_routes=EVOLVE_MEM_ROUTES,
        experience_mode="raw_history",
        max_proposals=1,
    ).run(records)
    assert empty["counts"]["proposed"] == 0
    assert raw["counts"]["promoted"] == 1
    assert empty["config"]["experience_mode"] == "empty"
    assert raw["config"]["experience_mode"] == "raw_history"


def test_registry_proposal_records_reused_native_action_lineage() -> None:
    route = ScaffoldRoute("category", "retrieval", provenance="test")
    space = ExistingActionSpace(current_config={"fusion_mode": "first_found"})
    native = ActionCandidate(
        action_id="recipe:rrf_fusion:v1",
        source="native_selected",
        patch={"fusion_mode": "rrf"},
        resulting_config={"fusion_mode": "rrf"},
        native_rank=0,
        native_score=0.0,
        provenance="MemoryDiagnostics.suggest_config_update",
    )
    action = space.bind(
        route,
        space.project(native, mechanism="retrieval"),
        selector="3",
    )

    registry = ScaffoldRegistry(EVOLVE_MEM_ROUTES, run_id="lineage")
    proposal = registry.propose(
        route,
        proposer="agent",
        action=action,
    )

    assert proposal.action is not None
    assert proposal.action["native_action_id"] == "recipe:rrf_fusion:v1"
    assert proposal.action["selector"] == "3"
    assert registry.events[0]["payload"]["action"]["candidate"]["patch"] == {
        "fusion_mode": "rrf",
    }


def test_runner_carries_bound_native_action_into_route_proposal() -> None:
    route = ScaffoldRoute("query", "memory", provenance="test")
    space = ExistingActionSpace(current_config={})
    native = ActionCandidate(
        action_id="memory:add:v1",
        source="native_memory",
        patch={"operation": "ADD", "memory_ids": ["M000001"]},
        resulting_config={},
        native_rank=0,
        native_score=0.0,
        provenance="MemoryLedger",
    )
    bound = space.bind_native(route, native, selector="q-0")
    result = ScaffoldExperimentRunner(
        strategy="dynamic",
        initial_routes=EVOLVE_MEM_ROUTES,
        candidate_routes=(route,),
        route_actions={route.key: bound},
        max_proposals=1,
    ).run(demo_records(seed=11))

    proposal = result["promotions"][0]["proposal"]
    assert proposal["action"]["native_action_id"] == "memory:add:v1"
    assert proposal["action"]["selector"] == "q-0"
