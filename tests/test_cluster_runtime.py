from __future__ import annotations

import json

import pytest

from evolvemem.cluster_candidates import ActionCandidate
from evolvemem.cluster_priority import PriorityDecision
from evolvemem.cluster_runtime import ClusterEvolutionRuntime, RuntimeConfig
from evolvemem.cluster_structure import StructureConfig


def _candidates() -> list[ActionCandidate]:
    return [
        ActionCandidate("native", "test", {"k": 1}, {"k": 1}, 0, 0.0),
        ActionCandidate("alternative", "test", {"k": 2}, {"k": 2}, 1, -0.01),
    ]


def test_feedback_must_be_from_a_later_round() -> None:
    runtime = ClusterEvolutionRuntime()
    runtime.select_and_register(
        query_ids=["q"],
        candidates=_candidates(),
        round_id=0,
        baseline_scores={"q": 0.4},
    )

    with pytest.raises(ValueError, match="later round"):
        runtime.resolve_feedback(
            query_id="q", round_id=0, score=0.5, observation_id="obs-0",
        )


def test_chronological_feedback_updates_profile_effect_and_is_idempotent() -> None:
    runtime = ClusterEvolutionRuntime(RuntimeConfig(
        structure_interval=100,
        structure_observation_fraction=0.0,
    ))
    decision = runtime.select_and_register(
        query_ids=["q"],
        candidates=_candidates(),
        round_id=0,
        baseline_scores={"q": 0.4},
    )

    assert decision.selected.action_id == "native"
    assert runtime.resolve_feedback(
        query_id="q", round_id=1, score=0.5, observation_id="obs-1",
    )
    assert not runtime.resolve_feedback(
        query_id="q", round_id=1, score=0.5, observation_id="obs-1",
    )
    assert runtime.profiles["q"]["native"] == [pytest.approx(0.1)]
    assert runtime.priority.lower_confidence_bound("global", "native") < 0.1


def test_persistence_restore_reproduces_next_decision_and_trace(tmp_path) -> None:
    runtime = ClusterEvolutionRuntime(RuntimeConfig(structure_interval=100))
    runtime.select_and_register(
        query_ids=["q"], candidates=_candidates(), round_id=0,
        baseline_scores={"q": 0.4},
    )
    runtime.resolve_feedback("q", round_id=1, score=0.55, observation_id="obs-1")
    state_path = tmp_path / "cluster_state.json"
    trace_path = tmp_path / "cluster_decisions.jsonl"
    runtime.persist(state_path)
    runtime.append_trace(trace_path)

    restored = ClusterEvolutionRuntime.restore(state_path)
    before = runtime.select(["q"], _candidates())
    after = restored.select(["q"], _candidates())

    assert before.selected.action_id == after.selected.action_id
    assert before.final_scores == after.final_scores
    payload = json.loads(trace_path.read_text().splitlines()[0])
    assert {"candidates", "posterior", "selected_action_id", "round_id"} <= payload.keys()


def test_runtime_automatically_evolves_global_scope_from_query_responses() -> None:
    runtime = ClusterEvolutionRuntime(RuntimeConfig(
        structure_interval=5,
        structure_observation_fraction=1.0,
        structure=StructureConfig(
            min_queries_per_child=3,
            min_action_support=3,
            min_mae_improvement=0.01,
            min_effect_gap=0.05,
            bootstrap_rounds=20,
            min_stability=0.7,
            random_seed=3,
        ),
    ))
    query_ids = [f"positive-{i}" for i in range(4)] + [f"negative-{i}" for i in range(4)]
    runtime.select_and_register(
        query_ids=query_ids,
        candidates=_candidates()[:1],
        round_id=0,
        baseline_scores={query_id: 0.5 for query_id in query_ids},
    )
    for query_id in query_ids:
        score = 0.62 if query_id.startswith("positive") else 0.38
        runtime.resolve_feedback(
            query_id,
            round_id=1,
            score=score,
            observation_id=f"obs:{query_id}",
        )

    assert len(runtime.priority.cluster_ids) == 2
    assert runtime.revision == 1
    assert runtime.structure_audit[-1]["decision"] == "split"
    summary = runtime.summary()
    assert summary["cluster_count"] == 2
    assert sum(summary["cluster_query_counts"].values()) == 8


def test_per_query_decision_trace_records_native_counterfactual_and_cluster_choice() -> None:
    runtime = ClusterEvolutionRuntime(RuntimeConfig(
        structure_interval=100,
        control_fraction=0.0,
        exploration_fraction=0.0,
        routing_confidence_threshold=0.0,
    ))
    candidates = _candidates()
    runtime.select_per_cluster(
        query_ids=["q"],
        candidates=candidates,
        round_id=2,
        baseline_scores={"q": 0.4},
        global_config=candidates[0].resulting_config,
    )

    trace = runtime.selection_for_query("q")

    assert trace["native_without_cluster"]["action_id"] == "native"
    assert trace["native_without_cluster"]["resulting_config"] == {"k": 1}
    assert trace["cluster_with_override"]["selected_action_id"] == "native"
    assert trace["cluster_with_override"]["effective_config"] == {"k": 1}
    assert trace["feedback_attribution_action_id"] == "native"
    assert [row["action_id"] for row in trace["candidates"]] == [
        "native", "alternative",
    ]


def test_route_metadata_includes_global_and_effective_config() -> None:
    runtime = ClusterEvolutionRuntime(RuntimeConfig(
        structure_interval=100,
        control_fraction=0.0,
        exploration_fraction=0.0,
        routing_confidence_threshold=0.0,
    ))
    candidates = _candidates()
    runtime.select_per_cluster(
        query_ids=["q"],
        candidates=candidates,
        round_id=0,
        baseline_scores={"q": 0.4},
        global_config=candidates[0].resulting_config,
    )

    effective, metadata = runtime.route("q", {"k": 7, "unchanged": True})

    assert metadata["global_config_without_cluster"] == {"k": 7, "unchanged": True}
    assert metadata["effective_config_with_cluster"] == effective
    assert metadata["native_action_id"] == "native"
    assert metadata["selected_action_id"] == "native"


def test_feedback_survives_structure_evolution_failure(monkeypatch) -> None:
    runtime = ClusterEvolutionRuntime(RuntimeConfig(structure_interval=1))
    runtime.select_and_register(
        query_ids=["q"], candidates=_candidates(), round_id=0,
        baseline_scores={"q": 0.4},
    )

    def fail_structure():
        raise RuntimeError("split failed")

    monkeypatch.setattr(runtime, "evolve_structure", fail_structure)

    assert runtime.resolve_feedback(
        "q", round_id=1, score=0.5, observation_id="obs-1",
    )
    assert runtime.feedback_history[-1]["query_id"] == "q"
    assert runtime.feedback_history[-1]["response"] == pytest.approx(0.1)


def _routing_candidates() -> list[ActionCandidate]:
    return [
        ActionCandidate(
            "native", "test", {}, {"max_context": 8}, 0, 0.0,
        ),
        ActionCandidate(
            "alternative", "test", {"max_context": 20},
            {"max_context": 20}, 1, -0.01,
        ),
    ]


def test_cluster_winner_is_not_reverted_by_first_member_adjustment(monkeypatch) -> None:
    runtime = ClusterEvolutionRuntime(RuntimeConfig(
        control_fraction=0.0,
        exploration_fraction=0.0,
        routing_confidence_threshold=0.0,
    ))
    candidates = _routing_candidates()
    alternative = candidates[1]

    def select_alternative(query_ids, eligible):
        assert [candidate.action_id for candidate in eligible] == [
            "native", "alternative",
        ]
        return PriorityDecision(
            selected=alternative,
            posterior={"global": 1.0},
            adjustments={"native": 0.0, "alternative": 0.1},
            final_scores={"native": 0.0, "alternative": 0.09},
        )

    monkeypatch.setattr(runtime, "select", select_alternative)

    runtime.select_per_cluster(
        query_ids=["q"], candidates=candidates, round_id=1,
        baseline_scores={"q": 0.4}, global_config={"max_context": 8},
    )

    selection = runtime.selection_for_query("q")["cluster_with_override"]
    assert selection["cluster_action_id"] == "alternative"
    assert selection["selected_action_id"] == "alternative"
    assert selection["override"] == {"max_context": 20}


def test_confidence_gate_registers_fallback_and_native_feedback_action(monkeypatch) -> None:
    runtime = ClusterEvolutionRuntime(RuntimeConfig(
        control_fraction=0.0,
        exploration_fraction=0.0,
        routing_confidence_threshold=0.6,
    ))
    runtime.priority.replace_clusters_for_test(
        cluster_ids=("left", "right"),
        query_posteriors={"q": {"left": 0.55, "right": 0.45}},
    )
    candidates = _routing_candidates()
    alternative = candidates[1]

    monkeypatch.setattr(runtime, "select", lambda query_ids, eligible: PriorityDecision(
        selected=alternative,
        posterior={"left": 0.55, "right": 0.45},
        adjustments={"native": 0.0, "alternative": 0.1},
        final_scores={"native": 0.0, "alternative": 0.09},
    ))

    runtime.select_per_cluster(
        query_ids=["q"], candidates=candidates, round_id=2,
        baseline_scores={"q": 0.4}, global_config={"max_context": 8},
    )
    effective, metadata = runtime.route("q", {"max_context": 8})

    selection = runtime.selection_for_query("q")["cluster_with_override"]
    assert selection["assignment_type"] == "fallback"
    assert selection["selected_action_id"] == "native"
    assert runtime.pending["q"].action_id == "native"
    assert metadata["assignment_type"] == "fallback"
    assert metadata["applied_override"] == {}
    assert effective == {"max_context": 8}


def test_unexecutable_candidate_is_excluded_from_cluster_reranking(monkeypatch) -> None:
    runtime = ClusterEvolutionRuntime(RuntimeConfig(
        control_fraction=0.0,
        exploration_fraction=0.0,
        routing_confidence_threshold=0.0,
    ))
    native = ActionCandidate("native", "test", {}, {"max_context": 8}, 0, 0.0)
    unavailable = ActionCandidate(
        "category-only", "test",
        {"per_category_overrides": {"5": {"max_context": 25}}},
        {"max_context": 8, "per_category_overrides": {"5": {"max_context": 25}}},
        1, -0.01,
    )

    def select_only_native(query_ids, eligible):
        assert [candidate.action_id for candidate in eligible] == ["native"]
        return PriorityDecision(
            selected=native,
            posterior={"global": 1.0},
            adjustments={"native": 0.0},
            final_scores={"native": 0.0},
        )

    monkeypatch.setattr(runtime, "select", select_only_native)
    runtime.select_per_cluster(
        query_ids=["q"], candidates=[native, unavailable], round_id=1,
        baseline_scores={"q": 0.4}, global_config={"max_context": 8},
    )

    trace = runtime.selection_for_query("q")
    assert trace["cluster_with_override"]["selected_action_id"] == "native"
    assert trace["ineligible_candidates"] == [{
        "action_id": "category-only",
        "reason": "no_executable_override",
    }]


def test_structure_and_effect_observations_are_disjoint() -> None:
    runtime = ClusterEvolutionRuntime(RuntimeConfig(
        structure_interval=100,
        structure_observation_fraction=1.0,
    ))
    runtime.select_and_register(
        query_ids=["q"], candidates=_candidates(), round_id=0,
        baseline_scores={"q": 0.4},
    )
    runtime.resolve_feedback("q", round_id=1, score=0.5, observation_id="obs")

    assert runtime.structure_profiles["q"]["native"] == [pytest.approx(0.1)]
    assert runtime.profiles == {}
    assert runtime.feedback_history[-1]["dataset_role"] == "structure"


def test_effect_adjustment_requires_20_fresh_same_global_observations() -> None:
    runtime = ClusterEvolutionRuntime(RuntimeConfig(
        structure_interval=10000,
        structure_observation_fraction=0.0,
        min_effect_support=20.0,
        effect_window_rounds=2,
        require_same_global_config=True,
    ))
    candidates = _routing_candidates()
    global_config = {"max_context": 8}

    for index in range(19):
        query_id = f"q-{index}"
        runtime.select_and_register(
            query_ids=[query_id], candidates=[candidates[1]], round_id=0,
            baseline_scores={query_id: 0.4},
            global_config=global_config,
        )
        runtime.resolve_feedback(
            query_id, round_id=1, score=0.6, observation_id=f"obs-{index}",
        )

    before = runtime.select_for_global_config(
        ["probe"], candidates, round_id=1, global_config=global_config,
    )
    assert before.selected.action_id == "native"
    assert before.adjustments["alternative"] == 0.0

    runtime.select_and_register(
        query_ids=["q-19"], candidates=[candidates[1]], round_id=0,
        baseline_scores={"q-19": 0.4},
        global_config=global_config,
    )
    runtime.resolve_feedback("q-19", round_id=1, score=0.6, observation_id="obs-19")

    enough = runtime.select_for_global_config(
        ["probe"], candidates, round_id=1, global_config=global_config,
    )
    stale = runtime.select_for_global_config(
        ["probe"], candidates, round_id=4, global_config=global_config,
    )
    mismatched = runtime.select_for_global_config(
        ["probe"], candidates, round_id=1,
        global_config={"max_context": 9},
    )
    assert enough.selected.action_id == "alternative"
    assert stale.selected.action_id == "native"
    assert mismatched.selected.action_id == "native"


def test_split_cooldown_blocks_structure_change_for_two_rounds(monkeypatch) -> None:
    runtime = ClusterEvolutionRuntime(RuntimeConfig(
        structure_interval=1,
        structure_observation_fraction=1.0,
        structure=StructureConfig(
            min_queries_per_child=2,
            min_action_support=2,
            min_mae_improvement=0.0,
            min_effect_gap=0.01,
            bootstrap_rounds=0,
            split_cooldown_rounds=2,
        ),
    ))
    runtime.last_structure_change_round = 1
    called = []

    monkeypatch.setattr(
        runtime,
        "evolve_structure",
        lambda *, round_id=None: called.append(round_id) or True,
    )
    runtime.resolved_observations = 1

    assert not runtime.maybe_evolve_structure(round_id=2)
    assert runtime.maybe_evolve_structure(round_id=3)
    assert called == [3]


def test_control_and_exploration_cohorts_are_stable_across_rounds() -> None:
    runtime = ClusterEvolutionRuntime(RuntimeConfig(
        control_fraction=0.25,
        exploration_fraction=0.25,
        routing_confidence_threshold=0.0,
    ))
    query_ids = [f"q-{index}" for index in range(100)]
    baseline_scores = {query_id: 0.4 for query_id in query_ids}
    candidates = _routing_candidates()

    runtime.select_per_cluster(
        query_ids=query_ids,
        candidates=candidates,
        round_id=2,
        baseline_scores=baseline_scores,
        global_config={"max_context": 8},
        seed=7,
    )
    first_control = set(runtime.control_queries)
    runtime.select_per_cluster(
        query_ids=query_ids,
        candidates=candidates,
        round_id=3,
        baseline_scores=baseline_scores,
        global_config={"max_context": 8},
        seed=7,
    )

    assert runtime.control_queries == first_control
