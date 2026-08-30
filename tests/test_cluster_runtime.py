from __future__ import annotations

import json

import pytest

from evolvemem.cluster_candidates import ActionCandidate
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
    runtime = ClusterEvolutionRuntime(RuntimeConfig(structure_interval=100))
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
