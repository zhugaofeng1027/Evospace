from __future__ import annotations

import pytest

from evolvemem.cluster_candidates import ActionCandidate
from evolvemem.diagnosis import DiagnosisReport
from evolvemem.extractor import ExtractionConfig
from evolvemem.multi_retriever import RetrievalConfig
from evolvemem.scaffold_actions import (
    ExistingActionSpace,
    ScopedAction,
    ScopedConfiguration,
    memory_action_candidate,
)
from evolvemem.scaffold_evolution import ScaffoldRoute


def _candidate(action_id: str, patch: dict) -> ActionCandidate:
    return ActionCandidate(
        action_id=action_id,
        source="native_test",
        patch=patch,
        resulting_config=dict(patch),
        native_rank=0,
        native_score=0.0,
        provenance="unit",
    )


def test_category_retrieval_reuses_native_patch_without_global_leakage() -> None:
    space = ExistingActionSpace(current_config={
        "fusion_mode": "keyword_only",
        "semantic_top_k": 0,
        "per_category_overrides": {},
    })
    candidate = _candidate(
        "native_rrf",
        {"fusion_mode": "rrf", "semantic_top_k": 15},
    )
    projected = space.project(candidate, mechanism="retrieval")
    action = space.bind(
        ScaffoldRoute("category", "retrieval"),
        projected,
        selector="3",
    )
    state = ScopedConfiguration.from_config(space.current_config)
    updated = state.apply(action)

    assert updated.global_config["fusion_mode"] == "keyword_only"
    assert updated.materialize(category="3")["per_category_overrides"]["3"] == {
        "fusion_mode": "rrf",
        "semantic_top_k": 15,
    }
    assert updated.materialize(category="4")["per_category_overrides"] == {}
    assert action.candidate.source == "native_test"


def test_one_native_retrieval_action_can_be_bound_to_global_or_category_scope() -> None:
    space = ExistingActionSpace(current_config={"fusion_mode": "keyword_only"})
    native = _candidate("native_rrf", {"fusion_mode": "rrf"})
    projected = space.project(native, mechanism="retrieval")

    global_action = space.bind(
        ScaffoldRoute("global", "retrieval"), projected
    )
    category_action = space.bind(
        ScaffoldRoute("category", "retrieval"), projected, selector="3"
    )
    assert global_action.candidate.patch == category_action.candidate.patch
    assert global_action.native_action_id == category_action.native_action_id

    global_state = ScopedConfiguration.from_config(space.current_config).apply(
        global_action
    )
    category_state = ScopedConfiguration.from_config(space.current_config).apply(
        category_action
    )
    assert global_state.materialize_retrieval_config().fusion_mode == "rrf"
    assert category_state.materialize_retrieval_config(category="3").fusion_mode == "rrf"
    assert category_state.materialize_retrieval_config(category="4").fusion_mode == "keyword_only"


def test_category_harness_can_reuse_native_nested_override_action() -> None:
    space = ExistingActionSpace(current_config={"answer_style": "concise"})
    native = _candidate(
        "native_category_harness",
        {"per_category_overrides": {"3": {"answer_style": "strict"}}},
    )
    projected = space.project(native, mechanism="harness")
    action = space.bind(
        ScaffoldRoute("category", "harness"), projected, selector="3"
    )
    updated = ScopedConfiguration.from_config(space.current_config).apply(action)

    assert updated.materialize_retrieval_config(category="3").answer_style == "strict"
    assert updated.materialize_retrieval_config(category="4").answer_style == "concise"


def test_bind_native_is_the_one_step_scope_rebinding_api() -> None:
    space = ExistingActionSpace(current_config={"fusion_mode": "first_found"})
    native = _candidate(
        "native_mixed",
        {"fusion_mode": "rrf", "answer_style": "strict"},
    )

    action = space.bind_native(
        ScaffoldRoute("category", "retrieval"), native, selector="3"
    )
    assert action.candidate.patch == {"fusion_mode": "rrf"}
    assert action.native_action_id == native.action_id


def test_scoped_action_round_trip_preserves_native_candidate() -> None:
    space = ExistingActionSpace(current_config={})
    action = space.bind_native(
        ScaffoldRoute("category", "retrieval"),
        _candidate("native_rrf", {"fusion_mode": "rrf"}),
        selector="3",
    )

    restored = ScopedAction.from_dict(action.to_dict())
    assert restored.action_id == action.action_id
    assert restored.native_action_id == "native_rrf"
    assert restored.candidate.patch == {"fusion_mode": "rrf"}


def test_query_harness_action_is_ephemeral_and_uses_existing_config_fields() -> None:
    space = ExistingActionSpace(current_config={"answer_style": "concise"})
    candidate = space.project(
        _candidate("native_prompt", {"answer_style": "strict"}),
        mechanism="harness",
    )
    action = space.bind(
        ScaffoldRoute("query", "harness"), candidate, selector="q-7"
    )
    updated = ScopedConfiguration.from_config(space.current_config).apply(action)

    assert updated.global_config["answer_style"] == "concise"
    assert updated.materialize(qid="q-7")["answer_style"] == "strict"
    assert updated.materialize(qid="q-8")["answer_style"] == "concise"


def test_memory_action_reuses_ledger_operation_vocabulary() -> None:
    candidate = memory_action_candidate(
        "pin-existing",
        operation="ADD",
        payload={"memory_ids": ["M000001"], "target_qids": ["q-1"]},
    )
    space = ExistingActionSpace(current_config={})
    action = space.bind(
        ScaffoldRoute("query", "memory"), candidate, selector="q-1"
    )
    updated = ScopedConfiguration.from_config({}).apply(action)

    assert updated.memory_actions[0]["operation"] == "ADD"
    assert updated.memory_actions[0]["selector"] == "q-1"

    with pytest.raises(ValueError, match="unsupported memory operation"):
        memory_action_candidate("bad", operation="INVENT")


def test_category_route_flattens_native_category_override_patch() -> None:
    """A native category patch stays one level deep after rebinding."""

    space = ExistingActionSpace(current_config={
        "per_category_overrides": {"3": {"semantic_top_k": 5}},
    })
    native = _candidate(
        "native_category_patch",
        {"per_category_overrides": {"3": {"fusion_mode": "rrf"}}},
    )
    projected = space.project(native, mechanism="retrieval")
    action = space.bind(
        ScaffoldRoute("category", "retrieval"), projected, selector="3"
    )
    updated = ScopedConfiguration.from_config(space.current_config).apply(action)

    assert updated.materialize(category="3")["per_category_overrides"]["3"] == {
        "semantic_top_k": 5,
        "fusion_mode": "rrf",
    }


def test_category_override_merge_normalizes_integer_native_keys() -> None:
    space = ExistingActionSpace(current_config={
        "per_category_overrides": {3: {"semantic_top_k": 5}},
    })
    action = space.bind(
        ScaffoldRoute("category", "retrieval"),
        space.project(_candidate("native_rrf", {"fusion_mode": "rrf"}), mechanism="retrieval"),
        selector="3",
    )
    updated = ScopedConfiguration.from_config(space.current_config).apply(action)

    assert updated.materialize(category=3)["per_category_overrides"] == {
        "3": {"semantic_top_k": 5, "fusion_mode": "rrf"},
    }
    assert updated.materialize(category="3")["per_category_overrides"] == {
        "3": {"semantic_top_k": 5, "fusion_mode": "rrf"},
    }


def test_global_native_category_patch_merges_integer_existing_key() -> None:
    state = ScopedConfiguration.from_config({
        "per_category_overrides": {3: {"semantic_top_k": 5}},
    })
    action = ExistingActionSpace(current_config={}).bind(
        ScaffoldRoute("global", "retrieval"),
        _candidate(
            "native_category_patch",
            {"per_category_overrides": {"3": {"fusion_mode": "rrf"}}},
        ),
    )

    updated = state.apply(action)
    assert updated.global_config["per_category_overrides"] == {
        "3": {"semantic_top_k": 5, "fusion_mode": "rrf"},
    }


def test_query_native_category_patch_merges_integer_existing_key() -> None:
    state = ScopedConfiguration.from_config({
        "per_category_overrides": {3: {"semantic_top_k": 5}},
    })
    action = ExistingActionSpace(current_config={}).bind(
        ScaffoldRoute("query", "retrieval"),
        _candidate(
            "native_category_patch",
            {"per_category_overrides": {"3": {"fusion_mode": "rrf"}}},
        ),
        selector="q-1",
    )

    updated = state.apply(action)
    assert updated.materialize(qid="q-1")["per_category_overrides"] == {
        "3": {"semantic_top_k": 5, "fusion_mode": "rrf"},
    }


def test_materialize_retrieval_config_returns_native_dataclass() -> None:
    space = ExistingActionSpace(current_config=RetrievalConfig(
        fusion_mode="keyword_only",
        semantic_top_k=0,
    ))
    native = _candidate("native_rrf", {"fusion_mode": "rrf"})
    action = space.bind(
        ScaffoldRoute("category", "retrieval"),
        space.project(native, mechanism="retrieval"),
        selector="3",
    )
    updated = ScopedConfiguration.from_config(space.current_config).apply(action)

    config = updated.materialize_retrieval_config(category="3")
    assert isinstance(config, RetrievalConfig)
    assert config.fusion_mode == "rrf"
    assert config.semantic_top_k == 0
    assert config.per_category_overrides == {}


def test_projection_keeps_native_action_identity_when_scope_changes() -> None:
    space = ExistingActionSpace(current_config={"fusion_mode": "first_found"})
    native = _candidate("recipe:rrf_fusion:v1", {"fusion_mode": "rrf"})

    projected = space.project(native, mechanism="retrieval")
    action = space.bind(
        ScaffoldRoute("category", "retrieval"), projected, selector="3"
    )

    assert projected.action_id == native.action_id
    assert action.native_action_id == native.action_id
    assert action.action_id.startswith("category:retrieval:")


def test_memory_route_reuses_extraction_config_fields_at_category_scope() -> None:
    space = ExistingActionSpace(current_config={})
    native = _candidate("native_extraction", {"window_size": 24})
    action = space.bind(
        ScaffoldRoute("category", "memory"),
        space.project(native, mechanism="memory"),
        selector="3",
    )
    updated = ScopedConfiguration.from_config(
        {}, extraction_config=ExtractionConfig(window_size=40)
    ).apply(action)

    assert updated.materialize_extraction_config(category="3").window_size == 24
    assert updated.materialize_extraction_config(category="4").window_size == 40


def test_memory_scope_precedence_is_global_then_category_then_query() -> None:
    state = ScopedConfiguration.from_config(
        {}, extraction_config=ExtractionConfig(window_size=40)
    )
    space = ExistingActionSpace(current_config={})
    category_action = space.bind(
        ScaffoldRoute("category", "memory"),
        space.project(_candidate("cat", {"window_size": 30}), mechanism="memory"),
        selector="3",
    )
    query_action = space.bind(
        ScaffoldRoute("query", "memory"),
        space.project(_candidate("query", {"window_size": 20}), mechanism="memory"),
        selector="q-1",
    )
    # Apply query first to ensure precedence does not depend on insertion order.
    state = state.apply(query_action).apply(category_action)

    assert state.materialize_extraction_config(category="3", qid="q-1").window_size == 20
    assert state.materialize_extraction_config(category="3", qid="q-2").window_size == 30


def test_from_diagnosis_keeps_native_retrieval_and_extraction_candidates() -> None:
    report = DiagnosisReport(
        parameter_suggestions={"fusion_mode": "rrf"},
        extraction_improvements={"window_size": 24},  # type: ignore[arg-type]
    )
    space = ExistingActionSpace.from_diagnosis(
        report=report,
        current_config=RetrievalConfig(fusion_mode="keyword_only"),
        extraction_config=ExtractionConfig(window_size=40),
    )

    retrieval = space.candidates("retrieval")
    memory = space.candidates("memory")
    assert any(candidate.patch.get("fusion_mode") == "rrf" for candidate in retrieval)
    assert any(candidate.patch.get("window_size") == 24 for candidate in memory)
