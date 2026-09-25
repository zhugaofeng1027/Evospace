from __future__ import annotations

import json
from pathlib import Path

import pytest

from evolvemem.cluster_candidates import ActionCandidate
from evolvemem.scaffold_actions import ScopedConfiguration
from evolvemem.scaffold_live import (
    ALL_ROUTE_KEYS,
    ARM_DYNAMIC,
    ARM_FULL9,
    NATIVE_ROUTE_KEYS,
    bind_and_apply,
    build_split_manifest,
    configs_for_qa,
    initial_active_routes,
    merge_target_rows,
    predecessor_status,
    proposal_eligibility,
    promote_route,
    promotion_guard,
    scope_memory_additions,
    target_for_route,
)
from scripts.run_scaffold_evolution_live import (
    filter_manager_candidates,
    full_pool_guard,
    full_population_manifest,
    repair_resume_manifest_compatible,
)


def _qa(conversation: str, qid: str, category: int) -> dict:
    return {
        "_sample_id": conversation,
        "question": f"question {qid}",
        "category": category,
        "meta": {"qid": qid},
    }


def _row(conversation: str, qid: str, category: int, f1: float) -> dict:
    return {
        "qid": qid,
        "question": f"question {qid}",
        "category": category,
        "f1": f1,
        "prediction": f"p-{f1}",
        "trajectory": {
            "input": {"sample_id": conversation},
            "layer_metrics": {"failure_layer": "retrieval"},
        },
    }


def _candidate(action_id: str, patch: dict) -> ActionCandidate:
    return ActionCandidate(
        action_id=action_id,
        source="test",
        patch=patch,
        resulting_config=dict(patch),
        native_rank=0,
        native_score=0.0,
        provenance="unit",
    )


def test_arm_initial_route_sets_match_protocol() -> None:
    assert set(initial_active_routes(ARM_DYNAMIC)) == set(NATIVE_ROUTE_KEYS)
    assert len(initial_active_routes(ARM_DYNAMIC)) == 2
    assert set(initial_active_routes(ARM_FULL9)) == set(ALL_ROUTE_KEYS)
    assert len(initial_active_routes(ARM_FULL9)) == 9
    assert len({tuple(key.split(":")) for key in ALL_ROUTE_KEYS}) == 9


def test_multiseed_runner_skips_completed_seed_and_clears_failure_markers() -> None:
    source = (
        Path(__file__).parents[1] / "scripts/run_scaffold_evolution_live.py"
    ).read_text(encoding="utf-8")

    assert "if completed_path.exists() and report_path.exists():" in source
    assert source.count('(output_root / "FAILED.json").unlink(missing_ok=True)') == 1
    assert source.count('(root / "FAILED.json").unlink(missing_ok=True)') == 1


def test_repair_resume_manifest_allows_only_runner_and_memory_runtime_hashes() -> None:
    original = {
        "arm": "D",
        "rounds": 8,
        "code_sha256": {
            "runner": "old-runner",
            "live_core": "live",
            "scaffold_actions": "actions",
            "qualified_runtime": "qualified",
            "memory_runtime": "old-memory",
        },
    }
    repaired = json.loads(json.dumps(original))
    repaired["code_sha256"]["runner"] = "new-runner"
    repaired["code_sha256"]["memory_runtime"] = "new-memory"
    assert repair_resume_manifest_compatible(original, repaired)

    changed_protocol = json.loads(json.dumps(repaired))
    changed_protocol["rounds"] = 7
    assert not repair_resume_manifest_compatible(original, changed_protocol)

    changed_core = json.loads(json.dumps(repaired))
    changed_core["code_sha256"]["live_core"] = "new-live"
    assert not repair_resume_manifest_compatible(original, changed_core)


def test_dynamic_promotes_but_f9_stays_full() -> None:
    promoted = promote_route(NATIVE_ROUTE_KEYS, "query:memory", arm=ARM_DYNAMIC)
    assert set(promoted) == {*NATIVE_ROUTE_KEYS, "query:memory"}
    assert promote_route(ALL_ROUTE_KEYS, "query:memory", arm=ARM_FULL9) == ALL_ROUTE_KEYS


def test_dynamic_proposals_exploit_active_routes_before_expansion() -> None:
    active = initial_active_routes(ARM_DYNAMIC)
    initial = proposal_eligibility(
        ARM_DYNAMIC,
        active_routes=active,
        episodes=[],
        dynamic_expansion_patience=2,
        f9_global_patience=2,
    )
    assert initial["mode"] == "active_only"
    assert set(initial["eligible_routes"]) == set(active)

    one_rejection = [{"route": "global:retrieval", "accepted": False}]
    assert set(proposal_eligibility(
        ARM_DYNAMIC,
        active_routes=active,
        episodes=one_rejection,
        dynamic_expansion_patience=2,
        f9_global_patience=2,
    )["eligible_routes"]) == set(active)

    stagnated = one_rejection + [
        {"route": "category:harness", "accepted": False}
    ]
    opened = proposal_eligibility(
        ARM_DYNAMIC,
        active_routes=active,
        episodes=stagnated,
        dynamic_expansion_patience=2,
        f9_global_patience=2,
    )
    assert opened["mode"] == "expansion_open"
    assert set(opened["eligible_routes"]) == set(ALL_ROUTE_KEYS)

    promoted = promote_route(active, "category:retrieval", arm=ARM_DYNAMIC)
    recovered = proposal_eligibility(
        ARM_DYNAMIC,
        active_routes=promoted,
        episodes=stagnated + [
            {"route": "category:retrieval", "accepted": True}
        ],
        dynamic_expansion_patience=2,
        f9_global_patience=2,
    )
    assert recovered["mode"] == "active_only"
    assert set(recovered["eligible_routes"]) == set(promoted)


def test_f9_proposals_are_global_first_then_sticky_full9() -> None:
    active = initial_active_routes(ARM_FULL9)
    global_routes = {route for route in ALL_ROUTE_KEYS if route.startswith("global:")}
    initial = proposal_eligibility(
        ARM_FULL9,
        active_routes=active,
        episodes=[],
        dynamic_expansion_patience=2,
        f9_global_patience=2,
    )
    assert initial["mode"] == "global_only"
    assert set(initial["eligible_routes"]) == global_routes

    history = [
        {"route": "global:retrieval", "accepted": False},
        {"route": "global:memory", "accepted": True},
        {"route": "global:harness", "accepted": False},
    ]
    assert set(proposal_eligibility(
        ARM_FULL9,
        active_routes=active,
        episodes=history,
        dynamic_expansion_patience=2,
        f9_global_patience=2,
    )["eligible_routes"]) == global_routes

    history.append({"route": "global:retrieval", "accepted": False})
    opened = proposal_eligibility(
        ARM_FULL9,
        active_routes=active,
        episodes=history,
        dynamic_expansion_patience=2,
        f9_global_patience=2,
    )
    assert opened["mode"] == "full9"
    assert set(opened["eligible_routes"]) == set(ALL_ROUTE_KEYS)

    history.append({"route": "category:retrieval", "accepted": True})
    assert proposal_eligibility(
        ARM_FULL9,
        active_routes=active,
        episodes=history,
        dynamic_expansion_patience=2,
        f9_global_patience=2,
    )["mode"] == "full9"


def test_manager_candidate_filter_enforces_policy_subset() -> None:
    candidates = {route: {"route_key": route} for route in ALL_ROUTE_KEYS}
    policy = proposal_eligibility(
        ARM_FULL9,
        active_routes=initial_active_routes(ARM_FULL9),
        episodes=[],
        dynamic_expansion_patience=2,
        f9_global_patience=2,
    )
    filtered = filter_manager_candidates(candidates, policy)
    assert set(filtered) == {
        route for route in ALL_ROUTE_KEYS if route.startswith("global:")
    }


def test_manager_candidate_filter_skips_unavailable_eligible_routes() -> None:
    policy = {
        "eligible_routes": ["global:harness", "global:memory", "global:retrieval"]
    }
    candidates = {
        "global:memory": {"route_key": "global:memory"},
        "query:memory": {"route_key": "query:memory"},
    }
    assert list(filter_manager_candidates(candidates, policy)) == ["global:memory"]

    with pytest.raises(RuntimeError, match="no executable candidates"):
        filter_manager_candidates({"query:memory": candidates["query:memory"]}, policy)


def test_conversation_split_is_deterministic_disjoint_and_round_sliced() -> None:
    qa = [
        _qa(f"c{conversation}", f"q{conversation}-{question}", (conversation % 5) + 1)
        for conversation in range(20)
        for question in range(2)
    ]
    first = build_split_manifest(qa, seed=7, action_rounds=7)
    second = build_split_manifest(list(reversed(qa)), seed=7, action_rounds=7)
    assert first.sha256 == second.sha256
    assert first.qid_to_split == second.qid_to_split
    for conversation in {item["_sample_id"] for item in qa}:
        assigned = {
            first.qid_to_split[item["meta"]["qid"]]
            for item in qa
            if item["_sample_id"] == conversation
        }
        assert len(assigned) == 1
    split_sets = [first.qids(split) for split in (
        "evolution_train", "promotion_validation", "future_test"
    )]
    assert all(split_sets)
    assert not (split_sets[0] & split_sets[1])
    assert not (split_sets[0] & split_sets[2])
    assert not (split_sets[1] & split_sets[2])
    assert set().union(*split_sets) == {item["meta"]["qid"] for item in qa}
    validation_slices = [
        first.qids("promotion_validation", validation_slice=index)
        for index in range(7)
    ]
    assert set().union(*validation_slices) == first.qids("promotion_validation")
    assert sum(len(value) for value in validation_slices) == len(
        first.qids("promotion_validation")
    )


def test_route_target_uses_only_weakest_train_category() -> None:
    qa = [_qa("c1", "q1", 1), _qa("c2", "q2", 2), _qa("c3", "q3", 2)]
    train = [_row("c1", "q1", 1, 0.8), _row("c2", "q2", 2, 0.1)]
    category = target_for_route("category:retrieval", qa_items=qa, train_rows=train)
    query = target_for_route("query:retrieval", qa_items=qa, train_rows=train)
    global_target = target_for_route("global:retrieval", qa_items=qa, train_rows=train)
    assert category.category == "2"
    assert category.target_qids == frozenset({"q2", "q3"})
    assert query.target_qids == category.target_qids
    assert query.selector_policy.startswith("per_query")
    assert global_target.target_qids == frozenset({"q1", "q2", "q3"})


def test_query_patch_is_materialized_per_qid_without_category_leakage() -> None:
    qa = [_qa("c1", "q1", 1), _qa("c2", "q2", 2), _qa("c3", "q3", 2)]
    train = [_row("c1", "q1", 1, 0.8), _row("c2", "q2", 2, 0.1)]
    target = target_for_route("query:retrieval", qa_items=qa, train_rows=train)
    state = ScopedConfiguration.from_config({
        "fusion_mode": "keyword_only",
        "semantic_top_k": 0,
        "keyword_top_k": 5,
    })
    updated, actions = bind_and_apply(
        state,
        route_key="query:retrieval",
        candidate=_candidate("native-rrf", {"fusion_mode": "rrf", "semantic_top_k": 15}),
        target=target,
    )
    configs = configs_for_qa(updated, qa)
    assert len(actions) == 2
    assert configs["q1"]["fusion_mode"] == "keyword_only"
    assert configs["q2"]["fusion_mode"] == "rrf"
    assert configs["q3"]["fusion_mode"] == "rrf"
    assert updated.category_overrides == {}
    assert set(updated.query_overrides) == {"q2", "q3"}


def test_global_harness_flattens_selected_native_category_patch() -> None:
    qa = [_qa("c1", "q1", 1), _qa("c2", "q2", 2)]
    train = [_row("c1", "q1", 1, 0.8), _row("c2", "q2", 2, 0.1)]
    target = target_for_route("global:harness", qa_items=qa, train_rows=train)
    state = ScopedConfiguration.from_config({"answer_style": "concise"})
    updated, _ = bind_and_apply(
        state,
        route_key="global:harness",
        candidate=_candidate(
            "native-harness",
            {"per_category_overrides": {"2": {"answer_style": "verbatim"}}},
        ),
        target=target,
    )
    assert updated.global_config["answer_style"] == "verbatim"
    assert "per_category_overrides" not in updated.global_config


def test_global_harness_uses_explicit_diagnosis_category_when_patch_has_many() -> None:
    qa = [_qa("c1", "q1", 1), _qa("c2", "q2", 2)]
    train = [_row("c1", "q1", 1, 0.8), _row("c2", "q2", 2, 0.1)]
    base = target_for_route("global:harness", qa_items=qa, train_rows=train)
    target = type(base)(
        base.route_key,
        base.selector_policy,
        "2",
        base.target_qids,
    )
    state = ScopedConfiguration.from_config({"answer_style": "concise"})
    updated, _ = bind_and_apply(
        state,
        route_key="global:harness",
        candidate=_candidate(
            "native-harness-many",
            {
                "per_category_overrides": {
                    "1": {"answer_style": "brief"},
                    "2": {"answer_style": "verbatim"},
                }
            },
        ),
        target=target,
    )
    assert updated.global_config["answer_style"] == "verbatim"


def test_memory_scope_enforces_global_category_and_query_visibility() -> None:
    qa = [_qa("c1", "q1", 1), _qa("c2", "q2", 2), _qa("c3", "q3", 2)]
    train = [_row("c1", "q1", 1, 0.8), _row("c2", "q2", 2, 0.1)]
    additions = [{"memory_id": "m1", "target_qids": ["q2"], "content": "x"}]

    global_target = target_for_route("global:memory", qa_items=qa, train_rows=train)
    global_rows = scope_memory_additions(
        additions, route_key="global:memory", target=global_target
    )
    assert "target_qids" not in global_rows[0]

    category_target = target_for_route("category:memory", qa_items=qa, train_rows=train)
    category_rows = scope_memory_additions(
        additions, route_key="category:memory", target=category_target
    )
    assert category_rows[0]["target_qids"] == ["q2", "q3"]

    query_target = target_for_route("query:memory", qa_items=qa, train_rows=train)
    query_rows = scope_memory_additions(
        additions, route_key="query:memory", target=query_target
    )
    assert query_rows[0]["target_qids"] == ["q2"]
    with pytest.raises(RuntimeError, match="escaped"):
        scope_memory_additions(
            [{"target_qids": ["q1"]}],
            route_key="query:memory",
            target=query_target,
        )


def test_merge_and_guard_use_only_targeted_fresh_validation_rows() -> None:
    before = [
        _row("c1", "q1", 1, 0.2),
        _row("c2", "q2", 2, 0.2),
        _row("c3", "q3", 2, 0.2),
    ]
    candidate_targets = [
        _row("c2", "q2", 2, 0.5),
        _row("c3", "q3", 2, 0.1),
    ]
    merged = merge_target_rows(before, candidate_targets, target_qids={"q2", "q3"})
    guard = promotion_guard(
        before,
        merged,
        validation_qids={"q2", "q3"},
        target_qids={"q2", "q3"},
        max_harm_rate=0.5,
        min_support=2,
    )
    assert guard["accepted"] is True
    assert guard["mean_gain_pp"] == pytest.approx(10.0)
    assert guard["harm_rate"] == 0.5
    rejected = promotion_guard(
        before,
        merged,
        validation_qids={"q2"},
        target_qids={"q2", "q3"},
        max_harm_rate=0.5,
        min_support=2,
    )
    assert rejected["accepted"] is False
    assert rejected["support_ok"] is False


def test_native_full_manifest_does_not_split_qids() -> None:
    qa = [_qa("c1", "q1", 1), _qa("c2", "q2", 2), _qa("c3", "q3", 3)]
    manifest = full_population_manifest(qa, seed=7)
    assert manifest["data_flow"] == "native_full"
    assert manifest["split_performed"] is False
    assert manifest["qa_count"] == 3
    assert manifest["diagnosis_population"] == "all_qids"
    assert manifest["acceptance_population"] == "all_qids"


def test_native_full_guard_uses_strict_gain_over_complete_pool() -> None:
    before = [
        _row("c1", "q1", 1, 0.2),
        _row("c2", "q2", 2, 0.2),
        _row("c3", "q3", 2, 0.2),
    ]
    candidate = [
        _row("c1", "q1", 1, 0.2),
        _row("c2", "q2", 2, 0.5),
        _row("c3", "q3", 2, 0.1),
    ]
    guard = full_pool_guard(before, candidate)
    assert guard["rule"] == "strict_full_pool_token_f1_gain"
    assert guard["population_count"] == 3
    assert guard["accepted"] is True
    assert guard["mean_gain_pp"] == pytest.approx(100.0 * (0.8 / 3 - 0.2))
    assert guard["improved_count"] == 1
    assert guard["harm_count"] == 1

    tied = full_pool_guard(before, before)
    assert tied["accepted"] is False
    assert tied["mean_gain_pp"] == pytest.approx(0.0)


def test_predecessor_gate_is_fail_closed(tmp_path: Path) -> None:
    assert predecessor_status(tmp_path)["ready"] is False
    for name in ("completed.json", "REPORT.json", "status.json"):
        (tmp_path / name).write_text(
            json.dumps({"status": "completed"}), encoding="utf-8"
        )
    receipt = predecessor_status(tmp_path)
    assert receipt["ready"] is True
    (tmp_path / "status.json").write_text(
        json.dumps({"status": "running"}), encoding="utf-8"
    )
    assert predecessor_status(tmp_path)["ready"] is False
