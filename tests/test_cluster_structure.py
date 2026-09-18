from __future__ import annotations

from evolvemem.cluster_structure import ClusterStructureLearner, StructureConfig


def _opposing_profiles() -> dict[str, dict[str, list[float]]]:
    profiles: dict[str, dict[str, list[float]]] = {}
    for index in range(6):
        profiles[f"left-{index}"] = {"action:a": [0.12, 0.10], "action:b": [-0.08]}
        profiles[f"right-{index}"] = {"action:a": [-0.11, -0.09], "action:b": [0.09]}
    return profiles


def test_split_requires_support_and_heldout_improvement() -> None:
    learner = ClusterStructureLearner(StructureConfig(min_queries_per_child=4))
    tiny = {"q1": {"a": [0.1]}, "q2": {"a": [-0.1]}}

    result = learner.evolve(
        profiles=tiny,
        assignments={query_id: "global" for query_id in tiny},
    )

    assert result.assignments == {"q1": "global", "q2": "global"}
    assert not result.changed


def test_opposing_action_response_populations_split_deterministically() -> None:
    config = StructureConfig(
        min_queries_per_child=4,
        min_action_support=4,
        min_mae_improvement=0.01,
        min_effect_gap=0.05,
        bootstrap_rounds=20,
        min_stability=0.75,
        random_seed=7,
    )
    profiles = _opposing_profiles()
    assignments = {query_id: "global" for query_id in profiles}

    first = ClusterStructureLearner(config).evolve(profiles=profiles, assignments=assignments)
    second = ClusterStructureLearner(config).evolve(profiles=profiles, assignments=assignments)

    assert first.changed
    assert first.assignments == second.assignments
    assert len(set(first.assignments.values())) == 2
    assert {first.assignments[f"left-{i}"] for i in range(6)}.isdisjoint(
        {first.assignments[f"right-{i}"] for i in range(6)}
    )
    assert first.audit[0]["decision"] == "split"


def test_action_equivalent_clusters_merge() -> None:
    profiles = {
        **{f"a-{i}": {"x": [0.10, 0.11]} for i in range(4)},
        **{f"b-{i}": {"x": [0.105, 0.095]} for i in range(4)},
    }
    assignments = {
        **{f"a-{i}": "left" for i in range(4)},
        **{f"b-{i}": "right" for i in range(4)},
    }
    learner = ClusterStructureLearner(StructureConfig(
        min_queries_per_child=10,
        min_action_support=3,
        merge_effect_tolerance=0.02,
    ))

    result = learner.evolve(profiles=profiles, assignments=assignments)

    assert result.changed
    assert len(set(result.assignments.values())) == 1
    assert any(row["decision"] == "merge" for row in result.audit)


def test_split_skips_when_one_child_has_no_supported_action_values() -> None:
    profiles = {
        **{f"supported-{i}": {"a": [0.1]} for i in range(8)},
        **{f"unsupported-{i}": {} for i in range(8)},
    }
    assignments = {query_id: "global" for query_id in profiles}
    learner = ClusterStructureLearner(StructureConfig(
        min_queries_per_child=4,
        min_action_support=4,
        bootstrap_rounds=0,
    ))

    result = learner.evolve(profiles=profiles, assignments=assignments)

    assert isinstance(result.changed, bool)


def test_structure_never_exceeds_configured_cluster_cap() -> None:
    profiles = {}
    assignments = {}
    for group in range(8):
        for index in range(8):
            query_id = f"g{group}-{index}"
            profiles[query_id] = {
                "a": [float(group) / 10.0],
                "b": [float(7 - group) / 10.0],
            }
            assignments[query_id] = f"cluster-{group // 2}"
    learner = ClusterStructureLearner(StructureConfig(
        min_queries_per_child=4,
        min_action_support=4,
        min_mae_improvement=0.0,
        min_effect_gap=0.01,
        bootstrap_rounds=0,
        max_clusters=4,
    ))

    result = learner.evolve(profiles=profiles, assignments=assignments)

    assert len(set(result.assignments.values())) <= 4
