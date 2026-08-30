from __future__ import annotations

import math

import pytest

from evolvemem.cluster_candidates import ActionCandidate
from evolvemem.cluster_priority import ClusterPriorityModel


def _candidate(action_id: str, rank: int) -> ActionCandidate:
    return ActionCandidate(
        action_id=action_id,
        source="test",
        patch={"keyword_top_k": rank + 2},
        resulting_config={"keyword_top_k": rank + 2},
        native_rank=rank,
        native_score=-0.01 * rank,
    )


def test_initial_state_is_one_global_cluster_and_native_fallback() -> None:
    model = ClusterPriorityModel(override_margin=0.01)
    candidates = [_candidate("native", 0), _candidate("alternative", 1)]

    decision = model.select("run", candidates)

    assert model.cluster_ids == ("global",)
    assert model.posterior("run") == {"global": 1.0}
    assert decision.selected.action_id == "native"
    assert decision.adjustments == {"native": 0.0, "alternative": 0.0}


def test_supported_positive_cluster_residual_can_override_native_rank() -> None:
    model = ClusterPriorityModel(
        override_margin=0.01,
        shrinkage_kappa=2.0,
        lcb_z=1.0,
        prior_std=0.01,
    )
    for index in range(30):
        model.observe(
            query_id=f"history-{index}",
            action_id="alternative",
            response=0.08,
            posterior={"global": 1.0},
        )

    decision = model.select("new-query", [_candidate("native", 0), _candidate("alternative", 1)])

    assert decision.selected.action_id == "alternative"
    assert decision.adjustments["alternative"] > 0.01


def test_posterior_is_marginalized_and_serialization_is_deterministic() -> None:
    model = ClusterPriorityModel()
    model.replace_clusters_for_test(
        cluster_ids=("left", "right"),
        query_posteriors={"q": {"left": 0.25, "right": 0.75}},
    )
    for _ in range(20):
        model.observe("l", "a", 0.1, posterior={"left": 1.0, "right": 0.0})
        model.observe("r", "a", -0.1, posterior={"left": 0.0, "right": 1.0})

    adjustment = model.adjustment("q", "a")
    restored = ClusterPriorityModel.from_dict(model.to_dict())

    assert adjustment < 0
    assert restored.to_dict() == model.to_dict()
    assert restored.adjustment("q", "a") == pytest.approx(adjustment)


def test_nonfinite_response_is_rejected() -> None:
    model = ClusterPriorityModel()
    with pytest.raises(ValueError):
        model.observe("q", "a", math.nan)

