import pytest

from scripts.run_main_table_multiseed import (
    assert_group_api_health,
    build_run_plan,
    make_seed_key_config,
)


def test_run_plan_pairs_three_arms_within_each_seed() -> None:
    plan = build_run_plan([20260903, 20260904, 20260905])

    assert len(plan) == 9
    for seed in (20260903, 20260904, 20260905):
        assert [item["arm"] for item in plan if item["seed"] == seed] == [
            "A",
            "D",
            "D_SG_SCOPED",
        ]


def test_seed_config_enables_prompt_cache_without_response_replay() -> None:
    cfg = make_seed_key_config(
        {"model": "qwen3.6-flash"},
        seed=20260903,
    )

    assert cfg["temperature"] == 0.0
    assert cfg["seed"] == 20260903
    assert cfg["cache_bypass"] is False
    assert "cache_bypass_namespace" not in cfg


def test_group_with_new_api_failures_is_rejected_before_results_are_written() -> None:
    before = {"failed_calls": 4, "empty_responses": 1}
    after = {"failed_calls": 5, "empty_responses": 1}

    with pytest.raises(RuntimeError, match="1 new API failures"):
        assert_group_api_health(before, after)


def test_group_with_only_preexisting_failures_can_resume() -> None:
    snapshot = {"failed_calls": 4, "empty_responses": 1}

    assert_group_api_health(snapshot, snapshot)
