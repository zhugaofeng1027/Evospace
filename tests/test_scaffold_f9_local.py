from __future__ import annotations

from types import SimpleNamespace
import json

import pytest

from evolvemem.scaffold_live import ARM_FULL9
from scripts import run_scaffold_evolution_live as live


def test_f9_only_arm_selection_is_supported() -> None:
    parse_arm_order = getattr(live, "parse_arm_order", None)
    assert callable(parse_arm_order), "live runner must expose an arm selector"
    assert parse_arm_order("F9") == (ARM_FULL9,)

    with pytest.raises(ValueError, match="at least one"):
        parse_arm_order("")
    with pytest.raises(ValueError, match="duplicates"):
        parse_arm_order("F9,F9")
    with pytest.raises(ValueError, match="unsupported"):
        parse_arm_order("unknown")


def test_table4_runtime_binding_uses_selected_model() -> None:
    from table4_qa300 import evaluate as evaluation

    runtime_model_binding = getattr(evaluation, "runtime_model_binding", None)
    assert callable(runtime_model_binding), "evaluation must bind artifacts to the selected model"
    ctx = SimpleNamespace(
        model="gpt-5.1",
        base_url="https://example.invalid/v1",
        seed=20260921,
    )
    assert runtime_model_binding(ctx) == {
        "model": "gpt-5.1",
        "base_url": "https://example.invalid/v1",
        "seed": 20260921,
        "temperature": 0.0,
        "thinking": False,
        "verification_max_tokens": 256,
    }


def test_table4_worker_count_honors_runtime_concurrency() -> None:
    from table4_qa300 import evaluate as evaluation

    evaluation_worker_count = getattr(evaluation, "evaluation_worker_count", None)
    assert callable(evaluation_worker_count), "evaluation must honor the configured concurrency"
    assert evaluation_worker_count(SimpleNamespace(concurrency=32)) == 32
    assert evaluation_worker_count(SimpleNamespace(concurrency=1)) == 1
    assert evaluation_worker_count(SimpleNamespace(concurrency=128)) == 64
    assert evaluation_worker_count(SimpleNamespace()) == 16


def test_original_f9_keeps_cat5_mcq_in_harness_action_space() -> None:
    from evolvemem.scaffold_actions import action_fields

    assert "locomo_cat5_mcq" in action_fields("harness")


def test_attempt_history_diff_preserves_old_and_new_values() -> None:
    attempt_history_diff = getattr(live, "attempt_history_diff", None)
    assert callable(attempt_history_diff), (
        "live runner must serialize diagnosis attempt diffs as old/new pairs"
    )

    assert attempt_history_diff(
        {
            "enable_query_decomposition": False,
            "keyword_top_k": 5,
        },
        {
            "enable_query_decomposition": True,
            "keyword_top_k": 7,
            "operation": "ADD",
        },
    ) == {
        "enable_query_decomposition": [False, True],
        "keyword_top_k": [5, 7],
        "operation": [None, "ADD"],
    }


def test_candidate_builder_keeps_running_when_one_proposer_is_unavailable(
    monkeypatch, tmp_path
) -> None:
    class FakePrm:
        @staticmethod
        def route_candidate(_ctx, _directory, setting, _report, theta, _attempts):
            if setting == "theta_global":
                raise RuntimeError("unable to obtain valid theta_global proposal")
            return {
                "candidate_theta": {
                    **theta,
                    "locomo_cat1_single_fact": True,
                },
                "delta": {"locomo_cat1_single_fact": True},
                "signature": "harness:test",
            }

    monkeypatch.setattr(live, "load_prm", lambda: FakePrm())
    state = live.LiveArmState.initial(
        ARM_FULL9,
        {"locomo_cat1_single_fact": False},
    )
    qa = [{
        "_sample_id": "conversation-1",
        "question": "question",
        "category": 1,
        "meta": {"qid": "qid-1"},
    }]
    train_rows = [{"qid": "qid-1", "category": 1, "f1": 0.0}]

    candidates, availability = live.build_route_candidates(
        ctx=object(),
        directory=tmp_path,
        state=state,
        report=SimpleNamespace(),
        attempts=[],
        round_no=3,
        qa=qa,
        train_rows=train_rows,
    )

    assert set(candidates) == {
        "global:harness",
        "category:harness",
        "query:harness",
        "global:memory",
        "category:memory",
        "query:memory",
    }
    assert availability["unavailable_mechanisms"] == {
        "retrieval": (
            "RuntimeError: unable to obtain valid theta_global proposal"
        )
    }
    assert set(availability["unavailable_routes"]) == {
        "global:retrieval",
        "category:retrieval",
        "query:retrieval",
    }


def test_result_validator_derives_f9_only_run_identity() -> None:
    from tools import validate_scaffold_native_full_results as validator

    resolve_run_configuration = getattr(validator, "resolve_run_configuration", None)
    assert callable(resolve_run_configuration)
    assert resolve_run_configuration({
        "selected_arms": ["F9"],
        "arms": {"F9": {}},
        "model": "gpt-5.1",
        "seed": 20260921,
    }) == (("F9",), "gpt-5.1", 20260921)


def test_result_validator_ignores_preserved_failure_evidence(tmp_path) -> None:
    from tools import validate_scaffold_native_full_results as validator

    active_failure_markers = getattr(validator, "active_failure_markers", None)
    assert callable(active_failure_markers)

    current = tmp_path / "FAILED.json"
    current.write_text("{}", encoding="utf-8")
    archived = tmp_path / "_preflight" / "launch_attempt_1" / "FAILED.json"
    archived.parent.mkdir(parents=True)
    archived.write_text("{}", encoding="utf-8")

    assert active_failure_markers(tmp_path) == [current]
    current.unlink()
    assert active_failure_markers(tmp_path) == []


def test_endpoint_metadata_uses_provider_compatible_user_agent(monkeypatch) -> None:
    from scripts.ablation import experience_full_locomo_base as runtime

    captured = {}

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps({"data": [{"id": "gpt-5.1"}]}).encode()

    def fake_urlopen(request, timeout):
        captured["headers"] = dict(request.header_items())
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(runtime.urllib.request, "urlopen", fake_urlopen)
    result = runtime.endpoint_metadata("https://example.invalid/v1", "secret")

    assert captured["headers"]["User-agent"] == "OpenAI/Python 3.8.0"
    assert captured["timeout"] == 10
    assert result["models"] == ["gpt-5.1"]
