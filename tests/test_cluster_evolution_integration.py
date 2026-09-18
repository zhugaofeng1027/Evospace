from __future__ import annotations

import json
from pathlib import Path

import pytest

from evolvemem.diagnosis import DiagnosisReport, QAResult
from evolvemem.evolution import EvolutionConfig, EvolutionEngine
from evolvemem.meta_analysis import MetaPlan
from evolvemem.multi_retriever import RetrievalConfig


class _Diagnostics:
    def diagnose(self, qa_results, memories, **kwargs):
        return DiagnosisReport(
            overall_f1=sum(row.f1 for row in qa_results) / len(qa_results),
            total_questions=len(qa_results),
            category_f1={1: qa_results[0].f1, 2: qa_results[1].f1},
            parameter_suggestions={"keyword_top_k": 2},
        )

    def suggest_config_update(self, report, current_config, **kwargs):
        updated = dict(current_config)
        updated["keyword_top_k"] = 2
        return updated


class _Meta:
    def analyze(self, **kwargs):
        return MetaPlan()


class _Engine(EvolutionEngine):
    def _evaluate_qa(self, index, qa_pairs, ret_config, _force_sequential=False):
        scores = (0.4, 0.5) if ret_config.keyword_top_k == 1 else (0.6, 0.45)
        return [
            QAResult(
                question=qa["question"], prediction="x", reference="x", f1=score,
                category=index + 1, qid=f"Q-{index + 1}", metrics={"f1": score},
                subcategory=(str(index + 1),),
            )
            for index, (qa, score) in enumerate(zip(qa_pairs, scores))
        ]


def _engine(tmp_path: Path, *, enabled: bool, freeze_global: bool = False) -> _Engine:
    engine = _Engine(
        lambda *args, **kwargs: "",
        config=EvolutionConfig(
            max_rounds=2,
            initial_retrieval_config=RetrievalConfig(keyword_top_k=1),
            cache_dir=str(tmp_path / "cache"),
            results_dir=str(tmp_path),
            stage0_tracking=False,
            cluster_self_evolution=enabled,
            cluster_structure_interval=100,
            cluster_freeze_global_config=freeze_global,
            freeze_memories=freeze_global,
        ),
    )
    engine.diagnostics = _Diagnostics()
    engine.meta_analyzer = _Meta()
    return engine


def test_disabled_mode_does_not_construct_cluster_runtime(tmp_path) -> None:
    engine = _engine(tmp_path, enabled=False)
    engine.evolve(
        sessions=[],
        qa_pairs=[{"question": "a"}, {"question": "b"}],
        initial_memories=[],
    )

    assert engine._cluster_runtime is None
    assert not (tmp_path / "cluster_state.json").exists()


def test_enabled_mode_preserves_native_round_zero_then_learns_next_round(tmp_path) -> None:
    engine = _engine(tmp_path, enabled=True)
    result = engine.evolve(
        sessions=[],
        qa_pairs=[{"question": "a"}, {"question": "b"}],
        initial_memories=[],
    )

    assert result.rounds[0].retrieval_config["keyword_top_k"] == 2
    runtime = engine._cluster_runtime
    assert runtime is not None
    action_ids = set(runtime.profiles["Q-1"]) | set(runtime.profiles["Q-2"])
    assert len(action_ids) == 1
    action_id = next(iter(action_ids))
    assert runtime.profiles["Q-1"][action_id] == [pytest.approx(0.2)]
    assert runtime.profiles["Q-2"][action_id] == [pytest.approx(-0.05)]
    assert (tmp_path / "cluster_state.json").exists()
    assert (tmp_path / "cluster_decisions.jsonl").exists()

    round_zero = json.loads(
        (tmp_path / "round_0" / "raw_results.jsonl").read_text().splitlines()[0]
    )
    round_one = json.loads(
        (tmp_path / "round_1" / "raw_results.jsonl").read_text().splitlines()[0]
    )
    selection = round_zero["trajectory"]["cluster_evolution"]["next_action_selection"]
    feedback = round_one["trajectory"]["cluster_evolution"]["feedback"]
    assert selection["native_without_cluster"]["action_id"]
    assert selection["cluster_with_override"]["selected_action_id"]
    assert feedback["baseline_score"] == pytest.approx(0.4)
    assert feedback["score"] == pytest.approx(0.6)
    assert feedback["response"] == pytest.approx(0.2)


def test_frozen_global_mode_never_mutates_the_incumbent_config(tmp_path) -> None:
    engine = _engine(tmp_path, enabled=True, freeze_global=True)
    initial = dict(engine.config.initial_retrieval_config.__dict__)

    result = engine.evolve(
        sessions=[],
        qa_pairs=[{"question": "a"}, {"question": "b"}],
        initial_memories=[],
    )

    assert all(round_result.evaluated_config == initial for round_result in result.rounds)
    assert result.final_config == initial
