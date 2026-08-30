from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evolvemem.diagnosis import DiagnosisReport, QAResult
from evolvemem.evolution import EvolutionConfig, EvolutionEngine
from evolvemem.memory_ledger import MemoryLedger
from evolvemem.meta_analysis import MetaPlan
from evolvemem.multi_retriever import RetrievalConfig


class _Diagnostics:
    def diagnose(self, qa_results, memories, **kwargs):
        return DiagnosisReport(
            overall_f1=qa_results[0].f1,
            total_questions=len(qa_results),
            category_f1={1: qa_results[0].f1},
        )

    def suggest_config_update(self, report, current_config, **kwargs):
        return dict(current_config)


class _MetaAnalyzer:
    def analyze(self, **kwargs):
        return MetaPlan()


class _SemanticSelectionDiagnostics(_Diagnostics):
    def selection_score(self, qa_results):
        return 0.5 if qa_results[0].f1 == 1.0 else 0.9

    def suggest_config_update(self, report, current_config, **kwargs):
        updated = dict(current_config)
        updated["keyword_top_k"] = 2
        return updated


class _Engine(EvolutionEngine):
    def _evaluate_qa(self, index, qa_pairs, ret_config, _force_sequential=False):
        memory_id = index.memories[0]["memory_id"]
        question = qa_pairs[0]["question"]
        return [QAResult(
            question=question,
            prediction="alpha",
            reference="alpha",
            f1=1.0,
            category=1,
            retrieved_count=1,
            qid="Q-1",
            metrics={"f1": 1.0},
            subcategory=("1",),
            retrieved_sources=["keyword"],
            trajectory={
                "input": {"qid": "Q-1"},
                "retrieval": {
                    "final_retrieved": [{"memory_id": memory_id, "content": "alpha"}],
                },
            },
        )]


class _GuardrailEngine(_Engine):
    def _evaluate_qa(self, index, qa_pairs, ret_config, _force_sequential=False):
        results = super()._evaluate_qa(index, qa_pairs, ret_config, _force_sequential)
        if ret_config.keyword_top_k == 2:
            results[0].f1 = 0.8
            results[0].metrics["f1"] = 0.8
        return results


@unittest.skip(
    "EVOL-3 quarantine: this snapshot test targets the retired run_id/resume/"
    "_locked_answer_model_dict interface and is excluded from EVOL-5 P0 CI."
)
class Stage0EvolutionIntegrationTests(unittest.TestCase):
    def _engine(
        self,
        run_dir: str,
        *,
        resume: bool = False,
        max_rounds: int = 1,
        extend_max_rounds: bool = False,
    ) -> _Engine:
        config = EvolutionConfig(
            max_rounds=max_rounds,
            initial_retrieval_config=RetrievalConfig(
                semantic_top_k=0,
                keyword_top_k=1,
                structured_top_k=0,
                max_context=1,
            ),
            cache_dir=str(Path(run_dir) / "cache"),
            results_dir=run_dir,
            run_id="integration_run",
            resume_run=resume,
            allow_max_rounds_extension=extend_max_rounds,
        )
        engine = _Engine(lambda *args, **kwargs: "", config=config)
        engine.diagnostics = _Diagnostics()
        engine.meta_analyzer = _MetaAnalyzer()
        return engine

    def test_engine_writes_baseline_then_transition_without_renumbering_qa(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._engine(tmp)
            result = engine.evolve(
                sessions=[],
                qa_pairs=[{"question": "What?", "answer": "alpha", "category": 1}],
                initial_memories=[{"content": "alpha"}],
            )

            self.assertEqual(len(result.rounds), 1)
            self.assertTrue((Path(tmp) / "round_0" / "raw_results.jsonl").exists())
            self.assertFalse((Path(tmp) / "round_1" / "raw_results.jsonl").exists())
            self.assertTrue((Path(tmp) / "round_0" / "memory_snapshot.jsonl").exists())
            self.assertTrue((Path(tmp) / "round_1" / "memory_snapshot.jsonl").exists())

            round_zero_events = (
                Path(tmp) / "round_0" / "memory_events.jsonl"
            ).read_text()
            self.assertEqual(round_zero_events, "")
            round_one_events = [
                json.loads(line)
                for line in (Path(tmp) / "round_1" / "memory_events.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(round_one_events), 1)
            self.assertEqual(round_one_events[0]["operation"], "NOOP")
            self.assertEqual(round_one_events[0]["trigger_question_id"], "Q-1")
            self.assertEqual(round_one_events[0]["related_memory_ids"], ["M000001"])

            validation = MemoryLedger.validate_run(tmp)
            self.assertTrue(validation["valid"], validation)
            manifest = json.loads((Path(tmp) / "run_manifest.json").read_text())
            self.assertEqual(manifest["status"], "COMPLETE")

    def test_resume_restores_completed_round_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = self._engine(tmp)
            first.evolve(
                sessions=[],
                qa_pairs=[{"question": "What?", "answer": "alpha", "category": 1}],
                initial_memories=[{"content": "alpha"}],
            )

            resumed = self._engine(tmp, resume=True)
            result = resumed.evolve(
                sessions=[],
                qa_pairs=[{"question": "What?", "answer": "alpha", "category": 1}],
            )

            self.assertEqual(len(result.rounds), 1)
            self.assertEqual(result.rounds[0].round_id, 0)
            self.assertTrue(MemoryLedger.validate_run(tmp)["valid"])

    def test_resume_can_extend_max_rounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._engine(tmp).evolve(
                sessions=[],
                qa_pairs=[{"question": "What?", "answer": "alpha", "category": 1}],
                initial_memories=[{"content": "alpha"}],
            )

            resumed = self._engine(
                tmp,
                resume=True,
                max_rounds=3,
                extend_max_rounds=True,
            )
            result = resumed.evolve(
                sessions=[],
                qa_pairs=[{"question": "What?", "answer": "alpha", "category": 1}],
            )

            self.assertEqual([row.round_id for row in result.rounds], [0, 1, 2])

    def test_semantic_selection_respects_token_f1_guardrail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = EvolutionConfig(
                max_rounds=2,
                initial_retrieval_config=RetrievalConfig(keyword_top_k=1),
                cache_dir=str(Path(tmp) / "cache"),
                results_dir=tmp,
                run_id="guardrail_run",
                selection_metric="semantic_conservative",
                token_f1_guardrail=0.1,
            )
            engine = _GuardrailEngine(lambda *args, **kwargs: "", config=config)
            engine.diagnostics = _SemanticSelectionDiagnostics()
            engine.meta_analyzer = _MetaAnalyzer()

            result = engine.evolve(
                sessions=[],
                qa_pairs=[{"question": "What?", "answer": "alpha", "category": 1}],
                initial_memories=[{"content": "alpha"}],
            )

            self.assertEqual(result.best_round, 0)
            self.assertEqual(result.best_f1, 0.5)
            self.assertEqual(result.final_config["keyword_top_k"], 1)
            self.assertIn("guardrail_ok=False", result.rounds[1].improvements_applied[0])

    def test_answer_model_lock_removes_global_and_category_models(self) -> None:
        locked = EvolutionEngine._locked_answer_model_dict({
            "answer_model": "other-primary",
            "answer_model_ensemble": "other-secondary",
            "per_category_overrides": {
                "3": {
                    "max_context": 14,
                    "answer_model": "other-primary",
                    "answer_model_ensemble": "gpt-4.1",
                },
                "5": {"max_context": 25},
            },
        })

        self.assertIsNone(locked["answer_model"])
        self.assertIsNone(locked["answer_model_ensemble"])
        self.assertEqual(locked["per_category_overrides"]["3"], {"max_context": 14})
        self.assertEqual(locked["per_category_overrides"]["5"], {"max_context": 25})


if __name__ == "__main__":
    unittest.main()
