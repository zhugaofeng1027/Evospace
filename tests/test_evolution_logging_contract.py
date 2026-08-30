from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from evolvemem.diagnosis import DiagnosisReport, QAResult
from evolvemem.evolution import EvolutionConfig, EvolutionEngine
from evolvemem.meta_analysis import MetaPlan
from evolvemem.multi_retriever import RetrievalConfig
from evolvemem.reporting import compact_result


class _TrajectoryDiagnostics:
    def __init__(self, proposals: list[int]) -> None:
        self.proposals = iter(proposals)
        self.diagnose_calls = 0
        self.suggest_calls = 0

    def diagnose(self, qa_results, memories, **kwargs):
        self.diagnose_calls += 1
        return DiagnosisReport(
            overall_f1=qa_results[0].f1,
            total_questions=len(qa_results),
            category_f1={1: qa_results[0].f1},
        )

    def suggest_config_update(self, report, current_config, **kwargs):
        self.suggest_calls += 1
        updated = dict(current_config)
        updated["keyword_top_k"] = next(self.proposals)
        return updated


class _CountingMetaAnalyzer:
    def __init__(self) -> None:
        self.calls = 0

    def analyze(self, **kwargs):
        self.calls += 1
        return MetaPlan()


class _LoggingEngine(EvolutionEngine):
    def __init__(self, *args, scores: dict[int, float], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.scores = scores
        self.targeted_extraction_calls = 0

    def _evaluate_qa(self, index, qa_pairs, ret_config):
        score = self.scores[ret_config.keyword_top_k]
        return [QAResult(
            question=qa_pairs[0]["question"],
            prediction="alpha",
            reference="alpha",
            f1=score,
            category=1,
            qid="Q-1",
            metrics={"f1": score},
            subcategory=("1",),
            retrieved_count=1,
            retrieved_sources=["keyword"],
            retrieved_memory_ids=["M-1"],
            retrieved_ids_sha256="retrieval-hash",
            context_sha256="context-hash",
        )]

    def _targeted_extraction(self, sessions, existing_memories, missing_keywords):
        self.targeted_extraction_calls += 1
        return []


class EvolutionLoggingContractTests(unittest.TestCase):
    def _run(
        self,
        results_dir: str,
        *,
        elitist: bool,
        max_rounds: int,
        scores: dict[int, float],
        proposals: list[int],
        max_consec_noaccept: int = 5,
    ):
        engine = _LoggingEngine(
            lambda *args, **kwargs: "",
            scores=scores,
            config=EvolutionConfig(
                max_rounds=max_rounds,
                initial_retrieval_config=RetrievalConfig(keyword_top_k=1),
                cache_dir=str(Path(results_dir) / "cache"),
                results_dir=results_dir,
                elitist=elitist,
                acceptance_threshold=0.003,
                max_consec_noaccept=max_consec_noaccept,
                convergence_threshold=0.005,
            ),
        )
        diagnostics = _TrajectoryDiagnostics(proposals)
        meta = _CountingMetaAnalyzer()
        engine.diagnostics = diagnostics
        engine.meta_analyzer = meta
        result = engine.evolve(
            sessions=[],
            qa_pairs=[{"question": "What?", "answer": "alpha", "category": 1}],
            initial_memories=[{"memory_id": "M-1", "content": "alpha"}],
        )
        return result, engine, diagnostics, meta

    def test_branch_matrix_preserves_action_and_terminal_execution_contract(self):
        cases = [
            ("baseline_legacy", False, 1, {1: 0.5}, [2], 5, 0, "BASELINE", None, True, "BASELINE", 1, 1, 2, 2, (1, 1, 1, 0)),
            ("baseline_elitist", True, 1, {1: 0.5}, [2], 5, 0, "BASELINE", None, True, "BASELINE", 1, 1, 2, 2, (1, 1, 1, 0)),
            ("promoted_accept", True, 2, {1: 0.5, 2: 0.6}, [2, 3], 5, 1, "ADOPT", True, True, "PROMOTED", 1, 2, 3, 3, (2, 2, 2, 0)),
            ("soft_adopt", True, 2, {1: 0.5, 2: 0.501}, [2, 3], 5, 1, "SOFT_ADOPT", False, True, "SOFT_ADOPT", 1, 2, 3, 3, (2, 2, 2, 0)),
            ("true_reject", True, 2, {1: 0.5, 2: 0.4}, [2, 2], 5, 1, "REVERT", False, False, "REJECTED", 1, 1, 2, 2, (2, 2, 2, 0)),
            ("elitist_convergence", True, 3, {1: 0.5, 2: 0.4}, [2], 1, 1, "REVERT", False, False, "REJECTED", 1, 1, None, 1, (2, 1, 1, 0)),
            ("legacy_regression", False, 3, {1: 0.5, 2: 0.4, 3: 0.3}, [2, 3, 4], 5, 2, "LEGACY_UPDATE", None, True, "LEGACY_UNGATED", 2, 3, 4, 4, (3, 3, 3, 0)),
            ("legacy_convergence", False, 3, {1: 0.5, 2: 0.501}, [2], 5, 1, "LEGACY_UPDATE", None, True, "LEGACY_UNGATED", 1, 2, None, 2, (2, 1, 1, 0)),
        ]
        for case in cases:
            (name, elitist, max_rounds, scores, proposals, max_rejects, round_id, action, gate, committed, label, before, after, proposal, retrieval, calls) = case
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                result, engine, diagnostics, meta = self._run(
                    tmp, elitist=elitist, max_rounds=max_rounds, scores=scores,
                    proposals=proposals, max_consec_noaccept=max_rejects,
                )
                row = result.rounds[round_id]
                self.assertEqual(row.executed_action, action)
                self.assertIs(row.gate_passed, gate)
                self.assertIs(row.state_committed, committed)
                self.assertEqual(row.promotion_label, label)
                self.assertEqual(row.incumbent_before["keyword_top_k"], before)
                self.assertEqual(row.incumbent_after["keyword_top_k"], after)
                self.assertEqual(row.retrieval_config["keyword_top_k"], retrieval)
                if proposal is None:
                    self.assertEqual(row.proposed_next_config, {})
                else:
                    self.assertEqual(row.proposed_next_config["keyword_top_k"], proposal)
                self.assertEqual(
                    (diagnostics.diagnose_calls, diagnostics.suggest_calls, meta.calls, engine.targeted_extraction_calls),
                    calls,
                )

    def test_score_binds_to_evaluated_config_and_all_serializers_preserve_new_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, _, _, _ = self._run(
                tmp, elitist=True, max_rounds=2, scores={1: 0.5, 2: 0.501}, proposals=[2, 3]
            )
            first = result.rounds[0]
            self.assertEqual(first.f1, 0.5)
            self.assertEqual(first.evaluated_config["keyword_top_k"], 1)
            self.assertEqual(first.proposed_next_config["keyword_top_k"], 2)
            self.assertEqual(first.retrieval_config["keyword_top_k"], 2)

            names = (
                "evaluated_config", "proposed_next_config", "executed_action",
                "incumbent_before", "incumbent_after", "gate_passed",
                "state_committed", "promotion_label",
            )
            summary = json.loads((Path(tmp) / "round_1" / "summary.json").read_text())
            legacy_round = json.loads((Path(tmp) / "round_1.json").read_text())
            final = json.loads((Path(tmp) / "evolution_final.json").read_text())["trajectory"][1]
            compact = compact_result(result, Path(tmp), "global", "all")["trajectory"][1]
            for name in names:
                self.assertEqual(summary[name], getattr(result.rounds[1], name))
                self.assertEqual(legacy_round[name], getattr(result.rounds[1], name))
                self.assertEqual(final[name], getattr(result.rounds[1], name))
                self.assertEqual(compact[name], getattr(result.rounds[1], name))

    def test_raw_rows_persist_retrieval_and_context_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp, elitist=True, max_rounds=1, scores={1: 0.5}, proposals=[2])
            row = json.loads((Path(tmp) / "round_0" / "raw_results.jsonl").read_text())
            self.assertEqual(row["retrieved_ids_sha256"], "retrieval-hash")
            self.assertEqual(row["context_sha256"], "context-hash")

    def test_rr084_compact_output_reads_legacy_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            round_dir = results_dir / "round_0"
            round_dir.mkdir()
            (round_dir / "raw_results.jsonl").write_text("{\"qid\": \"Q-1\"}\n")
            config = asdict(RetrievalConfig(keyword_top_k=1))
            legacy = SimpleNamespace(
                round_id=0, f1=0.5, category_f1={1: 0.5}, memory_count=1,
                retrieval_config=config, improvements_applied=[],
            )
            legacy_result = SimpleNamespace(
                best_round=0, best_f1=0.5, final_config=config, total_duration=1.0,
                rounds=[legacy],
            )
            compact = compact_result(legacy_result, results_dir, "global", "all")
            self.assertEqual(compact["trajectory"][0]["retrieval_config"], config)
            self.assertIsNone(compact["trajectory"][0]["evaluated_config"])


if __name__ == "__main__":
    unittest.main()
