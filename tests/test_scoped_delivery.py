import json
import unittest

from evolvemem.evolution import EvolutionConfig, EvolutionEngine
from evolvemem.multi_retriever import MultiViewIndex, RetrievalConfig


class FixedPlannerEngine(EvolutionEngine):
    def _plan_intent_queries(self, question, max_n):
        return [question, "ordinary evidence"]


class ScopedDeliveryTests(unittest.TestCase):
    def _run(self, *, intent=False, decomposition=False, injected=1, max_context=2):
        memories = [
            {"memory_id": "base-1", "content": "ordinary evidence alpha"},
            {"memory_id": "base-2", "content": "ordinary evidence beta"},
        ] + [
            {
                "memory_id": f"injected-{i}",
                "content": f"lexically unrelated repaired fact {i}",
                "session_id": "conv::session_1",
                "target_qids": ["q-target"],
            }
            for i in range(1, injected + 1)
        ]
        index = MultiViewIndex(memories, None, query_scoped_targeting=True)
        engine = FixedPlannerEngine(
            lambda *_args, **_kwargs: json.dumps({"answer": "alpha"}),
            None,
            EvolutionConfig(max_rounds=1, api_concurrency=1, stage0_tracking=False),
        )
        if decomposition:
            engine._decompose_question = lambda *_args, **_kwargs: ["ordinary evidence"]
        result = engine._evaluate_qa(index, [{
            "question": "ordinary evidence",
            "answer": "alpha",
            "category": 4,
            "_sample_id": "conv",
            "meta": {"qid": "q-target", "qtype": "test", "extras": {}},
        }], RetrievalConfig(
            semantic_top_k=0,
            keyword_top_k=2,
            structured_top_k=0,
            max_context=max_context,
            fusion_mode="keyword_only",
            enable_intent_planning=intent,
            enable_query_decomposition=decomposition,
        ))[0]
        return result.trajectory

    def test_plain_retrieval_forces_scoped_memory(self):
        trace = self._run()
        delivery = trace["retrieval"]["scoped_delivery"]
        self.assertEqual(delivery["injected_ids"], ["injected-1"])
        self.assertFalse(delivery["budget_extended"])
        self.assertEqual(delivery["effective_context_budget"], 2)
        self.assertIn("injected-1", [x["memory_id"] for x in trace["retrieval"]["final_retrieved"]])

    def test_over_budget_injection_widens_context_instead_of_dropping(self):
        trace = self._run(injected=3, max_context=2)
        delivery = trace["retrieval"]["scoped_delivery"]
        self.assertTrue(delivery["budget_extended"])
        self.assertEqual(delivery["effective_context_budget"], 3)
        self.assertEqual(delivery["injected_count"], 3)
        self.assertEqual(delivery["ordinary_count"], 0)
        delivered = [x["memory_id"] for x in trace["retrieval"]["final_retrieved"]]
        self.assertEqual(
            sorted(delivered), ["injected-1", "injected-2", "injected-3"]
        )

    def test_intent_planning_forces_scoped_memory(self):
        trace = self._run(intent=True)
        self.assertIn("injected-1", [x["memory_id"] for x in trace["retrieval"]["final_retrieved"]])

    def test_decomposition_forces_scoped_memory(self):
        trace = self._run(decomposition=True)
        self.assertIn("injected-1", [x["memory_id"] for x in trace["retrieval"]["final_retrieved"]])


if __name__ == "__main__":
    unittest.main()
