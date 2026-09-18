from __future__ import annotations

import unittest

from evolvemem.benchmarks.locomo import LoCoMoAdapter
from evolvemem.diagnosis import DIAGNOSIS_PROMPT
from evolvemem.evolution import EvolutionConfig, EvolutionEngine, evolved_config
from evolvemem.evolution_cookbook import RECIPES_LOCOMO
from evolvemem.multi_retriever import RetrievedMemory, RetrievalConfig


class SingleModelEvolutionTests(unittest.TestCase):
    def test_evolution_surfaces_do_not_propose_secondary_answer_models(self) -> None:
        self.assertNotIn("gpt-4.1", DIAGNOSIS_PROMPT)
        self.assertNotIn("answer_model_ensemble", DIAGNOSIS_PROMPT)
        self.assertNotIn(
            "cat3_dual_model_ensemble",
            {recipe.name for recipe in RECIPES_LOCOMO},
        )
        self.assertNotIn(
            "answer_model_ensemble",
            evolved_config().per_category_overrides.get("3", {}),
        )

    def test_legacy_ensemble_setting_never_creates_a_secondary_client(self) -> None:
        factory_models: list[str] = []

        def primary_call(messages, max_tokens, temperature):
            return '{"answer":"primary answer"}'

        def llm_call_factory(model: str):
            factory_models.append(model)
            raise AssertionError("secondary model client must not be created")

        engine = EvolutionEngine(
            primary_call,
            config=EvolutionConfig(stage0_tracking=False),
            adapter=LoCoMoAdapter(),
            llm_call_factory=llm_call_factory,
        )
        engine._current_ret_config = RetrievalConfig(
            per_category_overrides={
                "3": {"answer_model_ensemble": "gpt-4.1"},
            },
        )

        answer = engine._generate_answer(
            "What happened?",
            [RetrievedMemory(content="The primary answer happened.")],
            category=3,
            qa={"category": 3, "meta": {"extras": {}}},
        )

        self.assertEqual(answer, "primary answer")
        self.assertEqual(factory_models, [])


if __name__ == "__main__":
    unittest.main()
