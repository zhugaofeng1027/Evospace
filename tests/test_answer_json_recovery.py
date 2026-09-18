import unittest

from evolvemem.evolution import (
    EvolutionConfig,
    EvolutionEngine,
    _answer_payload_needs_retry,
    _parse_answer_payload,
)
from evolvemem.multi_retriever import RetrievedMemory


class AnswerJsonRecovery(unittest.TestCase):
    def test_recovers_answer_from_truncated_json(self):
        parsed = _parse_answer_payload(
            '{"reasoning":"long but unfinished","answer":"About five months'
        )
        self.assertEqual(parsed["answer"], "About five months")
        self.assertEqual(parsed["parse_status"], "regex_answer")
        self.assertFalse(_answer_payload_needs_retry(parsed))

    def test_opening_brace_is_retryable_not_a_prediction(self):
        parsed = _parse_answer_payload("{")
        self.assertEqual(parsed["answer"], "unknown")
        self.assertEqual(parsed["parse_status"], "malformed_json")
        self.assertTrue(_answer_payload_needs_retry(parsed))

    def test_plain_answer_remains_accepted_without_retry(self):
        parsed = _parse_answer_payload("England")
        self.assertEqual(parsed["answer"], "England")
        self.assertEqual(parsed["parse_status"], "fallback_plain")
        self.assertFalse(_answer_payload_needs_retry(parsed))

    def test_generation_retries_once_and_logs_both_attempts(self):
        calls = []

        def llm(messages, max_tokens, temperature):
            calls.append(messages)
            if len(calls) == 1:
                return "{"
            return '{"reasoning":"recovered","answer":"England"}'

        llm.model_name = "mock"
        llm.base_url = "mock"
        engine = EvolutionEngine(llm_call=llm, config=EvolutionConfig())
        trace = {}
        result = engine._generate_answer(
            "Where?",
            [RetrievedMemory(content="England", source="test", score=1.0)],
            1,
            trace=trace,
        )
        self.assertEqual(result, "England")
        self.assertEqual(len(calls), 2)
        self.assertFalse(trace["reasoning"][0]["json_format_retry"])
        self.assertTrue(trace["reasoning"][1]["json_format_retry"])


if __name__ == "__main__":
    unittest.main()
