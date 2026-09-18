from __future__ import annotations

from evolvemem.extractor import MemoryExtractor
from evolvemem.layer_metrics import compute_layer_metrics, evidence_session_ids


def test_evidence_session_ids_supports_compound_locomo_evidence() -> None:
    assert evidence_session_ids(
        ["D8:6; D9:17", "D10:3"], "conv-26",
    ) == {
        "conv-26::session_8",
        "conv-26::session_9",
        "conv-26::session_10",
    }


def test_layer_metrics_distinguishes_extraction_retrieval_and_answer_gaps() -> None:
    base = {
        "reference": "twice a year",
        "evidence": ["D10:10"],
        "sample_id": "conv-26",
        "score": 0.0,
    }
    extraction_gap = compute_layer_metrics(
        memories=[{"content": "Melanie visits the beach annually.",
                   "session_id": "conv-26::session_10"}],
        retrieved=[],
        **base,
    )
    assert extraction_gap["failure_layer"] == "extraction_gap"

    memories = [{"content": "Melanie visits the beach once or twice a year.",
                 "session_id": "conv-26::session_10"}]
    retrieval_gap = compute_layer_metrics(
        memories=memories,
        retrieved=[],
        **base,
    )
    assert retrieval_gap["failure_layer"] == "retrieval_gap"

    answer_gap = compute_layer_metrics(
        memories=memories,
        retrieved=memories,
        **base,
    )
    assert answer_gap["failure_layer"] == "answer_gap"


def test_targeted_extraction_preserves_verbatim_spans_and_provenance() -> None:
    def llm_call(messages, max_tokens, temperature):
        assert "twice" in messages[-1]["content"]
        return '''[
          {
            "lossless_restatement": "Melanie goes to the beach once or twice a year.",
            "verbatim_spans": ["once or twice a year"],
            "source_dia_ids": ["D10:10"],
            "target_qids": ["conv-26-123"],
            "keywords": ["beach", "twice"],
            "persons": ["Melanie"],
            "entities": ["beach"],
            "topic": "beach frequency",
            "timestamp": null,
            "location": "beach"
          }
        ]'''

    extractor = MemoryExtractor(llm_call)
    result = extractor.extract_targeted_evidence(
        turns=[{
            "speaker": "Melanie",
            "dia_id": "D10:10",
            "text": "We go to the beach once or twice a year.",
        }],
        session_id="conv-26::session_10",
        date_str="20 July 2023",
        targets=[{
            "qid": "conv-26-123",
            "question": "How often does Melanie go to the beach?",
            "reference": "once or twice a year",
            "evidence_ids": ["D10:10"],
        }],
    )

    assert result.success
    memory = result.memories[0]
    assert memory["verbatim_spans"] == ["once or twice a year"]
    assert memory["dia_ids"] == ["D10:10"]
    assert memory["target_qids"] == ["conv-26-123"]
    assert memory["extraction_mode"] == "targeted_evidence"


def test_targeted_extraction_falls_back_to_exact_evidence_turn() -> None:
    extractor = MemoryExtractor(lambda messages, max_tokens, temperature: "[]")
    extractor.config.max_retries = 1
    result = extractor.extract_targeted_evidence(
        turns=[{
            "speaker": "Melanie",
            "dia_id": "D10:10",
            "text": "We go to the beach once or twice a year.",
        }],
        session_id="conv-26::session_10",
        date_str="20 July 2023",
        targets=[{
            "qid": "conv-26-123",
            "question": "How often does Melanie go to the beach?",
            "evidence_ids": ["D10:10"],
        }],
    )

    assert result.success
    memory = result.memories[0]
    assert memory["content"] == (
        "Melanie: We go to the beach once or twice a year."
    )
    assert memory["verbatim_spans"] == [
        "We go to the beach once or twice a year."
    ]
    assert memory["dia_ids"] == ["D10:10"]
    assert memory["target_qids"] == ["conv-26-123"]
    assert memory["session_id"] == "conv-26::session_10"
    assert memory["extraction_mode"] == (
        "targeted_evidence_verbatim_fallback"
    )
