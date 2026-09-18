from scripts.run_frozen_memory_mechanism_ablation import (
    required_answer_generation_calls,
    retrieval_context_audit,
)


def _row(qid: str, content: str, memory_id=None) -> dict:
    return {
        "qid": qid,
        "trajectory": {
            "retrieval": {
                "final_retrieved": [{
                    "rank": 1,
                    "memory_id": memory_id,
                    "content": content,
                    "session_id": "sample::session_1",
                    "source_sample_id": "sample",
                    "dia_ids": ["D1:1"],
                }]
            }
        },
    }


def test_context_audit_detects_change_when_memory_ids_are_null() -> None:
    audit = retrieval_context_audit(
        [_row("q1", "before", memory_id=None)],
        [_row("q1", "after", memory_id=None)],
        {"q1"},
    )

    assert audit["ordered_context_changes"] == 1
    assert audit["set_context_changes"] == 1
    assert not audit["zero_non_target_context_change"]


def test_context_audit_accepts_identical_content_and_provenance() -> None:
    audit = retrieval_context_audit(
        [_row("q1", "same", memory_id=None)],
        [_row("q1", "same", memory_id=None)],
        {"q1"},
    )

    assert audit["ordered_context_changes"] == 0
    assert audit["set_context_changes"] == 0
    assert audit["zero_non_target_context_change"]


def test_api_audit_excludes_explicit_no_context_fallbacks() -> None:
    rows = [
        {"qid": "with-context", "retrieved_count": 8},
        {"qid": "without-context", "retrieved_count": 0},
    ]

    assert required_answer_generation_calls(rows) == 1
