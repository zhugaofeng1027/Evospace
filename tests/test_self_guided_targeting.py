from __future__ import annotations

from evolvemem.self_guided_targeting import (
    build_location_payload,
    build_session_catalog,
    locate_sessions,
)


def test_session_catalog_is_scoped_to_one_conversation() -> None:
    memories = [
        {
            "session_id": "conv-1::session_1",
            "content": "Alice started pottery classes.",
            "source_date": "2023-01-01",
            "persons": ["Alice"],
            "topic": "pottery",
        },
        {
            "session_id": "conv-2::session_1",
            "content": "Bob adopted a dog.",
            "source_date": "2023-02-01",
            "persons": ["Bob"],
            "topic": "pets",
        },
    ]

    catalog = build_session_catalog(memories, "conv-1")

    assert [row["session_id"] for row in catalog] == ["conv-1::session_1"]
    assert "Bob" not in catalog[0]["summary"]


def test_location_payload_contains_no_gold_fields() -> None:
    payload = build_location_payload(
        qid="conv-1-7",
        question="What hobby did Alice start?",
        session_catalog=[{
            "session_id": "conv-1::session_1",
            "date": "2023-01-01",
            "persons": ["Alice"],
            "topics": ["pottery"],
            "summary": "Alice started pottery classes.",
        }],
        top_k=2,
    )

    assert set(payload) == {"qid", "question", "top_k", "session_catalog"}
    serialized = str(payload).lower()
    assert "reference" not in serialized
    assert "evidence_ids" not in serialized


def test_locator_rejects_unknown_sessions_and_uses_no_gold_fallback() -> None:
    catalog = [
        {
            "session_id": "conv-1::session_1",
            "date": "2023-01-01",
            "persons": ["Alice"],
            "topics": ["pottery"],
            "summary": "Alice started pottery classes and made a blue bowl.",
        },
        {
            "session_id": "conv-1::session_2",
            "date": "2023-02-01",
            "persons": ["Alice"],
            "topics": ["travel"],
            "summary": "Alice travelled to Rome.",
        },
    ]

    result = locate_sessions(
        llm_call=lambda messages, max_tokens, temperature: (
            '[{"session_id":"conv-9::session_99","confidence":0.99}]'
        ),
        qid="conv-1-7",
        question="What did Alice make in pottery class?",
        session_catalog=catalog,
        top_k=2,
    )

    assert result["assignment_type"] == "lexical_fallback"
    assert result["selected_session_ids"][0] == "conv-1::session_1"
    assert set(result["selected_session_ids"]) <= {
        "conv-1::session_1",
        "conv-1::session_2",
    }
    assert result["request_fields"] == [
        "qid", "question", "session_catalog", "top_k",
    ]
    assert set(result["request_payload"]) == {
        "qid", "question", "session_catalog", "top_k",
    }


def test_locator_accepts_result_wrapped_json() -> None:
    catalog = [
        {
            "session_id": "conv-1::session_1",
            "date": "2023-01-01",
            "persons": ["Alice"],
            "topics": ["pottery"],
            "summary": "Alice started pottery classes.",
        },
        {
            "session_id": "conv-1::session_2",
            "date": "2023-02-01",
            "persons": ["Alice"],
            "topics": ["travel"],
            "summary": "Alice travelled to Rome.",
        },
    ]
    raw = '''{
      "qid": "conv-1-7",
      "result": [
        {"session_id": "conv-1::session_1", "confidence": 0.9},
        {"session_id": "conv-1::session_2", "confidence": 0.6}
      ]
    }'''

    result = locate_sessions(
        llm_call=lambda messages, max_tokens, temperature: raw,
        qid="conv-1-7",
        question="What hobby did Alice start?",
        session_catalog=catalog,
        top_k=2,
    )

    assert result["assignment_type"] == "llm"
    assert result["selected_session_ids"] == [
        "conv-1::session_1", "conv-1::session_2",
    ]
