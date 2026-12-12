from evolvemem.evolution import (
    _build_membench_indices,
    _normalize_membench_verified_answer,
)
from evolvemem.benchmarks.membench import MemBenchAdapter, _turns_from_session


def test_membench_indices_isolate_independent_samples():
    memories = [
        {
            "content": "Fact for sample zero",
            "session_id": "FirstAgent_simple_roles_0::simple_roles_0_s0",
            "persons": [],
            "entities": [],
            "topic": "sample zero",
        },
        {
            "content": "Fact for sample one",
            "session_id": "FirstAgent_simple_roles_1::simple_roles_1_s0",
            "persons": [],
            "entities": [],
            "topic": "sample one",
        },
    ]

    indices = _build_membench_indices(memories, embedder=None)

    assert [m["content"] for m in indices["FirstAgent_simple_roles_0"].memories] == [
        "Fact for sample zero"
    ]
    assert [m["content"] for m in indices["FirstAgent_simple_roles_1"].memories] == [
        "Fact for sample one"
    ]


def test_membench_indices_propagate_query_scoped_targeting():
    memories = [
        {
            "content": "Scoped fact",
            "session_id": "FirstAgent_simple_roles_0::simple_roles_0_s0",
            "persons": [],
            "entities": [],
            "topic": "sample zero",
            "target_qids": ["FirstAgent/simple/roles/0"],
        }
    ]

    indices = _build_membench_indices(
        memories,
        embedder=None,
        query_scoped_targeting=True,
    )

    assert indices["FirstAgent_simple_roles_0"].query_scoped_targeting is True


def test_membench_verification_maps_answer_text_back_to_option_letter():
    qa = {
        "meta": {
            "extras": {
                "choices": {
                    "A": "TechInnovate Solutions LLC",
                    "D": "TechInnovate Systems LLC",
                }
            }
        }
    }

    assert _normalize_membench_verified_answer(
        "TechInnovate Systems LLC", qa, fallback="A"
    ) == "D"


def test_membench_verification_keeps_valid_candidate_when_output_is_invalid():
    qa = {"meta": {"extras": {"choices": {"A": "Alpha", "B": "Beta"}}}}

    assert _normalize_membench_verified_answer(
        "Unknown", qa, fallback="B"
    ) == "B"


def test_membench_answer_prompt_requires_letter_only_output():
    qa = {
        "meta": {
            "qtype": "simple",
            "extras": {"choices": {"A": "Alpha", "B": "Beta"}},
        }
    }

    system, user = MemBenchAdapter().build_answer_prompt("Which?", "Memory", qa)

    assert "Do not output reasoning, JSON" in system
    assert "Return only that one uppercase letter" in user
    assert "step-by-step" not in user


def test_membench_category_hints_can_be_disabled():
    qa = {
        "meta": {
            "qtype": "knowledge_update",
            "extras": {"choices": {"A": "Alpha", "B": "Beta"}},
        }
    }

    _, hinted = MemBenchAdapter(category_hints=True).build_answer_prompt(
        "Which?", "Memory", qa
    )
    _, plain = MemBenchAdapter(category_hints=False).build_answer_prompt(
        "Which?", "Memory", qa
    )

    assert "KNOWLEDGE UPDATE" in hinted
    assert "KNOWLEDGE UPDATE" not in plain


def test_membench_turns_receive_stable_unique_dialogue_ids():
    session = [
        {
            "sid": 21,
            "user_message": "User fact",
            "assistant_message": "Assistant response",
            "time": "2024-10-01 08:00",
            "place": "Portland, OR",
        },
        {
            "sid": 22,
            "user_message": "Second user fact",
            "assistant_message": "Second assistant response",
            "time": "2024-10-01 08:01",
            "place": "Portland, OR",
        },
    ]

    turns = _turns_from_session(session, session_index=3)

    assert [turn["dia_id"] for turn in turns] == [
        "D4:1",
        "D4:2",
        "D4:3",
        "D4:4",
    ]


def test_accuracy_is_mcq_not_text_f1():
    adapter = MemBenchAdapter()
    qa = {'meta': {'extras': {'ground_truth': 'B', 'choices': {'A': 'wrong', 'B': 'correct'}}}}
    assert adapter.score('B', 'correct', qa) == 1.0
    assert adapter.score('A', 'correct', qa) == 0.0
