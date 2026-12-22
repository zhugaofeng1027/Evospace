"""Exercise the published workflow with a deterministic, offline model."""

import json

import pytest

from evospace import pipeline, repair
from evospace.benchmarks import LoCoMoAdapter, MemBenchAdapter


def offline_llm(provider, tracker):
    def respond(messages, max_tokens=4096, temperature=0):
        tracker.record({"success": True, "attempts": 1})
        prompt = messages[-1]["content"]
        if "target_qids" in prompt:
            return json.dumps(
                [
                    {
                        "lossless_restatement": "Mina moved to Rome in June.",
                        "verbatim_spans": ["moved to Rome"],
                        "source_dia_ids": ["D1:1"],
                        "target_qids": ["q1"],
                        "keywords": ["Rome"],
                        "persons": ["Mina"],
                    }
                ]
            )
        if "session_id" in prompt:
            return '[{"session_id":"s::session_1","confidence":0.9}]'
        return '{"answer":"unknown"}'

    return respond


@pytest.mark.parametrize("benchmark,shadow", [("locomo", True), ("membench", False)])
def test_two_stages_and_repair_admission(tmp_path, monkeypatch, benchmark, shadow):
    for module in (pipeline, repair):
        monkeypatch.setattr(module, "make_tracked_llm_call", offline_llm)
    sessions = [
        (
            "s::session_1",
            "July 2023",
            [{"speaker": "Mina", "text": "I moved to Rome in June.", "dia_id": "D1:1"}],
        )
    ]
    qa = [
        {
            "question": "Where did Mina move?",
            "answer": "Rome" if shadow else "A",
            "_sample_id": "s",
            "category": 1,
            "meta": {
                "qid": "q1",
                "qtype": "simple",
                "extras": {"choices": {"A": "Rome", "B": "Paris"}},
            },
        }
    ]
    memories = [
        {
            "session_id": "s::session_1",
            "content": "Mina moved in June.",
            "persons": ["Mina"],
            "keywords": ["Mina", "June"],
        }
    ]
    memories.extend(
        {"session_id": "s::session_1", "content": text}
        for text in ("Plants require water.", "Sam bought coffee.")
    )
    adapter = LoCoMoAdapter() if shadow else MemBenchAdapter(category_hints=True)
    provider = {"model": "test"}
    common = dict(seed=1, sessions=sessions, qa_items=qa, embedder=None, concurrency=1)
    cfg = pipeline.config_phase(
        output=tmp_path / "config",
        adapter=adapter,
        memories=memories,
        provider=provider,
        patience=1,
        **common,
    )
    run = repair.RepairRun(tmp_path / "sg", provider, 1, benchmark)
    status = pipeline.memory_phase(
        run=run,
        final_config=cfg["final_config"],
        config_summary=cfg,
        base_memories=memories,
        max_memory_rounds=1,
        locator_concurrency=1,
        extraction_concurrency=1,
        extraction_batch_size=8,
        use_shadow=shadow,
        **common,
    )
    decision = status["decisions"][0]
    assert decision["sg_target_queries"] == 1
    assert decision["sg_new_memories"] == 1
    assert (run.output / "EvoSpace/round_1_no_change_shadow").exists() == shadow
    assert decision["sg_promoted"] == shadow
    assert status["final_memory_count"] == (4 if shadow else 3)
    assert len(memories) == 3 and "memory_id" not in memories[0]
