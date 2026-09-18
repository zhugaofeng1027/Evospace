from evolvemem.extractor import ExtractionResult, MemoryExtractor


class RecordingExtractor(MemoryExtractor):
    def __init__(self):
        super().__init__(lambda *_args, **_kwargs: "[]")
        self.contexts = []

    def extract_session(self, turns, session_id, date_str="", prev_context=None):
        self.contexts.append((session_id, list(prev_context or [])))
        return ExtractionResult(
            session_id=session_id,
            memories=[{"content": f"memory for {session_id}"}],
            turn_count=len(turns),
        )


def test_previous_extraction_context_resets_between_samples():
    extractor = RecordingExtractor()
    sessions = [
        ("sample_a::s0", "", [{"text": "a"}]),
        ("sample_a::s1", "", [{"text": "b"}]),
        ("sample_b::s0", "", [{"text": "c"}]),
    ]

    extractor.extract_sessions(sessions)

    assert extractor.contexts == [
        ("sample_a::s0", []),
        ("sample_a::s1", ["memory for sample_a::s0"]),
        ("sample_b::s0", []),
    ]
