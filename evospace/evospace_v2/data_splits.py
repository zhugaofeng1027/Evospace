"""Strict zero-leakage data splits (Memory-R1 split118, LongMemEval-Oracle, MSC).

Enforces:
- LoCoMo split118: Train = conv-26 (152 QA), Val = conv-30 (81 QA), Test = conv-41..50 (1,307 QA).
- Category 5 (Adversarial) is strictly excluded across all splits.
- InferenceQuery strips gold answers/evidence/categories so runtime modules cannot access them.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


TRAIN_CONVS = ("conv-26",)
VAL_CONVS = ("conv-30",)
TEST_CONVS = (
    "conv-41",
    "conv-42",
    "conv-43",
    "conv-44",
    "conv-47",
    "conv-48",
    "conv-49",
    "conv-50",
)


@dataclass(frozen=True)
class SessionRecord:
    session_id: str  # Always "{conv_id}::{session_key}"
    conv_id: str
    session_key: str
    date_str: str
    turns: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class ConversationRecord:
    conv_id: str
    speaker_a: str
    speaker_b: str
    sessions: tuple[SessionRecord, ...]


@dataclass(frozen=True)
class InferenceQuery:
    """Strictly gold-free query object passed to retrieval, M2 lookup, and answering."""
    qid: str
    conv_id: str
    question: str
    question_date: str | None = None


@dataclass(frozen=True)
class QAItem:
    """Full QA record with gold label (used ONLY by evaluator & D_train TraceMiner)."""
    qid: str
    conv_id: str
    question: str
    answer: str
    category: int
    evidence: tuple[str, ...] = ()
    question_date: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_inference_query(self) -> InferenceQuery:
        return InferenceQuery(
            qid=self.qid,
            conv_id=self.conv_id,
            question=self.question,
            question_date=self.question_date,
        )


@dataclass
class SplitBundle:
    name: str
    conversations: dict[str, ConversationRecord]
    qas: list[QAItem]
    source_sha256: str = ""

    @property
    def conv_ids(self) -> list[str]:
        return sorted(self.conversations.keys())


def _parse_locomo_conversation(raw_item: dict[str, Any]) -> tuple[ConversationRecord, list[QAItem]]:
    conv_id = str(raw_item["sample_id"])
    conv = raw_item["conversation"]
    speaker_a = str(conv.get("speaker_a", "A"))
    speaker_b = str(conv.get("speaker_b", "B"))

    session_keys = sorted(
        [
            k
            for k in conv
            if k.startswith("session_") and not k.endswith("_date_time")
        ],
        key=lambda x: int(x.split("_")[1]),
    )
    sessions: list[SessionRecord] = []
    for sk in session_keys:
        date_str = str(conv.get(f"{sk}_date_time", "") or "")
        turns_raw = conv[sk]
        if isinstance(turns_raw, str):
            try:
                turns = json.loads(turns_raw)
            except json.JSONDecodeError:
                turns = []
        elif isinstance(turns_raw, list):
            turns = turns_raw
        else:
            turns = []
        sessions.append(
            SessionRecord(
                session_id=f"{conv_id}::{sk}",
                conv_id=conv_id,
                session_key=sk,
                date_str=date_str,
                turns=tuple(turns),
            )
        )

    qas: list[QAItem] = []
    for qi, qa in enumerate(raw_item.get("qa", [])):
        cat = int(qa.get("category", 0))
        if cat == 5:
            continue
        ans = qa.get("answer")
        if ans is None:
            continue
        qas.append(
            QAItem(
                qid=f"{conv_id}-{qi}",
                conv_id=conv_id,
                question=str(qa["question"]),
                answer=str(ans),
                category=cat,
                evidence=tuple(str(e) for e in (qa.get("evidence") or [])),
            )
        )
    return (
        ConversationRecord(
            conv_id=conv_id,
            speaker_a=speaker_a,
            speaker_b=speaker_b,
            sessions=tuple(sessions),
        ),
        qas,
    )


def load_locomo_split118(
    locomo_path: str | Path,
    *,
    test_json_path: str | Path | None = None,
    smoke_convs: list[str] | None = None,
) -> tuple[SplitBundle, SplitBundle, SplitBundle]:
    """Load exact Memory-R1 split118 (train=conv-26, val=conv-30, test=conv-41..50).

    When test_json_path is provided (memory-r1/data/locomo_test_clean_split118.json),
    verifies exact question parity for every test conversation.
    """
    p = Path(locomo_path)
    raw_bytes = p.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    raw = json.loads(raw_bytes.decode("utf-8"))

    by_id: dict[str, tuple[ConversationRecord, list[QAItem]]] = {}
    for item in raw:
        conv_rec, qas = _parse_locomo_conversation(item)
        by_id[conv_rec.conv_id] = (conv_rec, qas)

    # Verify exact parity with Memory-R1 test JSON if supplied
    if test_json_path is not None and Path(test_json_path).exists():
        ref_test = json.loads(Path(test_json_path).read_text(encoding="utf-8"))
        ref_by_id: dict[str, list[str]] = {}
        for item in ref_test:
            sid = str(item["sample_id"])
            ref_by_id[sid] = [
                str(q["question"]) for q in item.get("qa", []) if int(q.get("category", 0)) != 5
            ]
        for cid in TEST_CONVS:
            if cid not in by_id:
                raise ValueError(f"Missing expected split118 test conv {cid} in {p}")
            ours = [q.question for q in by_id[cid][1]]
            if cid in ref_by_id and ours != ref_by_id[cid]:
                raise ValueError(
                    f"Question parity mismatch on {cid}: got {len(ours)} vs memory-r1 {len(ref_by_id[cid])}"
                )

    def _build(name: str, conv_ids: tuple[str, ...] | list[str]) -> SplitBundle:
        convs: dict[str, ConversationRecord] = {}
        qas: list[QAItem] = []
        for cid in conv_ids:
            if cid not in by_id:
                raise ValueError(f"Conversation {cid} not found in {p}")
            c_rec, c_qas = by_id[cid]
            convs[cid] = c_rec
            qas.extend(c_qas)
        return SplitBundle(name=name, conversations=convs, qas=qas, source_sha256=sha)

    train_bundle = _build("train", TRAIN_CONVS)
    val_bundle = _build("val", VAL_CONVS)

    selected_test = list(smoke_convs) if smoke_convs else list(TEST_CONVS)
    for cid in selected_test:
        if cid in TRAIN_CONVS or cid in VAL_CONVS:
            raise ValueError(f"Leakage guard: {cid} is in train/val and cannot be in test!")
    test_bundle = _build("smoke_test" if smoke_convs else "test", selected_test)
    return train_bundle, val_bundle, test_bundle


def load_longmemeval_oracle(path: str | Path) -> SplitBundle:
    """Load LongMemEval-Oracle (500 QA, each question has its own isolated haystack)."""
    p = Path(path)
    raw_bytes = p.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    raw = json.loads(raw_bytes.decode("utf-8"))

    convs: dict[str, ConversationRecord] = {}
    qas: list[QAItem] = []
    for item in raw:
        qid = str(item["question_id"])
        conv_id = f"lme_{qid}"
        haystack_sessions = item.get("haystack_sessions") or []
        haystack_dates = item.get("haystack_dates") or [""] * len(haystack_sessions)
        haystack_ids = item.get("haystack_session_ids") or [
            f"session_{i+1}" for i in range(len(haystack_sessions))
        ]
        sessions: list[SessionRecord] = []
        for idx, (sid, dt, turns) in enumerate(zip(haystack_ids, haystack_dates, haystack_sessions)):
            norm_turns = []
            for ti, turn in enumerate(turns):
                role = str(turn.get("role", "user"))
                text = str(turn.get("content", ""))
                norm_turns.append({"speaker": role, "text": text, "dia_id": f"S{idx+1}:{ti+1}"})
            sessions.append(
                SessionRecord(
                    session_id=f"{conv_id}::{sid}",
                    conv_id=conv_id,
                    session_key=str(sid),
                    date_str=str(dt or ""),
                    turns=tuple(norm_turns),
                )
            )
        convs[conv_id] = ConversationRecord(
            conv_id=conv_id,
            speaker_a="user",
            speaker_b="assistant",
            sessions=tuple(sessions),
        )
        qas.append(
            QAItem(
                qid=qid,
                conv_id=conv_id,
                question=str(item["question"]),
                answer=str(item["answer"]),
                category=0,
                question_date=str(item.get("question_date") or ""),
                extra={"question_type": str(item.get("question_type", ""))},
            )
        )
    return SplitBundle(name="longmemeval_oracle", conversations=convs, qas=qas, source_sha256=sha)
