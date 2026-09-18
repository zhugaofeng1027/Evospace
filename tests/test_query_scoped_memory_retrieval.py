from __future__ import annotations

import numpy as np

from evolvemem.multi_retriever import MultiViewIndex


def test_query_scoped_index_hides_other_queries_incremental_memories() -> None:
    index = MultiViewIndex(
        [
            {"content": "shared pottery fact", "persons": ["Alice"]},
            {
                "content": "private pottery fact for q1",
                "persons": ["Alice"],
                "target_qids": ["q1"],
            },
            {
                "content": "private pottery fact for q2",
                "persons": ["Alice"],
                "target_qids": ["q2"],
            },
        ],
        query_scoped_targeting=True,
    )

    index.set_query_scope("q1")
    q1_ids = {memory_id for memory_id, _ in index.structured_search(
        persons=["Alice"], top_k=10,
    )}
    assert q1_ids == {0, 1}

    index.set_query_scope("q2")
    q2_ids = {memory_id for memory_id, _ in index.structured_search(
        persons=["Alice"], top_k=10,
    )}
    assert q2_ids == {0, 2}


def test_unscoped_index_preserves_legacy_global_visibility() -> None:
    index = MultiViewIndex(
        [
            {"content": "shared fact", "persons": ["Alice"]},
            {
                "content": "targeted fact",
                "persons": ["Alice"],
                "target_qids": ["q1"],
            },
        ],
        query_scoped_targeting=False,
    )

    index.set_query_scope("q2")
    ids = {memory_id for memory_id, _ in index.structured_search(
        persons=["Alice"], top_k=10,
    )}
    assert ids == {0, 1}


def test_non_target_keyword_ranking_matches_base_only_index() -> None:
    base_memories = [
        {"content": "alice pottery blue bowl"},
        {"content": "alice pottery class"},
        {"content": "alice travelled to rome"},
    ]
    targeted_memories = [
        {
            "content": "pottery pottery pottery private detail",
            "target_qids": ["q1"],
        },
        {
            "content": "pottery pottery second private detail",
            "target_qids": ["q1"],
        },
    ]
    base = MultiViewIndex(base_memories)
    scoped = MultiViewIndex(
        base_memories + targeted_memories,
        query_scoped_targeting=True,
    )

    scoped.set_query_scope("q2")

    assert scoped.keyword_search(["pottery"], top_k=3) == (
        base.keyword_search(["pottery"], top_k=3)
    )


def test_unscoped_keyword_search_preserves_numpy_tie_order() -> None:
    index = MultiViewIndex(
        [{"content": "same token"} for _ in range(20)]
        + [{"content": f"different token {i}"} for i in range(80)]
    )
    scores = index.bm25.get_scores(["same"])
    expected_indices = [
        int(i) for i in np.argsort(-scores)[:20] if scores[i] > 0
    ]

    assert [i for i, _ in index.keyword_search(["same"], top_k=20)] == (
        expected_indices
    )
