from concurrent.futures import ThreadPoolExecutor
import threading
import time

import numpy as np

from evolvemem.multi_retriever import MultiViewIndex


class NonReentrantEmbedder:
    def __init__(self) -> None:
        self.active = 0
        self.calls = 0
        self.lock = threading.Lock()

    def encode(self, texts, **kwargs):
        assert kwargs.get("show_progress_bar") is False
        with self.lock:
            self.active += 1
            assert self.active == 1
            self.calls += 1
        time.sleep(0.002)
        result = np.ones((len(texts), 4), dtype=float)
        with self.lock:
            self.active -= 1
        return result


def test_semantic_query_encoding_is_serialized_and_cached() -> None:
    embedder = NonReentrantEmbedder()
    index = MultiViewIndex([{"content": "one memory"}], embedder)
    initial_calls = embedder.calls

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(lambda _: index.semantic_search("same query"), range(64)))

    assert all(results)
    assert embedder.calls == initial_calls + 1
