"""Process-local exact-state index reuse; no answers or retrieval results cached."""
import copy
import hashlib
import json
from collections import OrderedDict
from evolvemem.multi_retriever import MultiViewIndex

class IndexPool:
    def __init__(self, max_entries=768, factory=MultiViewIndex):
        self.max_entries = max_entries
        self.factory = factory
        self.entries = OrderedDict()
        self.hits = 0
        self.builds = 0

    def __call__(self, memories, embedder, *, query_scoped_targeting=False):
        # Preserve complete list order and metadata. The same live embedder
        # instance is required; indexes retain that instance for their lifetime.
        raw = json.dumps(memories, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':'), allow_nan=False).encode()
        key = (id(embedder), query_scoped_targeting, hashlib.sha256(raw).digest())
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            result = self.entries[key]
        else:
            self.builds += 1
            result = self.factory(copy.deepcopy(memories), embedder,
                                  query_scoped_targeting=query_scoped_targeting)
            self.entries[key] = result
            while len(self.entries) > self.max_entries:
                self.entries.popitem(last=False)
        if (self.hits + self.builds) % 25 == 0:
            print(f'local_index_cache: reused={self.hits} built={self.builds} '
                  f'resident={len(self.entries)} (zero API)', flush=True)
        return result
