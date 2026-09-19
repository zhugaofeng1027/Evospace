# Project Layout

The repository contains only the executable EvolveMem and cluster-routed
self-evolution path.

- `evolvemem/`: production package.
  - `evolution.py`, `diagnosis.py`, `evolution_cookbook.py`: native EvolveMem
    evaluation, TODO diagnosis, and cookbook-guided action selection.
  - `cluster_*.py`: candidate adaptation, conditional priority, routing,
    sparse overrides, and online split/merge evolution.
  - `multi_retriever.py`, `extractor.py`, `models.py`: memory extraction and
    retrieval runtime.
  - `memory_ledger.py`, `meta_analysis.py`, `api_cache.py`, `reporting.py`:
    provenance, evolution control, API telemetry, and stable result exports.
  - `benchmarks/`: LoCoMo, LongMemEval, and MemBench adapters and metrics.
- `run_benchmark.py`: benchmark-oriented command-line entry point.
- `run_evolution.py`: direct evolution command-line entry point.
- `scripts/`: data preparation, corrected offline replay, reporting, and
  framework-figure utilities retained for the cluster method.
  - `scripts/transfer/`: the unified `transfer.py` entry point, frozen
    cross-backbone protocols, and provider-free cross-dataset manifests.
  - `scripts/prepare_scaffold_evolution_manifest.py`,
    `scripts/run_scaffold_evolution.py`, and
    `scripts/analyze_scaffold_evolution.py`: provider-free Scaffold-route
    registry, four-arm causal protocol, and paired future-query analysis.
  - `scripts/merge_scaffold_route_scores.py`: strict qid-aligned adapter for
    converting frozen per-route evaluator outputs into the protocol table.
- `tests/`: focused cluster, cache, logging, and provenance tests.
- `docs/`: evaluation contract and cluster method design.
- `paper_drafts/cluster_self_evolution/`: framework-figure notes.
- `docs/scaffold_evolution_protocol.md`: route schema, temporal split, and
  promotion/rollback contract for true Scaffold evolution, including registry
  checkpoint/resume semantics.
- `evolvemem/scaffold_actions.py`: scope-aware adapter that reuses native
  `ActionCandidate`, `RetrievalConfig`, `ExtractionConfig`, and memory-ledger
  operation vocabularies for Scaffold routes.

Local datasets, embedding models, credentials, virtual environments, generated
runs, and figures are excluded by `.gitignore`. They are not part of the source
tree or Git history.
