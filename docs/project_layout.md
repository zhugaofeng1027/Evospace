# EvoSpace project map

Start with the [installation and offline demo](../README.md). The source package is named `evolvemem`; script names preserve the distinction between the base engine, two-stage baselines and Scaffold experiments.

## Choose an entry point

| Goal | Entry point | Inputs and interpretation |
| --- | --- | --- |
| Score a fixed QA system | `run_benchmark.py <benchmark> --static` | LoCoMo, MemBench or LongMemEval; adapter-specific scores |
| Run base evolution | `run_benchmark.py` or `run_evolution.py` | Multi-sample benchmark or single LoCoMo conversation, respectively |
| Compare edit spaces offline | `scripts/run_scaffold_evolution.py` | `--demo` or aligned route scores; [offline contract](scaffold_evolution_protocol.md) |
| Compare dynamic and full route sets online | `scripts/run_scaffold_evolution_live.py` | Prepared LoCoMo package, encoder and API; [live contract](scaffold_live_protocol.md) |
| Check completed full-pool results | `tools/validate_scaffold_native_full_results.py` | Native full-pool outputs; consult `--help` for expected paths |
| Evaluate transfer | `scripts/transfer/transfer.py` | [Replay, frozen state, cross-dataset planning and evaluation](../scripts/transfer/README.md) |

## Follow a question through the code

1. `evolvemem/benchmarks/` maps conversations, questions and references to a common interface. `extractor.py` builds memories or the runner loads a matching cache.
2. `multi_retriever.py` indexes memories and enforces scope. `evolution.py` retrieves evidence, generates answers, records trajectories and drives the underlying configuration loop.
3. `diagnosis.py`, `evolution_cookbook.py` and `meta_analysis.py` propose changes. `cluster_*.py` implements optional cluster routing. The core recipe library is independent of historical experiment launchers.
4. `scaffold_actions.py` describes concrete edits. `scaffold_evolution.py` runs the frozen-score protocol. `scaffold_live.py` implements live route selection, scope and state transitions. Check each protocol's acceptance rule before comparing scores.
5. `memory_ledger.py`, `api_cache.py` and `reporting.py` handle provenance, telemetry and exports. Use `evaluated_config` for a round's actual configuration, including rejected proposals.

## Scripts and reproduction inputs

| Location | Responsibility |
| --- | --- |
| `scripts/prepare/` | LoCoMo and MemBench extraction, LowLevel-504 construction, 28-example subset and memory filtering |
| `scripts/prepare_scaffold_evolution_manifest.py`, `merge_scaffold_route_scores.py`, `analyze_scaffold_evolution.py` | Prepare manifests, check alignment by question ID and analyze paired outcomes |
| `scripts/live_runtime/` | Shared evaluation context, frozen intent plans, diagnosis, scoped repair, API journals and recovery |
| `scripts/ablation/` | Full LoCoMo experiment arms and the bridge loaded by the live runner |
| `scripts/repair/` | Offline budget, scheduling and safety calculations |
| `scripts/plotting/` | Cluster baseline diagrams; outputs go to ignored `figures/` |
| `scripts/transfer/` | Transfer CLI, cross-dataset evaluator and reproduction archive checks |
| `tests/` | Offline unit and integration tests with local fixtures and mock providers |

The top-level `scripts/run_*.py` files preserve CLI paths and imports shared by multiple runners. `run_evolvemem2_multiseed.py` runs configuration and memory phases; `run_membench*` contains the MemBench variants. `run_frozen_memory_mechanism_ablation.py` and `run_three_arm_fresh_reeval.py` also supply shared runtime functions. The multi-seed table, order and memory-repair scripts need matching source manifests or checkpoints. Historical table numbers in filenames identify protocols, not a mapping to the current manuscript. Set `EVOSPACE_RR084` to point the three-arm and main-table runners at a separate RR084 snapshot.

### GPT-5.1 comparisons

`evaluate_locomo_qwen_rounds_with_gpt51.py` and `evaluate_qwen_rounds_with_gpt51.py` (MemBench) replay the eight **evaluated** Qwen configurations. Validate and copy them without API requests:

```bash
python scripts/evaluate_locomo_qwen_rounds_with_gpt51.py \
  --source /path/to/native_config_loop --prepare-only --output-dir outputs/locomo-replay
```

The source needs `round_0.json` through `round_7.json`. For a live replay remove `--prepare-only`. `run_gpt51_native_fresh.py {locomo,membench} --output-dir outputs/NEW_RUN` instead evolves configurations from the weak initialization. These runners use `gpt_key.yaml` or the environment, `model/embedding`, and frozen memories (`data/extracted_memories.json` or `data/membench/extracted_memories_lowlevel504.json`). Use a dedicated directory under the checkout for each run. Keep generated archives, raw logs and all credentials local.
