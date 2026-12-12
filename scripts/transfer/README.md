# Transfer experiment entry points

Table numbers below are historical experiment labels. All `exp/` paths are examples of local snapshots; supply your own matching inputs.

`transfer.py` is the stable entry point for transfer experiments.  It keeps
the old `scripts/run_cross_backbone_*.py` commands working, but makes the
transfer protocol visible in the command itself and in each output manifest.

```text
scripts/transfer/
├── transfer.py       # dispatcher
├── run_cross_dataset.py # target-adapter-aware Table-6 evaluator
├── README.md          # protocol and provenance notes
└── __init__.py
```

The dispatcher invokes the historical MemBench runners as subprocesses for
Table 5, and invokes `run_cross_dataset.py` for Table 6.  The latter uses the
target benchmark adapter and index builder; it must not reuse the MemBench-only
frozen runner for a LoCoMo target.

## Table 5: cross-backbone (MemBench)

Rows are the model that produced the evolved state; columns are the answer
model used at evaluation time.

| Evolve model \ Answer model | qwen3.6-flash | GPT-5.1 |
|---|---:|---:|
| Baseline | 58.4 | pending paired baseline |
| Evolve with qwen3.6-flash | 79.8 | pending Q→G replay |
| Evolve with GPT-5.1 | pending G→Q replay | 75.2* |

`*` The current 75.2 diagonal is an existing artifact, not a newly validated
crossed cell; see the provenance note below.

There are two related protocols:

1. `replay` is the strict answer-only protocol.  It replays the source run's
   final answer messages, retrieval context, intent plan, memory, and QA order;
   only the answer model is replaced.  This is the recommended protocol for
   a table whose columns are explicitly labelled “answer model”.
2. `frozen` uses the target harness with the source retrieval configuration,
   memory, embedding choice, and QA order frozen.  It measures answer plus
   target-harness planning behavior, and therefore should not be mixed with a
   strict replay number in one column without labeling the distinction.

Examples (run from the project root):

```bash
# Qwen-evolved state -> GPT-5.1 answer, strict replay
python3 scripts/transfer/transfer.py replay \
  --source-results 'exp/main result/membench/qwen3.6-flash/lowlevel504/membench_lowlevel504_qwen_evolvemem2_rollout3/seed_20260908/memory_evolution/EvolveMem2/round_2_candidate/query_results.jsonl' \
  --source-config 'exp/main result/membench/qwen3.6-flash/lowlevel504/membench_lowlevel504_qwen_evolvemem2_rollout3/native_config_loop/evolution_summary.json' \
  --source-memory 'exp/main result/membench/qwen3.6-flash/lowlevel504/membench_lowlevel504_qwen_evolvemem2_rollout3/seed_20260908/memory_evolution/round_2_committed_memories.json' \
  --evolve-model qwen3.6-flash \
  --answer-model gpt-5.1 \
  --key-file gpt_key.yaml \
  --output-dir exp/cross_backbone/membench/c1_q_to_g_replay

# GPT-5.1-evolved state -> Qwen answer, strict replay
python3 scripts/transfer/transfer.py replay \
  --source-results 'exp/gpt51/membench/lowlevel504/seed_20260915/memory_evolution/EvolveMem2/round_2_candidate/query_results.jsonl' \
  --source-config 'exp/gpt51/membench/lowlevel504/seed_20260915/memory_evolution/manifest.json' \
  --source-memory 'exp/gpt51/membench/lowlevel504/seed_20260915/memory_evolution/round_2_committed_memories.json' \
  --evolve-model gpt-5.1 \
  --answer-model qwen3.6-flash \
  --key-file openai_key.yaml \
  --output-dir exp/cross_backbone/membench/c1_g_to_q_replay
```

Use `--max-qa 20` for a smoke run and omit it for the 504-QA result.  A smoke
run must never be copied into the paper table.

The replay manifest reports `source_rows_without_answer_prompt` and
`target_api_evaluated_rows`.  A source row with no final answer prompt follows
the deterministic source fallback and does not call the target model; retain
those counts (the current Qwen source has three such rows) when reporting a
crossed score.

The existing GPT-5.1 diagonal artifact currently records a Qwen rollout config
(`config_summary_sha256=030d2121…3dbcb18`) and is therefore not evidence of a
fully GPT-evolved retrieval configuration.  Keep that provenance caveat in
the result table or rerun the source evolution with a GPT-owned config.

## Table 6: cross-dataset (Qwen 3.6 Flash)

Columns are the dataset on which the state was evolved; rows are the dataset
used for evaluation, matching the proposed “Evolve dataset × evaluation
dataset” layout:

| Evaluation dataset \ Evolve dataset | LoCoMo only | MemBench only |
|---|---:|---:|
| LoCoMo | 65.2 (in-domain control) | pending |
| MemBench | pending | 79.8 (in-domain control) |

The baseline values (LoCoMo 36.065, MemBench 58.4) must be re-run with the
same target-native memory, harness, QA order, and Qwen answer model used by the
transfer cells before they are placed in this config-transfer matrix.  The
existing diagonal values are useful in-domain references, but are not by
themselves cross-dataset evidence.

The source state must be frozen before loading the target dataset.  The safe
Table-6 protocol is **config-only transfer with target-native memory**: target
memories are extracted once from target conversations, then held fixed for
every row in that target column.  Target answers/gold labels may be used for
final scoring only; they must not change the source config, target memory,
target selection, or stopping rule.  LoCoMo and MemBench also have different
sample-isolation and prompt/scoring contracts, so the MemBench-only `frozen`
runner must not be used as a silent cross-dataset evaluator.  Reusing source
memories is a separate `source-global-stress` experiment and must not be
reported as Table 6 generalization.

By default the target memory provenance is `unsupervised_base` (raw target
conversations only).  If the target memory was selected, repaired, or evolved
using target QA/gold, pass
`--target-memory-provenance target_adapted_with_gold`; that result must be
described as “config transfer given target-adapted memory”, not zero-shot
cross-dataset generalization.

The plan also records `target_gold_used` and a target-memory pipeline block.
The eventual evaluator should fill its extractor code hash, extraction model,
seed, and stage; a memory SHA-256 alone is not evidence that target labels
were excluded.

Create a provider-free protocol manifest first:

```bash
# LoCoMo-evolved state -> MemBench evaluation
python3 scripts/transfer/transfer.py plan \
  --source-dataset locomo \
  --eval-dataset membench \
  --evolve-model qwen3.6-flash \
  --source-run <locomo-frozen-run> \
  --source-config <locomo-config.json> \
  --target-data data/membench/lowlevel504/MemData \
  --target-memory <membench-target-native-memory.json> \
  --target-memory-provenance target_adapted_with_gold \
  --memory-policy target-native \
  --output-dir exp/cross_dataset/qwen_loco_to_membench

# MemBench-evolved state -> LoCoMo evaluation
python3 scripts/transfer/transfer.py plan \
  --source-dataset membench \
  --eval-dataset locomo \
  --evolve-model qwen3.6-flash \
  --source-run <membench-frozen-run> \
  --source-config <membench-config.json> \
  --target-data data/locomo10.json \
  --target-memory <locomo-target-native-memory.json> \
  --target-memory-provenance target_adapted_with_gold \
  --memory-policy target-native \
  --output-dir exp/cross_dataset/qwen_membench_to_locomo
```

`plan` makes no provider calls and writes `transfer_plan.json` with source and
target artifact hashes.  A successful `validate` on this plan means only that
the provider-free plan and its hashes are internally consistent; it is not a
completed result.  A target-specific evaluator still needs to bind the
target adapter, target QA order, target prompt/scoring code, and an explicit
config projection (`kept`/`dropped`/`defaulted` fields).  Validate the plan
before running the evaluator:

```bash
python3 scripts/transfer/transfer.py validate \
  exp/cross_dataset/qwen_loco_to_membench/transfer_plan.json
```

Do not report a Table-6 cell until the evaluator writes its own manifest with
`source_config_hash`, `target_data_hash`, `target_memory_hash`, planner and
answer models, target qid/order hash, `n`, and complete per-QA results.

Run the target-adapter-aware evaluator after the plan has been checked.  The
commands below use externally supplied three-round SG terminal
snapshots; MemBench's third round is a no-op fresh pass, so its committed file
is `round_2_committed_memories.json` while `--sg-rounds` remains 3:

```bash
# LoCoMo retrieval+harness -> MemBench target SG memory (504 QA)
python3 scripts/transfer/transfer.py dataset-run \
  --source-dataset locomo --target-dataset membench \
  --source-config 'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260904/memory_evolution/manifest.json' \
  --source-run 'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260904' \
  --target-data data/membench/lowlevel504/MemData \
  --target-memory 'exp/main result/membench/qwen3.6-flash/lowlevel504/membench_lowlevel504_qwen_evolvemem2_rollout3/seed_20260908/memory_evolution/round_2_committed_memories.json' \
  --target-memory-source-run 'exp/main result/membench/qwen3.6-flash/lowlevel504/membench_lowlevel504_qwen_evolvemem2_rollout3/seed_20260908' \
  --target-memory-provenance target_adapted_with_gold --sg-rounds 3 \
  --answer-model qwen3.6-flash --evolve-model qwen3.6-flash \
  --key-file openai_key.yaml --output-dir exp/cross_dataset/qwen_locomo_to_membench

# MemBench retrieval+harness -> LoCoMo target SG memory (1986 QA)
python3 scripts/transfer/transfer.py dataset-run \
  --source-dataset membench --target-dataset locomo \
  --source-config 'exp/main result/membench/qwen3.6-flash/lowlevel504/membench_lowlevel504_qwen_evolvemem2_rollout3/seed_20260908/memory_evolution/manifest.json' \
  --source-run 'exp/main result/membench/qwen3.6-flash/lowlevel504/membench_lowlevel504_qwen_evolvemem2_rollout3/seed_20260908' \
  --target-data data/locomo10.json \
  --target-memory 'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260904/memory_evolution/round_3_committed_memories.json' \
  --target-memory-source-run 'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260904' \
  --target-memory-provenance target_adapted_with_gold --sg-rounds 3 \
  --answer-model qwen3.6-flash --evolve-model qwen3.6-flash \
  --key-file openai_key.yaml --output-dir exp/cross_dataset/qwen_membench_to_locomo
```

Before a full run, add `--max-qa 20` to each command and use separate
`*_smoke` output directories.  A smoke output is a pipeline check only and
must not be copied into Table 6.  The evaluator records the source/target
hashes, projection (`kept`/`dropped`/`defaulted`), target adapter/scorer, QA
order hash, planner/answer model, raw prompt/response trajectories, and a
zero-memory-mutation check.  It exits non-zero when the API audit has failed
unless `--allow-api-failures` is explicitly supplied.

## Compatibility and safety

The legacy commands remain valid:

```bash
python3 scripts/run_cross_backbone_answer_replay.py ...
python3 scripts/run_cross_backbone_frozen.py ...
```

`transfer.py` does not copy API keys into manifests.  Experiment bundles must
also exclude key files and include the complete request/response logs only
after redacting credentials, as required by the project `AGENTS.md`.
