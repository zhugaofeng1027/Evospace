# EvoSpace

**Co-Evolving the Harness and Edit Space for Memory-Grounded Question Answering**

EvoSpace studies two decisions in memory-grounded QA: what should change in the system around a language model (the *harness*), and which kinds of changes should be available (the *edit space*). For example, a retrieval failure may call for a global ranking change, while a missing fact may warrant a memory addition visible only to one question. The runners use QA traces to propose and evaluate changes without training model weights.

The Python package retains the name `evolvemem`. The code uses **Scaffold** for the edit-space protocols. The benchmark CLI runs the underlying QA engine; the live Scaffold runner adds route selection and acceptance. See the [project map](docs/project_layout.md) and [中文代码导航](docs/code_logic_zh.md).

## Install and test

Use Python 3.10+ on Linux or macOS (the live runners use `fcntl`). From a fresh checkout:

```bash
git clone https://github.com/zhugaofeng1027/Evospace.git
cd Evospace
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e . pytest
.venv/bin/pytest -q
```

`requirements.txt` installs the benchmark stack. The minimal package metadata and `uv.lock` alone do not install it. Install `matplotlib` separately for the optional plotting scripts.

### Try the edit-space protocol offline

```bash
python scripts/run_scaffold_evolution.py --demo --output-dir outputs/demo
python scripts/analyze_scaffold_evolution.py outputs/demo
```

This runs four strategies on a deterministic fixture, then writes `analysis.json` and `analysis.csv`. It checks protocol behavior without a dataset, model download or API key. Its scores are **not benchmark results**. For frozen per-route scores, see the [offline protocol](docs/scaffold_evolution_protocol.md).

## Configure a benchmark

Supply your own data and model access. The repository excludes datasets, model weights, provider credentials and generated runs.

| Input | Local path or option |
| --- | --- |
| LoCoMo conversations and QA | `data/locomo10.json` |
| MemBench `MemData` directory | `data/membench/repo/MemData` or `--data` |
| Local sentence encoder | `--embed-model model/embedding` |
| Optional extracted memories | `--cache path/to/memories.json` matching the selected samples |

`run_benchmark.py` reads `--key-file` (default `openai_key.yaml`) first. If the file is absent, it reads `OPENAI_API_KEY`, `OPENAI_API_BASE` and `LLM_MODEL` from the environment. Supply the key through your environment or a local, ignored YAML file. Example structure with placeholders:

```yaml
api_key: "<YOUR_API_KEY>"
base_url: "https://api.example.invalid/v1"
model: "<MODEL_ID>"
```

Replace all three values before running. The single-conversation `run_evolution.py` uses environment variables only. Live Scaffold runs require `OPENAI_API_KEY` and `OPENAI_API_BASE` in the environment; select the model with `--model`.

## Evaluate and evolve

The commands below make provider requests. `--static` runs one pass. `--no-embeddings` disables semantic retrieval for a small check; use the same encoder and settings across runs you intend to compare.

```bash
# LoCoMo: first conversation, at most five questions
python run_benchmark.py locomo --sample 0 --max-qa 5 --static --no-embeddings

# MemBench: limit examples per input file
python run_benchmark.py membench --data data/membench/repo/MemData \
  --agent FirstAgent --max-per-category 1 --static --no-embeddings

# Evolve the configuration with memories held fixed
python run_benchmark.py locomo --sample 0 --initial weak --freeze-memories \
  --embed-model model/embedding --max-rounds 8 --run-id locomo-example

# Direct single-conversation evolution
python run_evolution.py --sample 0 --max-rounds 3 --no-embeddings
```

Benchmark outputs default to `evolution_results/<benchmark>/<run-id>/`, with caches under `evolution_cache/`. Use a new run ID for independent runs. To resume, repeat the benchmark command with the same `--run-id` and `--resume`. The round limit includes R0. For non-static LoCoMo runs with GPT models, the default maturation round of 5 raises the configured horizon to at least 7; early stopping still applies.

### Live edit-space evolution and transfer

The [live LoCoMo protocol](docs/scaffold_live_protocol.md) requires a prepared package and encoder. Validate those inputs first:

```bash
python scripts/run_scaffold_evolution_live.py preflight \
  --package-root /path/to/full_locomo_package --embed model/embedding
```

Use `run-all` or `run-seeds` with a completed predecessor as documented there. The default `split` mode holds out conversations; `--data-flow native_full` uses the same full pool for evolution and scoring. These measurements answer different questions. The generic MemBench adapter does not run this LoCoMo-specific live protocol.

For cross-model replay, frozen evaluation and cross-dataset transfer, start with `python scripts/transfer/transfer.py --help` and the [transfer guide](scripts/transfer/README.md). Published-run snapshots are external inputs. A validated transfer plan alone is not an evaluation.
