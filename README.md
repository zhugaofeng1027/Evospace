<h1 align="center">EvoSpace</h1>
<h3 align="center">Co-Evolving the Harness and Edit Space for Memory-Grounded Question Answering</h3>

<p align="center"><i>When retrieval cannot find a fact, should the agent change how it searches or revisit the conversation?</i></p>

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.10+"></a>
  <a href="#results"><img src="https://img.shields.io/badge/LoCoMo-65.19%20F1-0867ae" alt="LoCoMo: 65.19 F1"></a>
  <a href="#results"><img src="https://img.shields.io/badge/MemBench-79.80%25%20Acc-008a70" alt="MemBench: 79.80% accuracy"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> · <a href="#architecture">Architecture</a> ·
  <a href="#results">Results</a> · <a href="#evolution">Evolution</a> ·
  <a href="#transfer">Transfer</a> · <a href="#citation">Citation</a>
</p>

## 💡 Key Idea

Suppose an agent remembers that Mina moved in June, but the stored summary leaves out **Rome**. Increasing the number of retrieved memories cannot recover a city that never made it into memory. The agent needs a different kind of edit: revisit the source conversation and recover the missing evidence.

**EvoSpace** distinguishes the **harness** (the memory, retrieval and prompting components that produce an answer) from the **edit space** (the changes the agent can make to those components). The answer model stays fixed throughout evolution.

| Step | What the agent does |
|:--|:--|
| **Evaluate** | Record the retrieved evidence, prediction and score for each question. |
| **Diagnose** | Inspect traces to distinguish missing evidence from retrieval and answering errors. |
| **Edit** | Refine retrieval and prompts, then revisit source sessions for questions that still score zero. |
| **Verify** | Compare the candidate with the current system and check that new evidence stays within its intended questions. |

## ✨ Highlights

<table>
<tr>
<td align="center" width="25%"><b>+5.73 F1</b><br><sub>LoCoMo · Qwen3.6-Flash</sub></td>
<td align="center" width="25%"><b>+7.72 F1</b><br><sub>LoCoMo · GPT-5.1</sub></td>
<td align="center" width="25%"><b>+14.70 pp</b><br><sub>MemBench · Qwen3.6-Flash</sub></td>
<td align="center" width="25%"><b>+10.32 pp</b><br><sub>MemBench · GPT-5.1</sub></td>
</tr>
</table>

Absolute gains over EvolveMem with the same answer model, calculated from the paper's main tables. No model weights are updated.

<a id="quick-start"></a>
## 🚀 Quick Start

### 1. Install

```bash
git clone https://github.com/zhugaofeng1027/Evospace.git
cd Evospace
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e . pytest
python -m pytest -q
```

The tests run offline with small fixtures. The benchmark commands below use a chat completions endpoint and the [BGE base English encoder](https://huggingface.co/BAAI/bge-base-en-v1.5). Use Python 3.10+ on Linux or macOS.

### 2. Configure the model

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_API_BASE="https://your-provider.example/v1"
```

Choose an endpoint that serves the model passed to `--model`. A local `openai_key.yaml` containing `api_key` and `base_url` takes precedence over the environment. Use `--key-file` to select another provider.

### 3. Prepare the data

**[LoCoMo](https://github.com/snap-research/locomo)** · 10 conversations, 272 sessions and 1,986 questions.

```bash
mkdir -p data
curl -fL https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json \
  -o data/locomo10.json
python scripts/prepare/extract_locomo_memories_parallel.py \
  --data data/locomo10.json --cache-dir cache/locomo \
  --output data/extracted_memories.json --model qwen3.6-flash
```

**[MemBench](https://github.com/import-myself/Membench)** · FirstAgent LowLevel-504, sampled from seven categories and two topics, with 36 examples per category–topic pair.

```bash
git clone https://github.com/import-myself/Membench.git data/membench/repo
git -C data/membench/repo checkout f66d8d1028d3f68627d00f77a967b93fbb8694b6
python scripts/prepare/build_membench_lowlevel504.py
python scripts/prepare/extract_membench_memories.py --model qwen3.6-flash
```

Both extraction scripts call the provider. If you already have a matching memory snapshot, skip extraction and pass `--base-memories PATH` to the runner. Reuse the same starting memories across backbones.

### 4. Run EvoSpace

```bash
# Validate questions, memory ownership and settings without API calls
python run_evospace.py locomo --dry-run
python run_evospace.py membench --dry-run

# Run one rollout, including both stages
python run_evospace.py locomo --model qwen3.6-flash --seeds 20260903 \
  --output-dir outputs/one-rollout

# Run the four settings from the main tables
python run_evospace.py locomo   --model qwen3.6-flash
python run_evospace.py membench --model qwen3.6-flash
python run_evospace.py locomo   --model gpt-5.1
python run_evospace.py membench --model gpt-5.1
```

The default encoder downloads on first use. Pass `--embed-model /path/to/encoder` for a local copy. Set `--concurrency` to control parallel API requests (default: 8).

The runner saves `manifest.json`, per-seed traces and `status.json` in `outputs/<benchmark>/<model>/`. Scores in JSON are fractions; the tables below multiply them by 100. Repeat the same command to reuse checkpoints. Choose a new `--output-dir` for an independent run.

<a id="architecture"></a>
## 🏗️ Architecture

![EvoSpace framework: a shared diagnosis guides edit-space adaptation and harness evolution](assets/framework.png)

The figure shows the general framework from the paper. This repository implements the **two-stage workflow** used for the main results. The transition to memory repair is scheduled at the stage boundary. The runner does not learn a separate policy for admitting new edit types each round.

| Stage | What changes | What stays fixed |
|:--|:--|:--|
| **1. Harness configuration** | Retrieval views, fusion, context budget and category-specific answer instructions | Initial memories and answer model |
| **2. Self-guided memory repair** | Source-backed additions visible only to their target questions | Selected retrieval configuration, prompts and answer model |

Stage 1 starts with BM25 retrieval (`k=5`) and a context budget of eight memories. Stage 2 selects zero-score questions, locates up to two source sessions per question and extracts evidence with dialogue IDs and verbatim spans. The locator and extractor receive no reference answers. Scoring, target selection and acceptance use benchmark feedback.

A repair is retained when it adds evidence, the aggregate score does not decrease, more target questions gain answer evidence in context than lose it, and the audit detects no newly scoped evidence on non-target questions.

<details>
<summary><b>Where to read the code</b></summary>

| File | Responsibility |
|:--|:--|
| [run_evospace.py](run_evospace.py) | Load the benchmark, validate memories, select the rollout settings and aggregate scores |
| [pipeline.py](evospace/pipeline.py) | Run the two stages and record decisions |
| [evolution.py](evospace/evolution.py) · [diagnosis.py](evospace/diagnosis.py) | Evaluate configurations, diagnose errors and propose updates |
| [multi_retriever.py](evospace/multi_retriever.py) | Combine keyword, semantic and structured retrieval; enforce question scope |
| [self_guided_targeting.py](evospace/self_guided_targeting.py) · [extractor.py](evospace/extractor.py) | Locate source sessions and extract evidence |
| [repair.py](evospace/repair.py) · [admission.py](evospace/admission.py) | Compare paired outcomes, audit visibility and accept or reject additions |

</details>

<a id="results"></a>
## 📊 Results

These are the paper's reported results. Evolution and scoring use the **same question pool**. The scores measure adaptation on that pool, not generalization to unseen questions.

### LoCoMo · Token-F1 and BLEU-1

| Method | Qwen3.6-Flash F1 | Qwen3.6-Flash BLEU-1 | GPT-5.1 F1 | GPT-5.1 BLEU-1 |
|:--|--:|--:|--:|--:|
| MemGPT | 31.02 | 41.94 | 38.31 | 36.40 |
| Mem0 | 36.13 | 49.65 | 38.91 | 36.90 |
| A-Mem | 30.35 | 42.13 | 38.27 | 36.50 |
| EvolveMem | 59.40 | 56.70 | 57.47 | 53.60 |
| **EvoSpace** | **65.13** | **61.00** | **65.19** | **61.10** |

### MemBench LowLevel-504 · Accuracy (%)

| Backbone | Method | Recall | Reasoning | Robustness | Overall |
|:--|:--|--:|--:|--:|--:|
| Qwen3.6-Flash | RecentMem | 65.28 | 50.46 | 65.28 | 58.93 |
| | MemGPT | 66.67 | 51.54 | 65.12 | 59.52 |
| | MemBank | 79.63 | 54.48 | 67.13 | 65.28 |
| | EvolveMem | 79.60 | 55.40 | 65.00 | 65.10 |
| | **EvoSpace** | **86.60** | **76.70** | **77.50** | **79.80** |
| GPT-5.1 | RecentMem | 47.22 | 20.37 | 48.15 | 36.11 |
| | MemGPT | 87.50 | 45.37 | 62.96 | 62.43 |
| | MemBank | 72.22 | 47.22 | 58.80 | 55.75 |
| | EvolveMem | 86.11 | 54.17 | 59.72 | 64.88 |
| | **EvoSpace** | **90.97** | **69.91** | **67.36** | **75.20** |

<details>
<summary><b>Evaluation settings and reproducibility</b></summary>

| Backbone | LoCoMo seeds | MemBench seeds |
|:--|:--|:--|
| Qwen3.6-Flash | 20260903, 20260904, 20260905 | 20260906, 20260907, 20260908 |
| GPT-5.1 | 20260915 | 20260915 |

- Qwen scores average three rollouts. GPT-5.1 scores come from one rollout. The GPT-5.1 LoCoMo result is the retained second repair candidate.
- The default comparison is a fresh evaluation of the unchanged memory in the same round. GPT-5.1 on MemBench compares with the previously retained result instead.
- LoCoMo includes all five categories. The historical adversarial setting can present reference-derived answer choices. MemBench uses multiple-choice accuracy and isolates retrieval by sample. The historical verification step can omit option text.
- The repository includes the method and preparation scripts. Provider responses, original memory snapshots and model weights are external inputs. Re-extraction and new API calls can yield different scores.

</details>

<a id="evolution"></a>
## 🧬 Self-Evolution Trajectory

![Evolution of LoCoMo F1 and MemBench accuracy for Qwen3.6-Flash and GPT-5.1](assets/trajectory.png)

The paper aligns progress across eight plotted checkpoints. The largest jump on MemBench with Qwen comes when memory repair begins: accuracy rises from 65.21% to 78.44%. The final 79.76% appears as 79.80% in the main table after rounding to one decimal place.

The code counts the two stages separately: up to eight configuration evaluations including the initial state, then a frozen-configuration evaluation and up to three repair rounds by default. Control evaluations can add QA passes. The plotted checkpoints are not a count of API passes.

<a id="transfer"></a>
## 🔄 Transfer

The appendix reports how a learned configuration performs with another answer model or dataset. Rows identify the source configuration; columns identify the evaluation target.

| MemBench configuration | Qwen3.6-Flash accuracy | GPT-5.1 accuracy |
|:--|--:|--:|
| Evolved with Qwen3.6-Flash | 79.80 | 69.25 |
| Evolved with GPT-5.1 | 78.37 | 75.20 |

| Qwen3.6-Flash configuration | LoCoMo F1 | MemBench accuracy |
|:--|--:|--:|
| Evolved on LoCoMo | 65.13 | 75.99 |
| Evolved on MemBench | 42.86 | 79.80 |

Cross-dataset runs used target-adapted memories. The tables report configuration transfer, not zero-shot transfer of the source memory store. The commands above cover the main experiments.

<a id="citation"></a>
## 📝 Citation

```bibtex
@misc{evospace2026,
  title = {{EvoSpace}: Co-Evolving the Harness and Edit Space for Memory-Grounded Question Answering},
  year  = {2026},
  note  = {Research code},
  url   = {https://github.com/zhugaofeng1027/Evospace}
}
```

### Acknowledgments

We build on [EvolveMem](https://github.com/aiming-lab/SimpleMem/tree/main/EvolveMem) and thank the authors of [LoCoMo](https://github.com/snap-research/locomo) and [MemBench](https://github.com/import-myself/Membench) for releasing their benchmarks.
