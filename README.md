<h1 align="center">EvoSpace</h1>
<h3 align="center">Co-Evolving Long-Term Memory Systems and Their Active Design Spaces</h3>

<p align="center">
  <i>Pure self-evolution of long-term memory architectures across Organization &amp; Access (<b>M</b>), Retrieval (<b>R</b>), and Utilization (<b>U</b>) with frozen open-weight 7B/8B backbones.</i>
</p>

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.10+"></a>
  <a href="#protocol"><img src="https://img.shields.io/badge/Protocol-Zero--Leakage%20split118-008a70" alt="Zero-Leakage split118"></a>
  <a href="#method"><img src="https://img.shields.io/badge/Self--Evolution-Frozen%207B%2F8B-0867ae" alt="Pure 7B/8B Self-Evolution"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> · <a href="#protocol">Zero-Leakage Protocol</a> ·
  <a href="#method">Method &amp; Capabilities</a> · <a href="#arms">Experimental Arms</a> ·
  <a href="#quick-start">Quick Start</a> · <a href="#results">Results</a> ·
  <a href="#citation">Citation</a>
</p>

> **Note on Legacy Archive:** The earlier v1 two-stage pipeline is preserved permanently under git tag [`archive/v1-iclr`](../../tree/archive/v1-iclr). The `main` branch contains the clean, zero-leakage **EvoSpace v2** codebase.

---

<a id="overview"></a>
## Overview

Self-evolving long-term memory systems face a **search-space paradox** under low supervision and finite evolution budgets: exposing all memory, retrieval, and utilization levers simultaneously overwhelms small open-weight backbones (`7B/8B`), causing noisy edits, high rollback rates, and poor generalization; conversely, fixing a narrow design space caps performance when dominant errors originate from missing memory organization or source access.

**EvoSpace** co-evolves both the **long-term memory system** $(M, R, U)$ and its **active design space** $\mathcal{E}_t \subseteq \mathcal{O}$:

- **100% Pure 7B/8B Self-Evolution**: A single frozen open-weight backbone (`Qwen/Qwen2.5-7B-Instruct` or `meta-llama/Llama-3.1-8B-Instruct`) serves simultaneously as the runtime memory QA model and the meta-evolution engine (`DIAGNOSE`, `META-EVOLVE`, `EDIT`) — **zero weight updates** and **zero external stronger optimizer LLMs**.
- **Unified Local Embeddings & Zero Re-Extraction**: All semantic indexing and consolidation use local `BAAI/bge-base-en-v1.5` (768-dim, L2-normalized). Base atomic memories (`M0`, version `v3_atomic_w20_natdate`) are extracted once per conversation and reused across all rounds and experimental arms.
- **Strict Zero-Leakage Evaluation**: Single-conversation index isolation, strict `Train / Val / Held-out Test` separation aligned with `Memory-R1 split118`, zero dataset-specific prompt hardcoding, and zero test-time label feedback.

---

<a id="protocol"></a>
## Strict Zero-Leakage Protocol

EvoSpace v2 aligns directly with the **Memory-R1 `split118`** split on LoCoMo (excluding Category 5 adversarial questions):

| Split | Conversations | QA Count | Role in EvoSpace |
| :--- | :--- | ---: | :--- |
| **`Train` ($\mathcal{D}_{\text{train}}$)** | `conv-26` (1 conversation) | 152 | Failure-trace mining and `DIAGNOSE` bottleneck attribution only |
| **`Val` ($\mathcal{D}_{\text{val}}$)** | `conv-30` (1 conversation) | 81 | Dual-set anti-noise acceptance gating and best-checkpoint selection |
| **`Held-out Test` ($\mathcal{D}_{\text{test}}$)** | `conv-41..50` (8 conversations) | 1,307 | Strictly sealed during evolution; evaluated once with the frozen configuration |

- **Conversation-Level Index Isolation**: Each conversation maintains its own independent `MultiViewIndex`; no cross-conversation retrieval or per-question memory injection exists anywhere in the codebase.
- **Pure Self-Evolution Verification**: Every run logs a phase-level token & model ledger (`run_manifest.json`) asserting `optimizer_model == backbone_model` across all non-judge calls and `0` memory extraction calls during evolution and frozen test inference once `M0` is cached.

---

<a id="method"></a>
## Method: Symmetric `2 + 6` Capability Registry & Co-Evolution

### 1. Dataset-Agnostic Memory Capability Registry ($\mathcal{O}$)

EvoSpace starts from a minimal base design space $\mathcal{E}_0 = \{R_0, P_0\}$ and progressively unlocks orthogonal, dataset-agnostic capabilities across all three memory-system layers: **Organization & Access ($M$)**, **Retrieval ($R$)**, and **Utilization ($U$)**:

| ID | Layer | Capability | Scope | Mechanism |
| :--- | :---: | :--- | :---: | :--- |
| **`R0`** | $R$ | `dense_budget` | $\mathcal{E}_0$ | Dense semantic retrieval budget (`semantic_top_k`, `max_context` $\le 30$). |
| **`P0`** | $U$ | `base_style` | $\mathcal{E}_0$ | Base answering format (`concise`, `extractive_span`, `step_then_concise`). |
| **`M1`** | $M$ | `memory_consolidation_linking` | $\mathcal{O}\setminus\mathcal{E}_0$ | **Deterministic zero-LLM** post-write memory consolidation: within-session BGE cosine deduplication (`1.0 / 0.92 / 0.88`, never merges across sessions), optional compact provenance prefix `[<timestamp> \| <persons>]`, and A-MEM 1-hop associative linking (same-session temporal + cross-session entity neighbors). |
| **`M2`** | $M$ | `evidence_gated_source_lookup` | $\mathcal{O}\setminus\mathcal{E}_0$ | Read-time **label-free** hybrid evidence-gated source dialogue lookup: triggers on `(max_sim < thr)` OR L1 abstention OR conservative zero-evidence check (`thr ∈ {0.62, 0.66, 0.70}`, `strictness ∈ {conservative, balanced}`) to recover missed facts from raw session transcripts without overwriting valid L1 answers when no new evidence is found. |
| **`R1`** | $R$ | `hybrid_multiview_rrf` | $\mathcal{O}\setminus\mathcal{E}_0$ | Dense-dominant multi-view hybrid retrieval (dense + BM25 lexical + optional structured view) with RRF or weighted fusion (dense-dominant default weights `1.5 / 0.8 / 0.4`, synced `semantic_top_k >= 20`, `max_context >= 20`) and optional MMR diversity reranking. |
| **`R2`** | $R$ | `query_planning` | $\mathcal{O}\setminus\mathcal{E}_0$ | Multi-hop query decomposition / intent planning retrieving per sub-query and merging evidence. |
| **`P1`** | $U$ | `reflective_prompt_rules` | $\mathcal{O}\setminus\mathcal{E}_0$ | Up to 6 concise, dataset-agnostic answering and reasoning rules (validated to reject retrieval-architecture jargon, meta-instruction prefixes, and vacuous punctuation directives). |
| **`P2`** | $U$ | `answer_verification` | $\mathcal{O}\setminus\mathcal{E}_0$ | Second-pass self-verification checking draft answers against retrieved evidence (`conservative | strict`). |

### 2. Progressive Co-Evolution Loop

Each round $t \in \{1, \dots, T\}$ runs four frozen-backbone steps with atomic edits (`max_edits = 1`):

1. **`DIAGNOSE` (`trace_miner.py`)**: Performs single/pair memory evidence-coverage attribution (`>= 0.75`) over $\mathcal{D}_{\text{train}}$ failures to estimate bottleneck shares $(p_M, p_R, p_U)$ across Organization/Access, Retrieval, and Utilization.
2. **`META-EVOLVE` (Exploit-Before-Expand + Capability-Level Saturation)**:
   - **Exploit-Before-Expand**: Exploits $\mathcal{E}_0$ first (including the `exploit_e0_basis` safeguard during R1–R2 so untried base capabilities are explored before the first expansion) and keeps exploiting after productive rounds.
   - **Capability-Level Saturation**: Rolling back one capability does not prematurely skip untried orthogonal capabilities in the same layer; redirection to another layer triggers only when the dominant layer is exhausted or after consecutive same-layer expansions fail.
3. **`EDIT` (Constrained Atomic Proposal)**: Proposes a single schema-validated edit inside $\mathcal{E}_t$ (with optional `priority_hint` pointing to the newly admitted capability), enforcing global state-signature deduplication and an anti-revert guard that prevents disabling a capability accepted in the immediately preceding round.
4. **Dual-Set Anti-Noise Acceptance Gate**: Computes non-test sample-weighted $\text{DevF1}$ across $\mathcal{D}_{\text{train}}$ ($n=152$) and $\mathcal{D}_{\text{val}}$ ($n=81$). A candidate is accepted if and only if:
   - Training regression guardrail holds: $\text{TrainF1}_{\text{cand}} \ge \text{TrainF1}_{\text{cur}} - 2.0\text{ pp}$;
   - `M2` cost guardrail holds (when `enable_source_lookup=True`): validation escalation rate $\le 0.40$;
   - At least one anti-noise positive gain condition holds:
     1. `val_gain`: $\Delta\text{Val} \ge +0.80\text{ pp}$ and $\Delta\text{Dev} \ge 0.0\text{ pp}$; or
     2. `dual_gain`: $\Delta\text{Val} \ge +0.50\text{ pp}$ and $\Delta\text{Train} \ge +0.50\text{ pp}$; or
     3. `weighted_dev_gain`: $\Delta\text{Val} \ge 0.0\text{ pp}$ and $\Delta\text{Dev} \ge +0.80\text{ pp}$.

---

<a id="arms"></a>
## 13 Controlled Experimental Arms

All 13 arms share the exact same `2 + 6` capability registry, `M0` memory cache, and zero-leakage evaluation pipeline:

| Group | Arm ID | Initial $\mathcal{E}_0$ | Registry Pool | Admission &amp; Hint Policy |
| :--- | :--- | :--- | :--- | :--- |
| **Main** | `dynamic_hint` | `{R0, P0}` | All 8 (`2+6`) | Full EvoSpace: Exploit-Before-Expand diagnostic admission + `priority_hint`. |
| **2×2 Edit-Space Decoupling** | `dynamic_no_hint` | `{R0, P0}` | All 8 | Diagnostic admission with `priority_hint=None`. |
| | `scheduled_hint` | `{R0, P0}` | All 8 | Fixed schedule `R1→P1→M1→M2→R2→P2` (R7 `keep`) with `priority_hint`. |
| | `scheduled_no_hint` | `{R0, P0}` | All 8 | Fixed schedule `R1→P1→M1→M2→R2→P2` (R7 `keep`) without `priority_hint`. |
| | `random` | `{R0, P0}` | All 8 | Budget-matched seeded random admission without diagnosis. |
| **Space &amp; Baseline Controls** | `full` | All 8 | All 8 | All 8 capabilities unlocked from R1 (tests search-space paradox). |
| | `limited` | `{R0, P0}` | `{R0, P0}` | Permanently locked to $\mathcal{E}_0$ (fixed narrow space control). |
| | `gepa_prompt_only` | `{P0, P1}` | `{P0, P1}` | Reflective utilization-only evolution (`M=M0`, `R=R0` fixed). |
| | `all_on` | All 8 | All 8 | Static all-capabilities-enabled control (zero evolution). |
| **Component Ablations** | `wo_mlookup` | `{R0, P0}` | All except `M2` | Removes `M2` (pure write-time `M1 + R + U`, zero source lookup). |
| | `wo_memory` | `{R0, P0}` | All except `M1, M2` | Removes both `M1` and `M2` (pure `R + U`). |
| | `wo_prompt` | `{R0, P0}` | All except `P1, P2` | Removes utilization extensions `P1` and `P2`. |
| | `wo_retrieval` | `{R0, P0}` | All except `R1, R2` | Removes retrieval extensions `R1` and `R2`. |

---

<a id="quick-start"></a>
## Quick Start

### 1. Installation &amp; Offline Verification

```bash
git clone https://github.com/zhugaofeng1027/Evospace.git
cd Evospace
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e . pytest
python -m pytest -q
```

All unit tests run completely offline using deterministic fixtures (no GPU or API calls required).

### 2. Launch Local vLLM OpenAI-Compatible Server

Serve either frozen open-weight backbone locally via `vllm`:

```bash
# Backbone 1: Qwen2.5-7B-Instruct
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --port 18302 --dtype bfloat16 --gpu-memory-utilization 0.85

# Backbone 2: Llama-3.1-8B-Instruct
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --port 18303 --dtype bfloat16 --gpu-memory-utilization 0.85
```

Multiple vLLM replicas can be passed as a comma-separated list to `--backbone-url` for round-robin concurrency.

### 3. Preflight &amp; Stage 0 Smoke Gate

```bash
# Verify split118 counts (152 / 81 / 1,307, zero Cat 5), BGE-768 embedder, and JSON mode
python run_evospace.py preflight \
  --locomo-data data/locomo10.json \
  --test-json data/locomo_test_clean_split118.json \
  --backbone-model Qwen/Qwen2.5-7B-Instruct \
  --backbone-url http://127.0.0.1:18302/v1 \
  --embed-model BAAI/bge-base-en-v1.5

# Run Stage 0 Smoke Gate (Gate 1 static ceiling probes + Gate 2 four-arm self-evolution)
python run_evospace.py smoke-gate \
  --locomo-data data/locomo10.json \
  --test-json data/locomo_test_clean_split118.json \
  --backbone-model Qwen/Qwen2.5-7B-Instruct \
  --backbone-url http://127.0.0.1:18302/v1 \
  --embed-model BAAI/bge-base-en-v1.5 \
  --cache-dir cache/evospace_v2 \
  --output-dir outputs/smoke_gate
```

### 4. Single-Arm Evolution &amp; Full Stage 1–3 Suite

```bash
# Single experimental arm (any of the 13 arms)
python run_evospace.py evolve \
  --arm dynamic_hint --seed 42 --rounds 7 --max-edits 1 \
  --locomo-data data/locomo10.json \
  --test-json data/locomo_test_clean_split118.json \
  --backbone-model Qwen/Qwen2.5-7B-Instruct \
  --backbone-url http://127.0.0.1:18302/v1 \
  --cache-dir cache/evospace_v2 \
  --output-dir outputs/qwen25_7b/dynamic_hint/seed_42

# Resumable multi-seed Stage 1-3 orchestrator (Main Table, 2x2 & Component Ablations, Transfer)
python run_evospace.py stages \
  --stage all --backbone qwen25_7b \
  --backbone-url http://127.0.0.1:18302/v1 \
  --locomo-data data/locomo10.json \
  --test-json data/locomo_test_clean_split118.json \
  --longmemeval-data data/longmemeval/longmemeval_oracle.json \
  --msc-data data/msc/msc_memgpt.json \
  --embed-model BAAI/bge-base-en-v1.5 \
  --output-dir outputs/acl2027_evospace
```

### 5. Zero-Shot Transfer (Cross-Backbone / LongMemEval-Oracle / MSC)

Evaluate a frozen memory-system configuration (`best_harness.json`) directly on another backbone or unseen benchmark with zero retraining and zero re-evolution:

```bash
# Cross-backbone zero-shot transfer (e.g., Qwen-evolved configuration deployed on Llama-3.1-8B)
python run_evospace.py transfer \
  --harness-from outputs/acl2027_evospace/qwen25_7b/dynamic_hint/seed_42/best_harness.json \
  --target-dataset locomo_test \
  --target-data data/locomo10.json \
  --test-json data/locomo_test_clean_split118.json \
  --backbone-model meta-llama/Llama-3.1-8B-Instruct \
  --backbone-url http://127.0.0.1:18303/v1 \
  --output-dir outputs/transfer/qwen_to_llama_seed42

# Cross-benchmark zero-shot transfer on LongMemEval-Oracle
python run_evospace.py transfer \
  --harness-from outputs/acl2027_evospace/qwen25_7b/dynamic_hint/seed_42/best_harness.json \
  --target-dataset longmemeval_oracle \
  --target-data data/longmemeval/longmemeval_oracle.json \
  --backbone-model Qwen/Qwen2.5-7B-Instruct \
  --backbone-url http://127.0.0.1:18302/v1 \
  --output-dir outputs/transfer/longmemeval_oracle_qwen
```

*(When MSC data is placed at `--msc-data`, `run_evospace.py stages --stage 3` automatically tracks its availability in `manifest.json` and `summary_transfer_table5.csv`.)*

---

## Repository Layout

```text
.
├── run_evospace.py                   # Unified thin CLI entry (core commands + Stage 1-3)
├── pyproject.toml                    # Package metadata (evospace v0.2.0)
├── requirements.txt                  # Runtime dependencies
├── evospace/
│   ├── __init__.py                   # Public exports
│   ├── multi_retriever.py            # Per-conversation MultiViewIndex (dense + BM25 + structured + RRF/MMR)
│   ├── self_guided_targeting.py      # Label-free session catalog & source session locator for M2
│   └── evospace_v2/
│       ├── __init__.py
│       ├── capabilities.py           # Symmetric 2+6 capability registry, validation, and 13 arm specs
│       ├── data_splits.py            # Memory-R1 split118 & LongMemEval-Oracle zero-leakage loaders
│       ├── evolver.py                # Exploit-Before-Expand loop, dual-set gate, frozen evaluator
│       ├── harness_runner.py         # Isolated memory store, M1 consolidation/linking, M2 lookup, QA reader
│       ├── llm_client.py             # OpenAI-compatible vLLM client, JSON mode, exact token/model ledger
│       ├── scoring.py                # Memory-R1 aligned set-F1, NLTK BLEU-1, and LLM-as-a-Judge export
│       └── trace_miner.py            # Single/pair evidence coverage attribution across M / R / U
├── scripts/
│   ├── run_evospace_acl.py           # Core CLI (preflight, smoke-gate, evolve, eval-frozen, transfer)
│   └── run_stage123_acl2027.py       # Resumable multi-seed Stage 1-3 experiment & CSV summary orchestrator
└── tests/
    ├── test_evospace_v2.py           # 16 unit tests covering registry, isolation, gating, M1/M2/R1, 13 arms
    ├── test_multi_retriever_metadata.py
    ├── test_self_guided_targeting.py
    └── test_semantic_search_concurrency.py
```

---

<a id="results"></a>
## Results

All evaluations follow the **strict zero-leakage `Memory-R1 split118` protocol** (`conv-26` Train / `conv-30` Val / `conv-41..50` 1,307-QA sealed Test, Cat 5 excluded) with **Memory-R1 aligned metrics** (`Token-F1` and `BLEU-1`; unified `LLM-as-a-Judge` batch evaluation pending on the 65 saved prediction files), reported as `mean ± SD` across 3 seeds (`42, 43, 44`) alongside `M2` escalation rate, average inference tokens, and rollback rate. All runs pass `pure_self_evolution_verified == True` with `0` memory re-extraction during evolution and test inference.

### 1. Main Results on LoCoMo `split118` (1,307 Sealed Test QA)

| Backbone | Method / Arm | Seeds | Token-F1 | BLEU-1 | M2 Escalation | Avg Infer Tokens | Rollback Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | :---: |
| `Qwen/Qwen2.5-7B-Instruct` | `H_0` (Dense RAG baseline) | 1 | 31.33 | 24.57 | 0.0% | 598 | — |
| `Qwen/Qwen2.5-7B-Instruct` | `full` (Fixed $\mathcal{E}_{\text{full}}$) | 3 | 35.41 ± 6.21 | 28.72 ± 6.33 | 0.0% | 609 | 80.95% |
| `Qwen/Qwen2.5-7B-Instruct` | `gepa_prompt_only` | 3 | 38.47 ± 6.16 | 31.79 ± 6.22 | 0.0% | 605 | 85.71% |
| `Qwen/Qwen2.5-7B-Instruct` | `limited` (Fixed $\mathcal{E}_0$) | 3 | 43.78 ± 0.41 | 37.37 ± 0.52 | 0.0% | 795 | 80.95% |
| `Qwen/Qwen2.5-7B-Instruct` | **`EvoSpace` (`dynamic_hint`)** | 3 | **47.10 ± 0.67** | **40.15 ± 0.60** | 23.44 ± 3.82% | 4,436 | **42.86%** |
| `Qwen/Qwen2.5-7B-Instruct` | `all_on` (Static upper bound) | 1 | 47.96 | 40.74 | 93.04% | 13,069 | — |
| `meta-llama/Llama-3.1-8B-Instruct` | `H_0` (Dense RAG baseline) | 1 | 40.09 | 34.13 | 0.0% | 565 | — |
| `meta-llama/Llama-3.1-8B-Instruct` | `all_on` (Static all-enabled) | 1 | 40.24 | 33.73 | 45.07% | 8,261 | — |
| `meta-llama/Llama-3.1-8B-Instruct` | `full` (Fixed $\mathcal{E}_{\text{full}}$) | 3 | 40.65 ± 0.88 | 34.61 ± 0.68 | 4.67 ± 8.08% | 1,275 | 95.24% |
| `meta-llama/Llama-3.1-8B-Instruct` | `gepa_prompt_only` | 3 | 41.13 ± 1.93 | 35.10 ± 1.68 | 0.0% | 612 | 95.24% |
| `meta-llama/Llama-3.1-8B-Instruct` | **`EvoSpace` (`dynamic_hint`)** | 3 | **43.93 ± 1.54** | **37.27 ± 1.13** | 0.0% | 916 | **57.14%** |
| `meta-llama/Llama-3.1-8B-Instruct` | `limited` (Fixed $\mathcal{E}_0$) | 3 | 45.14 ± 0.54 | 38.51 ± 0.41 | 0.0% | 1,050 | 66.67% |

### 2. Design-Space &amp; Component Ablations (`Qwen/Qwen2.5-7B-Instruct`, 3 Seeds, 1,307 QA)

| Study | Arm | Token-F1 | BLEU-1 | M2 Escalation | Avg Infer Tokens | Rollback Rate |
| :--- | :--- | :---: | :---: | :---: | ---: | :---: |
| **2×2 Edit-Space** | `full` | 35.41 ± 6.21 | 28.72 ± 6.33 | 0.0% | 609 | 80.95% |
| | `scheduled_hint` | 35.53 ± 0.96 | 28.16 ± 0.89 | 0.0% | 1,156 | 66.67% |
| | `scheduled_no_hint` | 39.09 ± 3.68 | 31.89 ± 3.76 | 0.0% | 1,074 | 71.43% |
| | `limited` | 43.78 ± 0.41 | 37.37 ± 0.52 | 0.0% | 795 | 80.95% |
| | `random` | 45.47 ± 1.15 | 38.61 ± 1.05 | 16.76 ± 14.69% | 3,674 | 52.38% |
| | **`dynamic_no_hint`** | **47.24 ± 0.19** | **40.12 ± 0.15** | 20.91 ± 0.22% | 4,057 | **42.86%** |
| | **`dynamic_hint`** | **47.10 ± 0.67** | **40.15 ± 0.60** | 23.44 ± 3.82% | 4,436 | **42.86%** |
| **Component Ablation** | `wo_prompt` (w/o `P1, P2`) | 46.73 ± 0.40 (`-0.37`) | 39.80 ± 0.36 | 23.41% | 4,893 | 47.62% |
| | `wo_retrieval` (w/o `R1, R2`) | 46.06 ± 0.90 (`-1.04`) | 39.21 ± 0.64 | 23.44% | 3,952 | 52.38% |
| | `wo_mlookup` (w/o `M2`) | 44.40 ± 0.19 (`-2.70`) | 37.75 ± 0.25 | 0.0% | 1,119 | 61.90% |
| | `wo_memory` (w/o `M1, M2`) | 44.39 ± 0.32 (`-2.71`) | 37.74 ± 0.38 | 0.0% | 1,202 | 52.38% |

*(On `Llama-3.1-8B-Instruct`, `dynamic_no_hint` reaches `43.17 ± 0.27 F1 / 36.65 ± 0.24 B1`, rollback `76.19%`.)*

### 3. Zero-Shot Transfer (Cross-Backbone &amp; LongMemEval-Oracle, Zero Re-Evolution)

| Transfer Type | Benchmark (`n`) | Target Backbone | Configuration | Seeds | Token-F1 | BLEU-1 | M2 Escalation | Avg Infer Tokens |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | ---: |
| Cross-Backbone | LoCoMo `split118` (`1,307`) | `Llama-3.1-8B` | **`H_qwen → Llama`** | 3 | **44.89 ± 0.53** | **38.03 ± 0.49** | 4.38% | 2,385 |
| Cross-Backbone | LoCoMo `split118` (`1,307`) | `Qwen2.5-7B` | **`H_llama → Qwen`** | 3 | **44.18 ± 0.65** | **37.48 ± 0.58** | 0.0% | 924 |
| Cross-Benchmark | LongMemEval-Oracle (`500`) | `Qwen2.5-7B` | `H_0` → **`dynamic_hint`** | 1 | 34.81 → **46.68** (`+11.87`) | 28.03 → **42.00** (`+13.97`) | 56.2% | 5,999 |
| Cross-Benchmark | LongMemEval-Oracle (`500`) | `Llama-3.1-8B` | `H_0` → **`dynamic_hint`** | 1 | 41.34 → **43.27** (`+1.93`) | 36.55 → **38.68** (`+2.13`) | 0.0% | 1,047 |

---

<a id="citation"></a>
## Citation

```bibtex
@misc{evospace2026,
  title = {{EvoSpace}: Co-Evolving Long-Term Memory Systems and Their Active Design Spaces},
  year  = {2026},
  note  = {Research code},
  url   = {https://github.com/zhugaofeng1027/Evospace}
}
```
