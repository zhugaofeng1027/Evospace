# Scaffold-evolution protocol

This document describes the first executable protocol for testing whether the
agent can expand its intervention Scaffold.  It is deliberately separate from
the existing configuration-evolution loop.

## Definition

For this experiment a Scaffold route is a typed pair

\[
  r=(\sigma,z),\qquad
  \sigma\in\{\text{global},\text{category},\text{query}\},
  \quad z\in\{\text{retrieval},\text{harness},\text{memory}\}.
\]

The Scaffold at version `k` is a finite route set `S_k`.  A configuration
change keeps `S_k` fixed; a Scaffold change modifies the route set itself:

```text
S_k --propose/initialize/apply/validate--> S_{k+1}
```

The registry records every transition, including rejected proposals and
rollbacks.  A rejected route never becomes visible to the router.
Registry checkpoints are JSON-serializable and can be restored with
`ScaffoldRegistry.restore(...)`; proposal statuses and the event log survive a
resume, so rejected routes are not silently reconsidered.

The two fixed baselines are:

```text
S_EvolveMem = {(global, retrieval), (category, harness)}
S_ours      = S_EvolveMem ∪ {(query, memory)}
```

## Reusing the native action space

The mechanism label does not introduce a second configuration vocabulary. A
route binds an existing native action candidate to a new scope:

```text
route       = (scope, mechanism)
configuration = existing ActionCandidate.patch
execution   = scope selector + native executor
```

The one-step API is:

```python
bound = action_space.bind_native(
    ScaffoldRoute("category", "retrieval"),
    native_candidate,
    selector="3",
)
state = state.apply(bound)
retrieval_cfg = state.materialize_retrieval_config(category="3")
```

For example, a native retrieval patch such as
`{fusion_mode: "rrf", semantic_top_k: 15}` can be bound to
`(global, retrieval)`, `(category, retrieval)`, or `(query, retrieval)`.
Category bindings are materialized through the existing
`RetrievalConfig.per_category_overrides`; query bindings are ephemeral
per-query overlays. Harness bindings reuse the existing answer-style,
verification, and benchmark prompt fields. Memory bindings reuse
`ExtractionConfig` fields and the existing `MEMORY_OPERATIONS` vocabulary.
`ExistingActionSpace.from_diagnosis(...)` imports both the native retrieval
candidate list and existing extraction suggestions, so a memory route is also
a rebinding of a native field/operation rather than a new action family.

The scope-aware adapter lives in `evolvemem/scaffold_actions.py`. It projects
native `ActionCandidate` objects into a mechanism family without changing
their source, patch, rank, or provenance. The current runner still consumes a
frozen score table; a real evaluator can use `ScopedConfiguration.materialize`
to pass the resulting native configuration to the existing retrieval/harness
and memory executors. `materialize_retrieval_config(category=..., qid=...)`
returns the actual native `RetrievalConfig` dataclass, so a category route can
reuse the same retrieval action with only its scope changed. A bound action can
also be attached to `ScaffoldRegistry.propose_action(...)`; the proposal and
event log then retain the native action id, patch, selector, and provenance.
`ScaffoldExperimentRunner(..., route_actions={route_key: bound})` and
`run_all_strategies(..., route_actions=...)` carry those bindings through the
offline promotion protocol; omitting the mapping preserves the provider-free
route-only behavior.

The default bounded candidate registry also contains `(query, retrieval)`,
`(query, harness)`, and `(category, retrieval)`.  These correspond to the T5,
T4, and bounded category-retrieval probes; retaining them as candidates lets
the experiment report rejection rather than silently omitting them.

## Causal arms

| Arm | Initial Scaffold | Can add a route? | Purpose |
|---|---|---:|---|
| `fixed_em` | `S_EvolveMem` | no | no-expansion control |
| `fixed_ours` | `S_ours` | no | manual route-addition positive control |
| `dynamic` | `S_EvolveMem` | diagnostic proposal + independent gate | autonomous discovery/promotion |
| `random` | `S_EvolveMem` | budget-matched random proposal + same gate | chance/budget control |

The dynamic arm reads only precomputed diagnostic proposal signals during the
proposal stage.  Route scores from `promotion_validation` decide acceptance;
they are not used to manufacture the proposal.  `future_test` is not read
until the final route set and router are frozen.

## Temporal data contract

The runner consumes JSONL (or a JSON object with a `records` list).  Each row
has the following minimum fields:

```json
{
  "qid": "q-001",
  "split": "evolution_train",
  "category": "3",
  "failure_type": "retrieval_miss",
  "baseline_score": 0.42,
  "route_scores": {
    "global:retrieval": 0.42,
    "category:harness": 0.43,
    "query:memory": 0.61
  },
  "route_costs": {"query:memory": 1.5},
  "diagnosis": {"suggested_routes": ["query:memory"]}
}
```

Allowed split aliases are `evolution_train`, `promotion_validation`, and
`future_test` (with `train`, `validation`, and `future` accepted as aliases).
The route score table is a frozen evaluator interface: a real benchmark adapter
can generate these scores from fresh model calls without changing the registry
or analysis code.

## Transaction and promotion protocol

Every candidate follows the same state machine:

```text
propose → initialize → apply (tentative) → accept/reject
                                      ├─ reject → rollback
                                      └─ accept → promote
```

Promotion requires:

```text
mean(candidate - incumbent) ≥ promotion_threshold
harm_rate ≤ max_harm_rate
support ≥ min_validation_support
cost budget not exceeded
```

The incumbent is selected by a router fitted on `evolution_train`; the
candidate is evaluated independently on `promotion_validation`.  The final
router is fitted on train + validation and evaluated once on `future_test`.
When more than one proposal is allowed, the validation rows are deterministically
partitioned into disjoint proposal batches; a later proposal cannot repeatedly
reuse the same promotion labels.

## Commands

Create a provider-free manifest:

```bash
python scripts/prepare_scaffold_evolution_manifest.py \
  --input /path/to/frozen_route_scores.jsonl \
  --output /path/to/manifest.json
```

To construct the frozen table from separate evaluator outputs, use
`scripts/merge_scaffold_route_scores.py`.  It strictly checks qid alignment;
existing `route_scores` and `route_costs` in the baseline rows are retained,
while explicit route files overlay those keys.  This permits evaluating only
newly proposed routes without losing incumbent scores needed by the gate.

Run all four arms on a frozen table:

```bash
python scripts/run_scaffold_evolution.py \
  --input /path/to/frozen_route_scores.jsonl \
  --output-dir experiments/scaffold_evolution/<run_id> \
  --seed 0 --max-proposals 1
```

Run an offline sanity check without any provider calls:

```bash
python scripts/run_scaffold_evolution.py \
  --demo --output-dir experiments/scaffold_evolution/smoke
```

Analyze paired future-query deltas:

```bash
python scripts/analyze_scaffold_evolution.py \
  experiments/scaffold_evolution/<run_id> \
  --output-dir experiments/scaffold_evolution/<run_id>/analysis
```

The safety/ablation controls are explicit rather than hidden in the runner:

```bash
# diagonal-only versus the bounded or full 3×3 candidate registry
python scripts/run_scaffold_evolution.py --input scores.jsonl \
  --candidate-set diagonal --output-dir experiments/scaffold_evolution/diagonal

# compare diagnosis, raw-history, and empty experience sources
python scripts/run_scaffold_evolution.py --input scores.jsonl \
  --experience-mode raw_history --output-dir experiments/scaffold_evolution/raw_history
python scripts/run_scaffold_evolution.py --input scores.jsonl \
  --experience-mode empty --output-dir experiments/scaffold_evolution/empty_experience

# disable the route-specific harm guard
python scripts/run_scaffold_evolution.py --input scores.jsonl \
  --disable-guard --output-dir experiments/scaffold_evolution/no_guard
```

These are ablations of the same protocol, not additional headline methods.
`fixed_ours` is the manual/oracle route-addition control; `dynamic` versus
`fixed_ours` isolates discovery and promotion after route value is available.

The analyzer reports both `dynamic_vs_fixed_em` (route value plus discovery)
and `dynamic_vs_fixed_ours` (discovery/promotion value after the route is
already manually available).  It computes paired bootstrap intervals over the
same untouched future query IDs, plus harm fraction, route reuse, promotion
counts, and cost.

## Claim boundary

The smoke fixture only checks protocol mechanics.  It is not a benchmark
result and makes no claim about autonomous Scaffold evolution.  A paper claim
requires a real evaluator, conversation-level train/promotion/future splits,
matched seeds and budgets, independent validation, and explicit reporting of
accepted and rejected routes.  Generating a proposal from a fixed candidate
registry is a bounded first step; genuinely open-ended operator generation
(`new z`) is intentionally deferred until this protocol is validated.
