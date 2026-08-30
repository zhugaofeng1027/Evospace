# Global-to-Local Action Scope Evolution: Design

**Date:** 2026-08-28

## Objective

Extend native EvolveMem with a self-evolving cluster scope that learns which
already-eligible action should receive higher priority. The extension must use
the same initial information and behavior as EvolveMem. It must not use teacher
clusters, offline response-cluster labels, a fixed K, or future-round feedback.

## Non-Negotiable Invariants

1. The initial state contains exactly one cluster named `global`.
2. Every query has posterior probability 1.0 on `global` initially.
3. Every cluster-action residual is zero initially.
4. With no learned evidence, the selected proposal is byte-for-byte equivalent
   to `MemoryDiagnostics.suggest_config_update`.
5. Native EvolveMem owns candidate eligibility, cookbook trigger matching,
   recipe atomicity, TODO priority, prior-attempt rejection, benchmark gates,
   field validation, and the per-round step cap.
6. Cluster state may only consume observations that are chronologically
   available before the next action is selected.
7. Protocol A may use the previous round's Token-F1 response. Protocol B may
   use only delayed or deployment-visible feedback supplied by the caller.

## Candidate Model

`NativeCandidateAdapter` materializes a stable action identity without changing
native semantics. The candidate pool contains:

- `native:selected`: the exact config produced by the existing diagnosis and
  cookbook selector. This candidate is rank zero.
- Triggered cookbook recipes, with the canonical recipe name, full atomic
  patch, declaration order, and `expected_lift_pp`.
- Tier-1 TODO actions that are currently eligible.

Alternatives are retained so learned cluster evidence can override the native
selection later. They never displace `native:selected` while all residuals are
zero. Duplicate patches and exact previously rejected actions are removed.

## Priority Fusion

For eligible candidate action `a`, query/context `x`, and run history `H_t`:

```text
score(a | x, H_t) = native_score(a)
                  + sum_c posterior(c | x, H_t)
                          * shrinkage(c, a)
                          * LCB(delta(c, a))
```

where:

```text
shrinkage(c, a) = n(c, a) / (n(c, a) + kappa)
```

The native selected candidate receives score 0. Alternatives receive a small,
rank-dependent negative score. Thus a cluster override requires positive,
supported lower-bound evidence large enough to pay the native override margin.
Ties are resolved by native rank and stable action ID.

## Online State

The runtime stores:

- Query-to-cluster soft posteriors.
- Per-query sparse action-response profiles.
- Per-cluster/action weighted online moments.
- Pending actions awaiting a chronologically later response.
- Split/merge audit records and monotonically increasing state revision.

An observation is `(query_id, action_id, response, round_id)`. A pending action
selected in round `t` can be updated only by feedback from round `t+1` or later.
Duplicate observation IDs are idempotent.

## Self-Evolving Structure

The runtime periodically proposes a deterministic binary split of one cluster
from its member query response profiles. Missing action cells are masked, not
filled with zero. A split is accepted only when all of these hold:

- Both children meet minimum query and observation support.
- The children differ on at least one sufficiently supported action.
- Leave-one-query-out response prediction error improves by the configured
  margin over the parent.
- Repeating the split over deterministic bootstrap resamples reaches the
  stability threshold.

Clusters are merged when their sufficiently supported action-effect vectors
are action-equivalent within a configured tolerance. Split and merge decisions
are conservative and deterministic for a fixed state and seed.

The prior offline K=15 result is never read by runtime code. It is permitted
only in separate post-hoc analysis comparing final learned structure using
ARI/NMI and action-priority agreement.

## EvolutionEngine Integration

When `EvolutionConfig.cluster_self_evolution` is false, no cluster objects are
constructed and legacy behavior remains unchanged.

When enabled:

1. At run start, create or restore `ClusterEvolutionRuntime`.
2. After scoring round `t`, resolve the pending action from round `t-1` using
   the newly available score delta.
3. Run native diagnosis unchanged.
4. Produce the exact native selected config, then materialize eligible
   alternatives using native TODO/cookbook information.
5. Rank candidates with the cluster residual and apply the selected full patch.
6. Register that action as pending for the next round.
7. Persist cluster state and an append-only decision trace alongside round
   artifacts and include cluster state in resumable engine checkpoints.

The first integration uses run-level observations because the native engine
currently applies one global retrieval configuration to all queries. The
runtime APIs are query-keyed so query-level or batched per-query execution can
reuse the same learner without changing its statistical contract.

## Persistence and Auditability

`cluster_state.json` is written atomically and contains a schema version,
configuration, clusters, posteriors, profiles, action statistics, pending
actions, consumed observation IDs, structure audit, and revision.

`cluster_decisions.jsonl` records candidate source/ID, native rank, native
score, posterior, cluster adjustment, final score, selected action, feedback
timing, and posterior before/after. Serialization is deterministic and restore
must reproduce the next decision exactly.

## Failure Behavior

Invalid or insufficient cluster state cannot make the native run unavailable.
The controller logs the failure and returns the exact native selected config.
Unknown action IDs, non-finite feedback, same-round feedback, and malformed
state are rejected explicitly.

