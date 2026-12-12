# Cluster baseline: scope routing and evaluation

Scope: historical cluster experiments only. For EvoSpace route evaluation, use the [offline](scaffold_evolution_protocol.md) or [live](scaffold_live_protocol.md) protocol.

## 1. Purpose

This contract separates two valid but different evaluation questions:

- **Protocol A: feedback-enabled transductive evolution.** Each evaluation query may use its own gold Token-F1 after an answer has been produced, matching the original EvolveMem supervision model.
- **Protocol B: held-out scope transfer.** All learning uses gold feedback from discovery conversations; gold from held-out conversations is used only for final scoring and never enters routing, action selection, stopping, or answer selection.

The paper must not mix scores from these protocols in one comparison column. “Gold-free routing” is not a method claim. The method claim is that historical treatment-response feedback is compressed into reusable scopes and transferred to a new decision point.

## 2. Decision Timeline

For query `q` and evolution round `r`:

1. **Pre-answer state `S(q,r)`:** query, current configuration, retrieval diagnostics, previous actions, and previously permitted feedback.
2. **Routing/action decision:** choose `STOP` or at most two actions without seeing the answer or F1 that those actions will produce.
3. **Execution:** retrieve context and produce the round answer.
4. **Feedback reveal:** depending on the protocol, reveal answer-side observables and possibly gold Token-F1.
5. **State update:** accept/reject the proposal and update cluster/action statistics using only feedback permitted by the protocol.

No decision at step 2 may use information generated at steps 3–5 of the same round.

## 3. Supervision Matrix

| Signal | Offline discovery | Protocol A: current query | Protocol B: held-out query |
|---|---|---|---|
| Query/category metadata | Allowed | Allowed | Allowed |
| Retrieval IDs, ranks, scores, source composition | Allowed | Allowed when already computed | Allowed when already computed |
| Current/previous answer text and answer-change features | Allowed | Allowed after that answer exists | Allowed after that answer exists |
| Gold answer / Token-F1 from discovery conversations | Allowed | Allowed as historical prior | Allowed as historical prior |
| Current round Token-F1 before executing that round | Impossible | Impossible | Impossible |
| Current query’s earlier-round Token-F1 | Allowed for later rounds | **Allowed** | **Forbidden** |
| Held-out query gold at any routing/stopping/selection step | N/A | N/A | **Forbidden** |
| Future-round actions, answers, F1, best round | Forbidden | Forbidden | Forbidden |

Gold is therefore a valid learning and feedback signal, but its timestamp and ownership must be recorded.

## 4. Protocol A: Feedback-Enabled Transductive Evolution

### Question answered

How well can each scope granularity exploit the same per-round gold feedback budget when evolution and evaluation occur on the same query collection?

### Allowed behavior

- Round 0 first produces an answer. Its Token-F1 may then guide the Round 0 action proposal for the next evaluation.
- For later rounds, the current query’s previously realized Token-F1 may update its scope posterior, action LCBs, and accept/reject decision.
- Global, Cat, Query-level, and Cluster methods receive the same feedback timing, action space, maximum two actions per round, round cap, and evaluation model.
- A method may reuse statistics from earlier processed queries, but may not use future queries or future rounds.

### Required controls

- Report results after each round and the preregistered final-selection rule.
- Match or report calls and tokens; do not compare an unrestricted Query-level budget against a smaller Global budget without a compute-matched row.
- Report mean F1, harm rate relative to Global, convergence rounds, calls, tokens, and action repetition rate.
- Query-level EvolveMem is a valid method in Protocol A, not an oracle.

### Scope-discovery restriction

A cluster assignment or effect matrix computed retrospectively from a query’s completed trajectory may not be used to route that same trajectory in a method score. It is a diagnostic/oracle unless one of the following is true:

1. it was learned from earlier/discovery conversations; or
2. it was updated online using only chronologically available records.

Cross-fitted conversation folds are the preferred implementation for the Protocol A Cluster row: train the reusable prior on other conversations, then allow within-query Token-F1 feedback on the held-out fold.

## 5. Protocol B: Held-Out Scope Transfer

### Question answered

Can a learned action scope recur on unseen conversations and transfer historical treatment-response knowledge without optimizing on held-out gold?

### Split

- Split by complete conversation, never by query.
- Discovery conversations may use gold for cluster discovery, effect estimation, LCB construction, router training, calibration, and hyperparameter selection.
- Held-out conversations remain sealed until all routing outputs and final answers are committed.

### Held-out execution

- At Round 0, predict a cluster posterior using observable query/retrieval/answer-state features.
- Select `STOP` or a top-m action bundle using discovery-only LCB priors.
- Dynamic updates may use executed actions, retrieval changes, answer changes, model confidence, and other gold-independent observables.
- Dynamic updates may not use held-out Token-F1, exact match, reference overlap, best round, or any statistic derived from the held-out reference answer.
- The final answer must be selected by a preregistered gold-independent rule. Gold is revealed only after the final output ledger is frozen.
- The primary Protocol B evaluation does not update the router using gold from earlier held-out queries. A separate sequential-deployment variant may do so, but must be labeled separately.

### Baselines

| Method | Protocol B interpretation |
|---|---|
| Global EvolveMem | Transfer the discovery-learned global configuration/bundle |
| Cat-level EvolveMem | Transfer one discovery-learned configuration/bundle per Cat |
| Input-similarity routing | Retrieve experiences by observable input similarity |
| Random partition routing | Same K, sample sizes, pooling, and action-prior machinery with random scopes |
| MCQ rule + fixed rewrite | Handwritten Cat5/MCQ rescue rule |
| Cluster routing (ours) | Predict scope and apply discovery-only cluster-conditional priors |
| Oracle cluster | Analysis upper bound; uses held-out trajectory label and is not deployable |
| Query-level EvolveMem | `N/A` as a transferable learned policy; optional transductive upper bound must be visually separated |

### Required metrics

- Final mean Token-F1 and conversation-block bootstrap CI.
- Harm rate relative to transferred Global on the same query.
- Freeze/abstention rate and utility-risk curve.
- Calls, tokens, and executed rounds.
- Blind cluster accuracy, macro-F1, confusion matrix, and predicted-versus-oracle routing gap.
- Report `freeze/evolve/rescue` performance separately from full K-way prediction.

## 6. Feature Layers

To prevent accidental leakage, router features are registered in two layers:

### Layer O: observable in both protocols

- Query form and permitted category metadata.
- Retrieval counts, ranks, score margins/entropy, source overlap, and redundancy.
- Current configuration and action history.
- Generated-answer length, abstention markers, self-consistency, verifier confidence, and answer-change features.
- No reference-answer-derived feature.

### Layer G: realized gold feedback

- Previous-round Token-F1 and delta F1.
- Gold-based accept/reject result and cluster/action posterior updates derived from it.

Protocol A uses `O + G` after feedback is revealed. Protocol B uses `O` only on held-out conversations. Every feature table must contain `available_at_round` and `requires_current_query_gold` metadata.
