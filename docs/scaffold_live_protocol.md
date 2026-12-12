# EvoSpace: live Scaffold D/F9 protocol

`scripts/run_scaffold_evolution_live.py` is the online counterpart of the
provider-free `scripts/run_scaffold_evolution.py`.  It calls the qualified
full-LoCoMo evaluator, Qwen diagnosis/manager path, and complete self-guided
(SG) memory extractor.  The offline runner and its frozen-score semantics are
unchanged.

### Arms

The candidate registry is the complete Cartesian product:

```text
scope     = global | category | query
mechanism = retrieval | harness | memory
```

This produces nine route-bound action families.  A route is not a concrete
configuration change: each round first creates one native retrieval patch,
one native harness patch, and one native memory ADD action, then binds those
native actions to all three scopes.

- **D (Dynamic):** R0 activates only native EvolveMem's
  `global:retrieval` and `category:harness`.  The other seven routes are
  selectable proposals.  An inactive route becomes active only when its first
  action passes the validation gate.
- **F9 (Full-9):** all nine routes are active at R0.

Both arms share the nine-route registry. Eligibility depends on the arm and
rejection history (see below); at most one action is evaluated per round.  `rounds=8` means R0 plus seven actions (R1--R7).  Within each seed, D
and F9 fork byte-identical R0 rows, theta, and M0.

### Scope execution

- A global route targets all qids.
- Category and query routes choose a category using only evolution-train
  evidence.  A category route creates one category overlay.  A query route
  creates independent per-qid overlays for every qid satisfying that learned
  selector; it is never represented internally as a category override.
- Retrieval and harness actions materialize the existing native
  `RetrievalConfig` for each qid.
- Memory actions call
  `run_frozen_memory_mechanism_ablation.sg_scoped_additions`.  The bridge
  removes reference/gold fields.  During promotion it extracts only for
  selected evolution-train qids plus the current fresh validation slice;
  later validation inputs remain unread.  At frozen future evaluation it
  replays each accepted memory policy on selected future qids.
  Global additions have no `target_qids`; category additions are visible only
  to qids in the selected category; query additions retain the extractor's
  exact qid targets.

Every candidate is evaluated only on its target population.  The merge helper
requires exact qid equality and fails closed if any non-target qid changes.

### Data isolation and gate

Conversations, not qids, are deterministically partitioned into:

```text
60% evolution_train
20% promotion_validation
20% future_test
```

The split hash depends only on seed and conversation ID.  Validation
conversations are assigned round-robin to seven fixed slices; a slice is used
by one proposal only.  Diagnosis, native patch generation, and selector
choice read evolution-train rows.  An action is committed only when its target
population on the current fresh validation slice satisfies all of:

```text
support >= min_validation_support
mean Token-F1 gain > 0
harm rate <= max_harm_rate
```

The defaults are support 10 and harm rate 0.10.  Rejected actions restore the
configuration, memories, rows, and active route set.  The future split is not
shown to diagnosis, manager, or the gate.  After R7, accepted memory policies
are replayed on future questions without reference answers or scores; the
frozen Scaffold is then evaluated once on future-test.  The future paired
delta is the primary result.  A reconstructed full-LoCoMo score is emitted as
a secondary comparison metric.

### Reproducibility and launch gate

Each arm writes a manifest, per-round rows, memory snapshot, native theta,
complete scoped Scaffold state, episodes, manager/diagnosis artifacts, and a
completion marker.  Resume is allowed only when the manifest is identical.

`run-all` and `run-seeds` require `--predecessor-root`.  Before loading the
embedding model or contacting the provider, the runner requires valid
`completed.json`, `REPORT.json`, and `status.json` markers whose status is
terminal.  Missing, invalid, or running markers abort the launch.

The external package must contain `inputs/locomo_qa.json` (1,986 questions),
`inputs/locomo_sessions.json` (272 sessions) and `memory/M0.json` (5,149
memories). Set `OPENAI_API_KEY` and `OPENAI_API_BASE` for a live run. The
provider must also support the model-list check. Use a separate output root
for each protocol. The following preflight checks the package and route
bindings without making provider calls:

```bash
python scripts/run_scaffold_evolution_live.py preflight \
  --package-root /path/to/full_locomo_package \
  --embed /path/to/all-MiniLM-L6-v2 \
  --predecessor-root /path/to/current_experiment
```

Three-seed paired launch (defaults: `20260919,20260920,20260921`):

```bash
python scripts/run_scaffold_evolution_live.py run-seeds \
  --package-root /path/to/full_locomo_package \
  --embed /path/to/all-MiniLM-L6-v2 \
  --predecessor-root /path/to/current_experiment \
  --output-root /path/to/new_output \
  --model Qwen/Qwen3.5-35B-A3B \
  --seeds 20260919,20260920,20260921 \
  --rounds 8 --concurrency 8
```

`run-seeds` deliberately forbids `--shared-r0-source`: each seed creates its
own R0, while the two arms within that seed share it.  `run-all` supports an
explicit compatible shared R0 for one-seed smoke or recovery.

### Proposal eligibility policy

The manager does not receive all discoverable routes unconditionally:

- Arm D starts with the two native active routes and proposes only from that
  active set while actions continue to be accepted. After two consecutive
  rejected actions, the full nine-route registry is exposed so an inactive
  route can be proposed. Any accepted action resets the rejection streak; a
  newly accepted inactive route is promoted and the next round returns to the
  now-expanded active-only set.
- Arm F9 keeps all nine routes active, but initially exposes only the three
  global routes to the manager. After two consecutive rejected global
  actions, category and query routes are unlocked permanently for that arm.

The thresholds are explicit and reproducible through
`--dynamic-expansion-patience` and `--f9-global-patience` (both default to
`2`). Eligibility is reconstructed from saved chronological episodes, so a
resumed run follows the same policy. The complete typed registry remains the
policy action space. If a native proposer cannot produce a non-noop executable
delta for one mechanism in a particular round, its routes are recorded as
temporarily unavailable and the manager sees the remaining feasible routes
inside the policy-eligible subset; an empty feasible subset fails closed.
Runs using this policy identify themselves as native-full protocol
`live_scaffold_dynamic_vs_full9_native_full_v3` (or split protocol `v2`) so
they cannot be confused with the earlier always-visible candidate policy.

### Native full-data mode

Use `--data-flow native_full` when the comparison must follow native
EvolveMem's full LoCoMo data flow rather than the split protocol. In this
mode no train, validation, or future partition is created:

- all 1,986 qids are visible to diagnosis and the manager in every round;
- a scoped route evaluates its target inside the complete 1,986-row
  incumbent, then merges the target results back into that full pool;
- commit/revert uses native EvolveMem's strict rule: full-pool mean Token-F1
  must increase (`gain > 0`); the split-mode support and harm-rate gate is not
  applied;
- every R0--R7 checkpoint and the final result contain exactly the same 1,986
  unique qids; no frozen-future replay or secondary reconstructed score is
  emitted.

One paired seed, sharing an exact R0 between D and F9:

```bash
python scripts/run_scaffold_evolution_live.py run-all \
  --data-flow native_full \
  --package-root /path/to/full_locomo_package \
  --embed /path/to/bge-base-en-v1.5 \
  --predecessor-root /path/to/completed_predecessor \
  --output-root /path/to/native_full_output \
  --model Qwen/Qwen3.5-35B-A3B \
  --seed 20260919 --rounds 8 --concurrency 8
```

The output root records `full_population_manifest.json` with
`split_performed=false`, the full qid hash, and the data population used by
diagnosis, candidate evaluation, acceptance, and reporting.
