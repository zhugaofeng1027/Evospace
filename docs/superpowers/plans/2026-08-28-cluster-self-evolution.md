# Cluster Self-Evolution Implementation Plan

**Spec:** `docs/superpowers/specs/2026-08-28-cluster-self-evolution-design.md`

## 1. Native Candidate Adapter

**Files:**
- Create `evolvemem/cluster_candidates.py`
- Create `tests/test_cluster_candidates.py`

**TDD steps:**
1. Test that rank zero exactly reproduces native `suggest_config_update`.
2. Test canonical recipe IDs, full atomic patches, expected lift metadata, and
   declaration-order provenance.
3. Test TODO candidates, no-op removal, duplicate-patch removal, benchmark
   gating, and exact rejected-attempt filtering.
4. Implement immutable candidate objects and the adapter until tests pass.

## 2. Priority and Online Effects

**Files:**
- Create `evolvemem/cluster_priority.py`
- Create `tests/test_cluster_priority.py`

**TDD steps:**
1. Test one-global-cluster initialization and posterior normalization.
2. Test exact native fallback with zero evidence.
3. Test weighted online moments, LCB, support shrinkage, posterior marginal
   scoring, deterministic ties, and high-confidence override.
4. Test serialization round-trip and invalid/non-finite inputs.
5. Implement the minimal statistics and selector.

## 3. Dynamic Split and Merge

**Files:**
- Create `evolvemem/cluster_structure.py`
- Create `tests/test_cluster_structure.py`

**TDD steps:**
1. Test no split under inadequate support or no held-out improvement.
2. Test deterministic split on two opposing action-response populations.
3. Test masked missing-action handling and posterior reassignment.
4. Test merge of action-equivalent clusters and preservation of total mass.
5. Implement conservative deterministic split/merge and audit records.

## 4. Runtime, Timing, and Recovery

**Files:**
- Create `evolvemem/cluster_runtime.py`
- Create `tests/test_cluster_runtime.py`

**TDD steps:**
1. Test pending action registration and rejection of same-round feedback.
2. Test chronological update, idempotent observation IDs, posterior update,
   effect update, and scheduled structure evolution.
3. Test atomic persistence/restore and deterministic next selection.
4. Test decision trace fields and fallback on learner failure.
5. Implement the controller and persistence layer.

## 5. EvolutionEngine Integration

**Files:**
- Modify `evolvemem/evolution.py`
- Modify `run_evolution.py`
- Create `tests/test_cluster_evolution_integration.py`

**TDD steps:**
1. Test disabled-mode behavior is unchanged.
2. Test enabled round zero selects the exact native proposal.
3. Test round `t+1` feedback updates the action selected at round `t`, never
   before selection.
4. Test selected alternative still passes through native config validation,
   recipe atomicity, step cap, elitism, rollback, and prior-attempt history.
5. Test checkpoint/resume restores cluster state and pending action.
6. Add configuration/CLI flags and integration hooks until tests pass.

## 6. Verification

1. Run all focused `test_cluster_*.py` tests.
2. Run existing diagnosis, cookbook, Stage 0, logging, and resume tests.
3. Run the broader unit suite if runtime permits.
4. Inspect generated state and trace artifacts from a deterministic smoke run.
5. Report any unrelated pre-existing failures separately.

