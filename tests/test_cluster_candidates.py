from __future__ import annotations

from dataclasses import replace

from evolvemem.cluster_candidates import NativeCandidateAdapter
from evolvemem.diagnosis import DiagnosisReport, MemoryDiagnostics
from evolvemem.evolution import weak_initial_config


def _diagnostics() -> MemoryDiagnostics:
    return MemoryDiagnostics(llm_call=None)


def test_native_rank_zero_exactly_matches_existing_suggestion() -> None:
    diagnostics = _diagnostics()
    current = vars(replace(weak_initial_config())).copy()
    report = DiagnosisReport(
        total_questions=10,
        category_f1={1: 0.2, 3: 0.1, 5: 0.2},
        parameter_suggestions={"fusion_mode": "rrf", "semantic_top_k": 15},
    )
    expected = diagnostics.suggest_config_update(
        report, current, benchmark="locomo", max_changes=2,
    )

    candidates = NativeCandidateAdapter(diagnostics).build(
        report=report,
        current_config=current,
        attempt_history=[],
        benchmark="locomo",
        max_changes=2,
    )

    assert candidates[0].native_rank == 0
    assert candidates[0].resulting_config == expected
    assert candidates[0].source == "native_selected"


def test_recipe_candidate_keeps_canonical_identity_patch_and_lift() -> None:
    diagnostics = _diagnostics()
    current = vars(replace(weak_initial_config())).copy()
    report = DiagnosisReport(
        total_questions=10,
        category_f1={1: 0.2, 3: 0.1, 5: 0.2},
        parameter_suggestions={"semantic_top_k": 10},
    )

    candidates = NativeCandidateAdapter(diagnostics).build(
        report=report,
        current_config=current,
        attempt_history=[],
        benchmark="locomo",
        max_changes=2,
    )
    recipe = next(c for c in candidates if c.action_id == "recipe:rrf_fusion_warmup:v1")

    assert recipe.source == "cookbook"
    assert recipe.expected_lift_pp == 6.0
    assert recipe.patch["fusion_mode"] == "rrf"
    assert recipe.patch["semantic_top_k"] == 15
    assert recipe.atomic is True


def test_candidates_remove_noops_duplicates_and_exact_rejected_actions() -> None:
    diagnostics = _diagnostics()
    current = vars(replace(weak_initial_config())).copy()
    report = DiagnosisReport(
        total_questions=10,
        category_f1={1: 0.2, 3: 0.1, 5: 0.2},
        parameter_suggestions={"semantic_top_k": 10},
    )
    rejected = [{
        "round": 1,
        "accepted": False,
        "diff": {"enable_entity_swap": (False, True)},
    }]

    candidates = NativeCandidateAdapter(diagnostics).build(
        report=report,
        current_config=current,
        attempt_history=rejected,
        benchmark="locomo",
        max_changes=2,
    )

    patches = [candidate.patch for candidate in candidates]
    assert all(patch for patch in patches)
    assert len({candidate.patch_fingerprint for candidate in candidates}) == len(candidates)
    assert {"enable_entity_swap": True} not in patches
