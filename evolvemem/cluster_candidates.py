"""Native EvolveMem candidate identities for cluster-conditioned ranking.

The adapter never replaces native diagnosis.  It records the exact native
proposal as rank zero, then exposes currently eligible cookbook and TODO moves
as alternatives that may receive a learned residual priority later.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from .diagnosis import DiagnosisReport, MemoryDiagnostics
from .evolution_cookbook import Recipe, match_recipes


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _fingerprint(value: Any) -> str:
    return sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _config_diff(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: deepcopy(after[key])
        for key in sorted(after)
        if key not in before or before.get(key) != after.get(key)
    }


@dataclass(frozen=True)
class ActionCandidate:
    """One complete, already validated next-configuration candidate."""

    action_id: str
    source: str
    patch: dict[str, Any]
    resulting_config: dict[str, Any]
    native_rank: int
    native_score: float
    expected_lift_pp: float = 0.0
    atomic: bool = False
    provenance: str = ""

    @property
    def patch_fingerprint(self) -> str:
        return _fingerprint(self.patch)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "source": self.source,
            "patch": deepcopy(self.patch),
            "resulting_config": deepcopy(self.resulting_config),
            "native_rank": self.native_rank,
            "native_score": self.native_score,
            "expected_lift_pp": self.expected_lift_pp,
            "atomic": self.atomic,
            "provenance": self.provenance,
        }


class NativeCandidateAdapter:
    """Expose native TODO/cookbook priority without changing native fallback."""

    VERSION = "v1"

    def __init__(
        self,
        diagnostics: MemoryDiagnostics,
        *,
        override_margin: float = 0.01,
    ) -> None:
        self.diagnostics = diagnostics
        self.override_margin = float(override_margin)

    def build(
        self,
        *,
        report: DiagnosisReport,
        current_config: dict[str, Any],
        attempt_history: list[dict[str, Any]],
        benchmark: str,
        max_changes: int | None,
    ) -> list[ActionCandidate]:
        current = deepcopy(current_config)
        native_result = self.diagnostics.suggest_config_update(
            report,
            deepcopy(current),
            benchmark=benchmark,
            max_changes=max_changes,
        )
        native_patch = _config_diff(current, native_result)
        candidates: list[ActionCandidate] = []
        if native_patch:
            invoked = getattr(report, "invoked_recipe", None)
            native_id = (
                f"recipe:{invoked}:{self.VERSION}"
                if invoked
                else f"action:patch:{_fingerprint(native_patch)[:20]}"
            )
            candidates.append(ActionCandidate(
                action_id=native_id,
                source="native_selected",
                patch=native_patch,
                resulting_config=deepcopy(native_result),
                native_rank=0,
                native_score=0.0,
                atomic=bool(invoked),
                provenance="MemoryDiagnostics.suggest_config_update",
            ))

        report_fields = {
            "category_f1": dict(report.category_f1),
            "abstention_count": report.abstention_count,
            "total_questions": report.total_questions,
            "overall_f1": report.overall_f1,
            "total_memories": 0,
        }
        recipes = match_recipes(
            report_fields, current, attempt_history, benchmark=benchmark,
        )
        proposals: list[tuple[str, str, dict[str, Any], float, bool, str]] = []
        for index, recipe in enumerate(recipes):
            proposals.append(self._recipe_proposal(recipe, index))
        proposals.extend(self._todo_proposals(report, current, benchmark))

        seen = {candidate.patch_fingerprint for candidate in candidates}
        rejected = self._rejected_fingerprints(attempt_history)
        for action_id, source, suggestion, lift, atomic, provenance in proposals:
            synthetic = DiagnosisReport(
                overall_f1=report.overall_f1,
                total_questions=report.total_questions,
                zero_f1_count=report.zero_f1_count,
                category_f1=dict(report.category_f1),
                abstention_count=report.abstention_count,
                wrong_answer_count=report.wrong_answer_count,
                parameter_suggestions={} if atomic else deepcopy(suggestion),
                invoked_recipe=(action_id.split(":")[1] if atomic else None),
            )
            resulting = self.diagnostics.suggest_config_update(
                synthetic,
                deepcopy(current),
                benchmark=benchmark,
                max_changes=max_changes,
            )
            patch = _config_diff(current, resulting)
            fingerprint = _fingerprint(patch)
            if not patch or fingerprint in seen or fingerprint in rejected:
                continue
            rank = len(candidates)
            candidates.append(ActionCandidate(
                action_id=action_id,
                source=source,
                patch=patch,
                resulting_config=deepcopy(resulting),
                native_rank=rank,
                native_score=-self.override_margin * rank,
                expected_lift_pp=lift,
                atomic=atomic,
                provenance=provenance,
            ))
            seen.add(fingerprint)

        if candidates:
            return candidates
        return [ActionCandidate(
            action_id="native:stop:v1",
            source="native_selected",
            patch={},
            resulting_config=current,
            native_rank=0,
            native_score=0.0,
            provenance="native no-op",
        )]

    def _recipe_proposal(
        self, recipe: Recipe, declaration_index: int,
    ) -> tuple[str, str, dict[str, Any], float, bool, str]:
        return (
            f"recipe:{recipe.name}:{self.VERSION}",
            "cookbook",
            deepcopy(recipe.proposal),
            float(recipe.expected_lift_pp),
            True,
            f"evolution_cookbook declaration_index={declaration_index}",
        )

    def _todo_proposals(
        self,
        report: DiagnosisReport,
        current: Mapping[str, Any],
        benchmark: str,
    ) -> list[tuple[str, str, dict[str, Any], float, bool, str]]:
        todo: list[tuple[str, dict[str, Any], float]] = []
        if current.get("fusion_mode") in {"keyword_only", "semantic_only", "structured_only"}:
            todo.append(("multi_view_fusion", {"fusion_mode": "rrf"}, 5.0))
        if not current.get("enable_entity_swap"):
            todo.append(("entity_swap", {"enable_entity_swap": True}, 3.0))
        if not current.get("enable_answer_verification"):
            todo.append((
                "answer_verification",
                {"enable_answer_verification": True, "verification_style": "strict"},
                5.0,
            ))
        if benchmark == "locomo":
            for category, field_name in (
                (1, "locomo_cat1_single_fact"),
                (2, "locomo_cat2_temporal_format"),
                (3, "locomo_cat3_inferential_nuanced"),
                (4, "locomo_cat4_verbatim_copy"),
                (5, "locomo_cat5_mcq"),
            ):
                if not current.get(field_name):
                    weakness = max(0.0, 1.0 - float(report.category_f1.get(category, 0.0)))
                    todo.append((field_name, {field_name: True}, 2.0 + weakness))
        return [
            (
                f"todo:{name}:{self.VERSION}",
                "todo",
                patch,
                lift,
                False,
                "native Tier-1 TODO order",
            )
            for name, patch, lift in todo
        ]

    @staticmethod
    def _rejected_fingerprints(attempt_history: list[dict[str, Any]]) -> set[str]:
        rejected: set[str] = set()
        for attempt in attempt_history or []:
            if attempt.get("accepted") is not False:
                continue
            diff = attempt.get("diff") or {}
            patch = {}
            for key, transition in diff.items():
                if isinstance(transition, (list, tuple)) and len(transition) == 2:
                    patch[key] = deepcopy(transition[1])
            if patch:
                rejected.add(_fingerprint(patch))
        return rejected
