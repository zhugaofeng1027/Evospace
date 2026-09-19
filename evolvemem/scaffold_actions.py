"""Scope-aware bindings for EvolveMem's existing action space.

Scaffold evolution changes *where* an intervention is allowed to act. It does
not need a second, incompatible action vocabulary. This module bridges the
typed ``(scope, mechanism)`` routes in :mod:`scaffold_evolution` to the native
``ActionCandidate`` objects used by the existing evolution engine.

The bridge is intentionally provider-free. Retrieval and harness actions are
represented by the same ``RetrievalConfig`` fields as the native engine;
memory actions reuse ``MEMORY_OPERATIONS`` and ``ExtractionConfig`` fields.
The resulting scoped configuration can later be handed to the real benchmark
executor without changing the proposal/gate protocol.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from .cluster_candidates import ActionCandidate, NativeCandidateAdapter
from .diagnosis import DiagnosisReport, MemoryDiagnostics
from .extractor import ExtractionConfig
from .memory_ledger import MEMORY_OPERATIONS
from .multi_retriever import RetrievalConfig
from .scaffold_evolution import VALID_MECHANISMS, ScaffoldRoute

CONFIG_FIELDS = frozenset(RetrievalConfig.__dataclass_fields__)

# These are still native RetrievalConfig fields. They are separated only so a
# route can say "use the existing answer/harness action, but at category scope"
# without inventing a second prompt action schema.
HARNESS_ACTION_FIELDS = frozenset({
    "answer_style",
    "enable_answer_verification",
    "verification_style",
    "locomo_cat1_single_fact",
    "locomo_cat2_temporal_format",
    "locomo_cat3_inferential_nuanced",
    "locomo_cat4_verbatim_copy",
    "locomo_cat5_mcq",
    "answer_model",
    "answer_model_ensemble",
    # Native diagnosis can carry harness fields inside this shared
    # per-category container. The projection step filters its nested fields.
    "per_category_overrides",
}) & CONFIG_FIELDS
RETRIEVAL_ACTION_FIELDS = (CONFIG_FIELDS - HARNESS_ACTION_FIELDS) | {
    # The same native container may hold retrieval fields.
    "per_category_overrides",
}

EXTRACTION_FIELDS = frozenset(ExtractionConfig.__dataclass_fields__)
MEMORY_CONTROL_FIELDS = frozenset({
    "operation",
    "payload",
    "memory_ids",
    "target_qids",
    "source_evidence",
    "reason",
    "confidence",
    "parent_memory_ids",
    "result_memory_ids",
    "related_memory_ids",
})
MEMORY_ACTION_FIELDS = EXTRACTION_FIELDS | MEMORY_CONTROL_FIELDS


def action_fields(mechanism: str) -> frozenset[str]:
    """Return the native field vocabulary for one mechanism family."""

    normalized = str(mechanism).strip().lower()
    if normalized == "retrieval":
        return RETRIEVAL_ACTION_FIELDS
    if normalized == "harness":
        return HARNESS_ACTION_FIELDS
    if normalized == "memory":
        return MEMORY_ACTION_FIELDS
    raise ValueError(
        f"unsupported mechanism {mechanism!r}; expected one of "
        f"{sorted(VALID_MECHANISMS)}"
    )


def validate_action_patch(mechanism: str, patch: Mapping[str, Any]) -> None:
    """Validate that a patch belongs to the existing native action space.

    This is deliberately a vocabulary check, not a second implementation of
    all native value validation. The native diagnosis/configuration path
    remains the authority for field ranges and benchmark-specific semantics.
    """

    if not isinstance(patch, Mapping):
        raise TypeError("action patch must be a mapping")
    normalized = str(mechanism).strip().lower()
    allowed = action_fields(normalized)
    unknown = sorted(set(patch) - allowed)
    if unknown:
        raise ValueError(
            f"{normalized} action uses fields outside the existing action "
            f"space: {unknown}"
        )
    nested = patch.get("per_category_overrides")
    if nested is not None:
        if not isinstance(nested, Mapping):
            raise TypeError("per_category_overrides must be a mapping")
        nested_allowed = allowed - {"per_category_overrides"}
        for category, values in nested.items():
            if not isinstance(values, Mapping):
                raise TypeError(
                    f"per_category_overrides[{category!r}] must be a mapping"
                )
            nested_unknown = sorted(set(values) - nested_allowed)
            if nested_unknown:
                raise ValueError(
                    f"{normalized} action uses nested fields outside the "
                    f"existing action space: {nested_unknown}"
                )
    if normalized == "memory" and "operation" in patch:
        operation = str(patch["operation"]).upper()
        if operation not in MEMORY_OPERATIONS:
            raise ValueError(f"unsupported memory operation: {operation!r}")
    if normalized == "memory" and not patch:
        raise ValueError("memory action patch cannot be empty")


def _config_dict(config: Mapping[str, Any] | RetrievalConfig) -> dict[str, Any]:
    if isinstance(config, RetrievalConfig):
        return asdict(config)
    if not isinstance(config, Mapping):
        raise TypeError("current_config must be a mapping or RetrievalConfig")
    return copy.deepcopy(dict(config))


def _merge_category_overrides(
    current: Mapping[str, Any] | None,
    incoming: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Merge native ``per_category_overrides`` without replacing siblings."""

    merged = copy.deepcopy(dict(current or {}))
    for raw_category, raw_patch in dict(incoming or {}).items():
        category = str(raw_category)
        if isinstance(raw_patch, Mapping):
            existing = merged.get(category)
            integer_key: int | None = None
            if existing is None:
                # Preserve integer-keyed configs only at the boundary; the
                # native retriever accepts both spellings, while the scoped
                # state uses strings for deterministic serialization.
                try:
                    integer_key = int(category)
                except (TypeError, ValueError):
                    integer_key = None
                if integer_key is not None:
                    existing = merged.get(integer_key, {})
            else:
                try:
                    integer_key = int(category)
                except (TypeError, ValueError):
                    integer_key = None
            values = dict(existing) if isinstance(existing, Mapping) else {}
            values.update(copy.deepcopy(dict(raw_patch)))
            merged[category] = values
            if integer_key is not None and integer_key != category:
                merged.pop(integer_key, None)
            if raw_category != category:
                merged.pop(raw_category, None)
        else:
            merged[category] = copy.deepcopy(raw_patch)
    return merged


def _split_scoped_patch(
    patch: Mapping[str, Any],
    *,
    selector: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split direct fields from a native category-override patch.

    Native diagnosis may already emit ``per_category_overrides``.  When that
    action is rebound to a category route, the selected category's fields are
    promoted to the route-local patch; otherwise we would create the invalid
    shape ``per_category_overrides[cat].per_category_overrides``.
    """

    direct = {
        key: copy.deepcopy(value)
        for key, value in patch.items()
        if key != "per_category_overrides"
    }
    nested = patch.get("per_category_overrides")
    if not isinstance(nested, Mapping):
        return direct, {}
    if selector is None:
        return direct, copy.deepcopy(dict(nested))
    selected = nested.get(selector)
    if selected is None:
        # Native configs sometimes use integer category keys.
        try:
            selected = nested.get(int(selector))
        except (TypeError, ValueError):
            selected = None
    if isinstance(selected, Mapping):
        direct.update(copy.deepcopy(dict(selected)))
    return direct, {}


@dataclass(frozen=True)
class ScopedAction:
    """A native action candidate bound to one Scaffold route and selector."""

    route: ScaffoldRoute
    candidate: ActionCandidate
    selector: str | None = None

    def __post_init__(self) -> None:
        validate_action_patch(self.route.mechanism, self.candidate.patch)
        if self.route.scope == "global":
            if self.selector not in (None, ""):
                raise ValueError("global actions cannot have a selector")
            object.__setattr__(self, "selector", None)
        else:
            selector = str(self.selector or "").strip()
            if not selector:
                raise ValueError(f"{self.route.scope} actions require a selector")
            object.__setattr__(self, "selector", selector)

    @property
    def action_id(self) -> str:
        suffix = "global" if self.selector is None else self.selector
        return f"{self.route.key}:{self.candidate.action_id}:{suffix}"

    @property
    def native_action_id(self) -> str:
        """Return the action identity before scope binding/projection."""

        return self.candidate.action_id

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ScopedAction:
        """Restore a serialized scope-bound native action."""

        if not isinstance(payload, Mapping):
            raise TypeError("scoped action payload must be a mapping")
        route_payload = payload.get("route")
        candidate_payload = payload.get("candidate")
        if not isinstance(route_payload, Mapping):
            raise TypeError("scoped action payload is missing route")
        if not isinstance(candidate_payload, Mapping):
            raise TypeError("scoped action payload is missing candidate")
        candidate = ActionCandidate(
            action_id=str(candidate_payload.get("action_id") or ""),
            source=str(candidate_payload.get("source") or ""),
            patch=copy.deepcopy(dict(candidate_payload.get("patch") or {})),
            resulting_config=copy.deepcopy(
                dict(candidate_payload.get("resulting_config") or {})
            ),
            native_rank=int(candidate_payload.get("native_rank", 0)),
            native_score=float(candidate_payload.get("native_score", 0.0)),
            expected_lift_pp=float(candidate_payload.get("expected_lift_pp", 0.0)),
            atomic=bool(candidate_payload.get("atomic", False)),
            provenance=str(candidate_payload.get("provenance") or ""),
        )
        return cls(
            route=ScaffoldRoute.from_dict(route_payload),
            candidate=candidate,
            selector=payload.get("selector"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "native_action_id": self.native_action_id,
            "route": self.route.to_dict(),
            "selector": self.selector,
            "candidate": self.candidate.to_dict(),
        }


@dataclass
class ScopedConfiguration:
    """Materialized native configuration plus scoped overlays.

    ``global_config`` remains a normal ``RetrievalConfig``-shaped dictionary.
    Category overlays are materialized into its native
    ``per_category_overrides`` field; query overlays are ephemeral and applied
    only by :meth:`materialize` for the selected qid.
    """

    global_config: dict[str, Any] = field(default_factory=dict)
    category_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    query_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    memory_actions: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | RetrievalConfig,
        *,
        extraction_config: ExtractionConfig | Mapping[str, Any] | None = None,
    ) -> ScopedConfiguration:
        global_config = _config_dict(config)
        if extraction_config is not None:
            if isinstance(extraction_config, ExtractionConfig):
                extraction_values = asdict(extraction_config)
            elif isinstance(extraction_config, Mapping):
                extraction_values = dict(extraction_config)
            else:
                raise TypeError(
                    "extraction_config must be an ExtractionConfig or mapping"
                )
            # Keep one serializable state object while allowing the native
            # materializers to filter fields by dataclass family.
            global_config.update(copy.deepcopy(extraction_values))
        return cls(global_config=global_config)

    def apply(self, action: ScopedAction) -> ScopedConfiguration:
        """Apply an action to a copy of this state at its declared scope."""

        updated = copy.deepcopy(self)
        route = action.route
        patch = copy.deepcopy(action.candidate.patch)
        if route.mechanism == "memory":
            record = {
                "route": route.key,
                "scope": route.scope,
                "selector": action.selector,
                **patch,
            }
            updated.memory_actions.append(record)
            return updated

        if route.scope == "global":
            direct, nested = _split_scoped_patch(patch, selector=None)
            updated.global_config.update(direct)
            if nested:
                updated.global_config["per_category_overrides"] = (
                    _merge_category_overrides(
                        updated.global_config.get("per_category_overrides"),
                        nested,
                    )
                )
        elif route.scope == "category":
            category = str(action.selector)
            direct, _ = _split_scoped_patch(patch, selector=category)
            updated.category_overrides.setdefault(category, {}).update(direct)
        elif route.scope == "query":
            query = str(action.selector)
            # Query overlays are allowed to carry a category map because a
            # query-level action may be materialized before its category is
            # known. Direct fields remain ephemeral.
            direct, nested = _split_scoped_patch(patch, selector=None)
            query_patch = updated.query_overrides.setdefault(query, {})
            query_patch.update(direct)
            if nested:
                query_patch["per_category_overrides"] = _merge_category_overrides(
                    query_patch.get("per_category_overrides"), nested,
                )
        else:  # ScaffoldRoute validates this, but keep the invariant explicit.
            raise ValueError(f"unsupported scope: {route.scope}")
        return updated

    def materialize(
        self,
        *,
        category: str | int | None = None,
        qid: str | None = None,
    ) -> dict[str, Any]:
        """Return the native config visible to one category/query."""

        config = copy.deepcopy(self.global_config)
        category_key = None if category is None else str(category)
        if category_key is not None:
            native_overrides = copy.deepcopy(
                config.get("per_category_overrides") or {}
            )
            scoped = self.category_overrides.get(category_key)
            if scoped:
                native_overrides = _merge_category_overrides(
                    native_overrides,
                    {category_key: scoped},
                )
            if "per_category_overrides" in config or scoped:
                config["per_category_overrides"] = native_overrides

        if qid is not None:
            query_patch = self.query_overrides.get(str(qid))
            if query_patch:
                nested = query_patch.get("per_category_overrides")
                direct = {
                    key: value
                    for key, value in query_patch.items()
                    if key != "per_category_overrides"
                }
                config.update(copy.deepcopy(direct))
                if nested:
                    config["per_category_overrides"] = _merge_category_overrides(
                        config.get("per_category_overrides"), nested,
                    )
        return config

    def materialize_retrieval_config(
        self,
        *,
        category: str | int | None = None,
        qid: str | None = None,
    ) -> RetrievalConfig:
        """Return the effective native :class:`RetrievalConfig`.

        The scoped adapter deliberately returns the same dataclass consumed by
        ``retrieve_multiview``. When a category is supplied, its override is
        already folded into the top-level fields, so the selected category is
        removed from the residual override map to avoid applying it twice.
        Unknown bookkeeping keys are ignored rather than leaking into the
        native constructor.
        """

        payload = self.materialize(category=category, qid=qid)
        if category is not None:
            residual = dict(payload.get("per_category_overrides") or {})
            selected = residual.pop(str(category), None)
            try:
                integer_key = int(str(category))
                if selected is None:
                    selected = residual.get(integer_key)
                residual.pop(integer_key, None)
            except (TypeError, ValueError):
                pass
            if isinstance(selected, Mapping):
                # Fold the selected category's native fields into the
                # effective config. This mirrors ``retrieve_multiview`` but
                # returns a query-ready snapshot rather than a config that
                # still needs a second category lookup.
                payload.update(copy.deepcopy(dict(selected)))
            payload["per_category_overrides"] = residual
        fields = RetrievalConfig.__dataclass_fields__
        native = {
            key: copy.deepcopy(value)
            for key, value in payload.items()
            if key in fields
        }
        return RetrievalConfig(**native)

    def materialize_extraction_config(
        self,
        *,
        category: str | int | None = None,
        qid: str | None = None,
    ) -> ExtractionConfig:
        """Return an effective ``ExtractionConfig`` from scoped memory fields."""

        fields = ExtractionConfig.__dataclass_fields__
        payload = {
            key: copy.deepcopy(value)
            for key, value in self.global_config.items()
            if key in fields
        }
        category_key = None if category is None else str(category)
        qid_key = None if qid is None else str(qid)
        # Apply scopes in semantic precedence order, independent of the order
        # in which proposals happened to be committed. A query-local action
        # must win over a category action, which must win over a global one.
        for wanted_scope in ("global", "category", "query"):
            for row in self.memory_actions:
                scope = row.get("scope")
                selector = (
                    None if row.get("selector") is None else str(row["selector"])
                )
                if scope != wanted_scope:
                    continue
                if scope == "category" and selector != category_key:
                    continue
                if scope == "query" and selector != qid_key:
                    continue
                for key, value in row.items():
                    if key in fields:
                        payload[key] = copy.deepcopy(value)
        return ExtractionConfig(**payload)

    def memory_actions_for(
        self,
        *,
        scope: str | None = None,
        selector: str | None = None,
    ) -> list[dict[str, Any]]:
        rows = self.memory_actions
        if scope is not None:
            rows = [row for row in rows if row.get("scope") == scope]
        if selector is not None:
            rows = [row for row in rows if row.get("selector") == selector]
        return copy.deepcopy(rows)

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_config": copy.deepcopy(self.global_config),
            "category_overrides": copy.deepcopy(self.category_overrides),
            "query_overrides": copy.deepcopy(self.query_overrides),
            "memory_actions": copy.deepcopy(self.memory_actions),
        }


class ExistingActionSpace:
    """Registry that projects native candidates onto scoped route families.

    Native ``ActionCandidate`` instances may bundle several config fields. A
    projection keeps only the fields belonging to the requested mechanism,
    preserving the native action id/source/provenance while making it usable
    at global, category, or query scope.
    """

    def __init__(self, *, current_config: Mapping[str, Any] | RetrievalConfig):
        self.current_config = _config_dict(current_config)
        self._candidates: dict[str, list[ActionCandidate]] = {
            mechanism: [] for mechanism in sorted(VALID_MECHANISMS)
        }

    @property
    def mechanisms(self) -> tuple[str, ...]:
        return tuple(sorted(self._candidates))

    def register(self, mechanism: str, candidate: ActionCandidate) -> ActionCandidate:
        normalized = str(mechanism).strip().lower()
        validate_action_patch(normalized, candidate.patch)
        if any(
            item.action_id == candidate.action_id
            for item in self._candidates[normalized]
        ):
            raise ValueError(
                f"duplicate native action id for {normalized}: {candidate.action_id}"
            )
        self._candidates[normalized].append(candidate)
        return candidate

    def candidates(self, mechanism: str) -> tuple[ActionCandidate, ...]:
        normalized = str(mechanism).strip().lower()
        action_fields(normalized)  # validate mechanism even when empty
        return tuple(self._candidates[normalized])

    def project(self, candidate: ActionCandidate, *, mechanism: str) -> ActionCandidate:
        """Reuse a native candidate while selecting one mechanism family."""

        normalized = str(mechanism).strip().lower()
        allowed = action_fields(normalized)
        patch: dict[str, Any] = {}
        for key, value in candidate.patch.items():
            if key != "per_category_overrides":
                if key in allowed:
                    patch[key] = copy.deepcopy(value)
                continue
            if key not in allowed or not isinstance(value, Mapping):
                continue
            nested: dict[str, dict[str, Any]] = {}
            nested_allowed = allowed - {"per_category_overrides"}
            for category, values in value.items():
                if not isinstance(values, Mapping):
                    continue
                filtered = {
                    field_name: copy.deepcopy(field_value)
                    for field_name, field_value in values.items()
                    if field_name in nested_allowed
                }
                if filtered:
                    nested[str(category)] = filtered
            if nested:
                patch[key] = nested
        if not patch:
            raise ValueError(
                f"native action {candidate.action_id!r} has no {normalized} fields"
            )
        resulting = copy.deepcopy(self.current_config)
        if normalized in {"retrieval", "harness"}:
            resulting.update(patch)
        return ActionCandidate(
            # Action identity belongs to the native action space. The route
            # and selector are added by ``ScopedAction.action_id``; appending
            # a mechanism suffix here would make the same native action look
            # like a newly invented action whenever its scope changes.
            action_id=candidate.action_id,
            source=candidate.source,
            patch=patch,
            resulting_config=resulting,
            native_rank=candidate.native_rank,
            native_score=candidate.native_score,
            expected_lift_pp=candidate.expected_lift_pp,
            atomic=candidate.atomic,
            provenance=candidate.provenance,
        )

    def register_projected(
        self,
        candidate: ActionCandidate,
        *,
        mechanism: str,
    ) -> ActionCandidate:
        return self.register(mechanism, self.project(candidate, mechanism=mechanism))

    def bind(
        self,
        route: ScaffoldRoute,
        candidate: ActionCandidate,
        *,
        selector: str | None = None,
    ) -> ScopedAction:
        return ScopedAction(route=route, candidate=candidate, selector=selector)

    def bind_native(
        self,
        route: ScaffoldRoute,
        candidate: ActionCandidate,
        *,
        selector: str | None = None,
    ) -> ScopedAction:
        """Project one native candidate and bind it in a single operation.

        This is the convenience path for callers holding the exact candidate
        returned by ``NativeCandidateAdapter``. ``bind`` remains strict and
        accepts an already projected candidate, which makes accidental
        cross-mechanism fields visible during validation.
        """

        return self.bind(
            route,
            self.project(candidate, mechanism=route.mechanism),
            selector=selector,
        )

    @classmethod
    def from_native_candidates(
        cls,
        candidates: Sequence[ActionCandidate],
        *,
        current_config: Mapping[str, Any] | RetrievalConfig,
    ) -> ExistingActionSpace:
        space = cls(current_config=current_config)
        for candidate in candidates:
            for mechanism in ("retrieval", "harness", "memory"):
                try:
                    space.register_projected(candidate, mechanism=mechanism)
                except ValueError:
                    # Native candidates usually contain config fields; memory
                    # candidates are registered explicitly with the helper
                    # below.
                    continue
        return space

    @classmethod
    def from_diagnosis(
        cls,
        *,
        report: DiagnosisReport,
        current_config: Mapping[str, Any] | RetrievalConfig,
        extraction_config: ExtractionConfig | Mapping[str, Any] | None = None,
        attempt_history: list[dict[str, Any]] | None = None,
        benchmark: str = "locomo",
        max_changes: int | None = None,
        diagnostics: MemoryDiagnostics | None = None,
    ) -> ExistingActionSpace:
        """Build the space from the existing native diagnosis/cookbook path."""

        current = _config_dict(current_config)
        native = NativeCandidateAdapter(diagnostics or MemoryDiagnostics()).build(
            report=report,
            current_config=current,
            attempt_history=attempt_history or [],
            benchmark=benchmark,
            max_changes=max_changes,
        )
        space = cls.from_native_candidates(native, current_config=current)

        # The native diagnosis schema calls this field
        # ``extraction_suggestions`` in the prompt, while the typed report
        # stores it as ``extraction_improvements`` for historical reasons.
        # Preserve those existing suggestions as memory-mechanism actions
        # instead of silently dropping them when constructing a Scaffold
        # action space.
        raw_extraction = getattr(report, "extraction_improvements", None)
        extraction_patch: dict[str, Any] = {}
        if isinstance(raw_extraction, Mapping):
            extraction_patch = {
                key: copy.deepcopy(value)
                for key, value in raw_extraction.items()
                if key in EXTRACTION_FIELDS
            }
        elif isinstance(raw_extraction, Sequence) and not isinstance(
            raw_extraction, (str, bytes)
        ):
            for item in raw_extraction:
                if isinstance(item, Mapping):
                    extraction_patch.update({
                        key: copy.deepcopy(value)
                        for key, value in item.items()
                        if key in EXTRACTION_FIELDS
                    })
        if extraction_patch:
            if extraction_config is None:
                extraction_base = asdict(ExtractionConfig())
            elif isinstance(extraction_config, ExtractionConfig):
                extraction_base = asdict(extraction_config)
            elif isinstance(extraction_config, Mapping):
                extraction_base = {
                    key: copy.deepcopy(value)
                    for key, value in extraction_config.items()
                    if key in EXTRACTION_FIELDS
                }
            else:
                raise TypeError(
                    "extraction_config must be an ExtractionConfig or mapping"
                )
            patch = {
                key: value
                for key, value in extraction_patch.items()
                if extraction_base.get(key) != value
            }
            if patch:
                resulting = copy.deepcopy(extraction_base)
                resulting.update(copy.deepcopy(patch))
                space.register(
                    "memory",
                    ActionCandidate(
                        action_id="action:extraction_patch:v1",
                        source="native_extraction_diagnosis",
                        patch=patch,
                        resulting_config=resulting,
                        native_rank=len(space.candidates("memory")),
                        native_score=0.0,
                        provenance="MemoryDiagnostics.extraction_improvements",
                    ),
                )
        return space


def memory_action_candidate(
    action_id: str,
    *,
    operation: str,
    payload: Mapping[str, Any] | None = None,
    source: str = "native_memory",
    expected_lift_pp: float = 0.0,
    provenance: str = "MemoryLedger.MEMORY_OPERATIONS",
) -> ActionCandidate:
    """Create an ``ActionCandidate`` using the existing ledger vocabulary."""

    normalized = str(operation).upper()
    if normalized not in MEMORY_OPERATIONS:
        raise ValueError(f"unsupported memory operation: {normalized!r}")
    patch = {"operation": normalized, **copy.deepcopy(dict(payload or {}))}
    validate_action_patch("memory", patch)
    return ActionCandidate(
        action_id=str(action_id),
        source=source,
        patch=patch,
        resulting_config={},
        native_rank=0,
        native_score=0.0,
        expected_lift_pp=float(expected_lift_pp),
        atomic=True,
        provenance=provenance,
    )


__all__ = [
    "CONFIG_FIELDS",
    "EXTRACTION_FIELDS",
    "HARNESS_ACTION_FIELDS",
    "MEMORY_ACTION_FIELDS",
    "MEMORY_CONTROL_FIELDS",
    "RETRIEVAL_ACTION_FIELDS",
    "ExistingActionSpace",
    "ScopedAction",
    "ScopedConfiguration",
    "action_fields",
    "memory_action_candidate",
    "validate_action_patch",
]
