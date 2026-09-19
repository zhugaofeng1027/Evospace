"""Protocol and reference runner for autonomous Scaffold evolution.

The production EvolveMem path historically evolves *configurations* inside a
fixed set of intervention routes.  This module adds the missing experimental
abstraction: a Scaffold is a set of ``(scope, mechanism)`` routes and a route
can be proposed, initialized, applied tentatively, validated, rolled back, or
promoted.  The implementation is deliberately provider-free.  A real
benchmark evaluator can be supplied as a callback, while the bundled runner
uses a frozen score table for causal protocol tests and smoke experiments.

The module is intentionally independent of the existing cluster runtime.  The
cluster runtime learns *which query cluster* benefits from an already-available
action; this registry learns whether a new intervention route may enter the
action space at all.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

SCHEMA_VERSION = 1
VALID_SCOPES = frozenset({"global", "category", "query"})
VALID_MECHANISMS = frozenset({"retrieval", "harness", "memory"})
STRATEGIES = ("fixed_em", "fixed_ours", "dynamic", "random")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _canonical(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _finite(value: Any, *, field_name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    return result


def normalize_route_key(value: Any) -> str:
    """Normalize ``global:retrieval`` and ``global/retrieval`` spellings."""

    text = str(value or "").strip().lower().replace("/", ":")
    parts = text.split(":")
    if len(parts) != 2 or parts[0] not in VALID_SCOPES or parts[1] not in VALID_MECHANISMS:
        raise ValueError(
            f"invalid route key {value!r}; expected <scope>:<mechanism> "
            f"with scopes={sorted(VALID_SCOPES)} and mechanisms={sorted(VALID_MECHANISMS)}"
        )
    return f"{parts[0]}:{parts[1]}"


@dataclass(frozen=True)
class ScaffoldRoute:
    """One admissible intervention route ``(scope, mechanism)``.

    ``metadata`` is intentionally descriptive (for example an eligibility
    predicate or a proposal priority); the core Scaffold identity is only the
    scope/mechanism pair.
    """

    scope: str
    mechanism: str
    route_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    provenance: str = "manual"

    def __post_init__(self) -> None:
        scope = str(self.scope).strip().lower()
        mechanism = str(self.mechanism).strip().lower()
        if scope not in VALID_SCOPES:
            raise ValueError(f"unsupported Scaffold scope: {scope!r}")
        if mechanism not in VALID_MECHANISMS:
            raise ValueError(f"unsupported Scaffold mechanism: {mechanism!r}")
        route_id = str(self.route_id or f"{scope}:{mechanism}").strip()
        if not route_id:
            raise ValueError("route_id cannot be empty")
        object.__setattr__(self, "scope", scope)
        object.__setattr__(self, "mechanism", mechanism)
        object.__setattr__(self, "route_id", route_id)
        object.__setattr__(self, "metadata", copy.deepcopy(dict(self.metadata or {})))
        object.__setattr__(self, "provenance", str(self.provenance or "manual"))

    @property
    def key(self) -> str:
        return f"{self.scope}:{self.mechanism}"

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ScaffoldRoute:
        if "route_key" in payload and not payload.get("scope"):
            scope, mechanism = normalize_route_key(payload["route_key"]).split(":")
        else:
            scope = str(payload.get("scope") or "")
            mechanism = str(payload.get("mechanism") or "")
        return cls(
            scope=scope,
            mechanism=mechanism,
            route_id=str(payload.get("route_id") or ""),
            metadata=dict(payload.get("metadata") or {}),
            provenance=str(payload.get("provenance") or "manual"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_key": self.key,
            "scope": self.scope,
            "mechanism": self.mechanism,
            "route_id": self.route_id,
            "metadata": copy.deepcopy(self.metadata),
            "provenance": self.provenance,
        }


# The two fixed baselines used by the scaffold-expansion causal experiment.
EVOLVE_MEM_ROUTES = (
    ScaffoldRoute("global", "retrieval", provenance="evolvemem"),
    ScaffoldRoute("category", "harness", provenance="evolvemem"),
)

OURS_ROUTES = EVOLVE_MEM_ROUTES + (
    ScaffoldRoute("query", "memory", provenance="manual_ours"),
)

# A bounded candidate registry makes the first experiment auditable.  The
# proposal mechanism may reject candidates; it may not invent an untyped route
# outside this registry.  T4/T5 are retained as explicit negative candidates.
DEFAULT_CANDIDATE_ROUTES = (
    ScaffoldRoute(
        "query",
        "memory",
        metadata={"proposal_priority": 4.0},
        provenance="positive_control_E3b",
    ),
    ScaffoldRoute(
        "query",
        "retrieval",
        metadata={"proposal_priority": 2.0},
        provenance="T5_existing_memory_pinning",
    ),
    ScaffoldRoute(
        "query",
        "harness",
        metadata={"proposal_priority": 1.0},
        provenance="T4_answer_side",
    ),
    ScaffoldRoute(
        "category",
        "retrieval",
        metadata={"proposal_priority": 1.0},
        provenance="bounded_candidate",
    ),
)

# Two optional registry controls used by the safety/ablation matrix.  The
# diagonal is the currently hand-designed route family; the full space lets a
# bounded experiment ask whether the proposal policy is sensitive to the
# candidate registry rather than to the promotion gate.
DIAGONAL_ROUTES = (
    ScaffoldRoute("global", "retrieval", provenance="diagonal_registry"),
    ScaffoldRoute("category", "harness", provenance="diagonal_registry"),
    ScaffoldRoute("query", "memory", provenance="diagonal_registry"),
)

FULL_ROUTE_SPACE = tuple(
    ScaffoldRoute(scope, mechanism, provenance="full_candidate_registry")
    for scope in sorted(VALID_SCOPES)
    for mechanism in sorted(VALID_MECHANISMS)
)


def candidate_registry(name: str = "bounded") -> tuple[ScaffoldRoute, ...]:
    """Return a named, versioned candidate registry for ablation runs."""

    normalized = str(name).strip().lower()
    if normalized == "bounded":
        return DEFAULT_CANDIDATE_ROUTES
    if normalized == "diagonal":
        return DIAGONAL_ROUTES
    if normalized == "full":
        return FULL_ROUTE_SPACE
    raise ValueError("candidate registry must be one of: bounded, diagonal, full")


@dataclass(frozen=True)
class ScaffoldVersion:
    version: int
    routes: tuple[ScaffoldRoute, ...]
    parent_version: int | None
    reason: str
    created_at: str
    diff: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        keys = [route.key for route in self.routes]
        if len(keys) != len(set(keys)):
            raise ValueError("a ScaffoldVersion cannot contain duplicate routes")

    @property
    def diff_hash(self) -> str:
        return _sha256(self.diff)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ScaffoldVersion:
        parent = payload.get("parent_version")
        return cls(
            version=int(payload["version"]),
            routes=tuple(
                ScaffoldRoute.from_dict(route)
                for route in (payload.get("routes") or [])
            ),
            parent_version=None if parent is None else int(parent),
            reason=str(payload.get("reason") or ""),
            created_at=str(payload.get("created_at") or ""),
            diff=dict(payload.get("diff") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "routes": [route.to_dict() for route in self.routes],
            "parent_version": self.parent_version,
            "reason": self.reason,
            "created_at": self.created_at,
            "diff": copy.deepcopy(self.diff),
            "diff_hash": self.diff_hash,
        }


@dataclass(frozen=True)
class RouteProposal:
    proposal_id: str
    route: ScaffoldRoute
    base_version: int
    proposer: str
    rationale: str = ""
    evidence_ids: tuple[str, ...] = ()
    expected_gain: float | None = None
    cost_estimate: float = 0.0
    # Serialized scope-bound native action.  Kept as a mapping here to avoid
    # a module cycle: ``scaffold_actions`` imports ``ScaffoldRoute``.  The
    # payload is normally produced by ``ScopedAction.to_dict`` and is only
    # lineage/execution metadata; route identity remains ``proposal.route``.
    action: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RouteProposal:
        expected_gain = payload.get("expected_gain")
        return cls(
            proposal_id=str(payload.get("proposal_id") or ""),
            route=ScaffoldRoute.from_dict(dict(payload.get("route") or {})),
            base_version=int(payload.get("base_version", 0)),
            proposer=str(payload.get("proposer") or ""),
            rationale=str(payload.get("rationale") or ""),
            evidence_ids=tuple(str(item) for item in (payload.get("evidence_ids") or [])),
            expected_gain=None if expected_gain is None else _finite(expected_gain, field_name="expected_gain"),
            cost_estimate=_finite(payload.get("cost_estimate", 0.0), field_name="cost_estimate"),
            action=(
                copy.deepcopy(dict(payload["action"]))
                if isinstance(payload.get("action"), Mapping)
                else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "proposal_id": self.proposal_id,
            "route": self.route.to_dict(),
            "base_version": self.base_version,
            "proposer": self.proposer,
            "rationale": self.rationale,
            "evidence_ids": list(self.evidence_ids),
            "expected_gain": self.expected_gain,
            "cost_estimate": self.cost_estimate,
        }
        if self.action is not None:
            payload["action"] = copy.deepcopy(self.action)
        return payload


@dataclass(frozen=True)
class PromotionDecision:
    proposal_id: str
    accepted: bool
    mean_gain: float
    harm_rate: float
    support: int
    total_validation: int
    mean_cost: float
    reason: str
    threshold: float
    max_harm_rate: float

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PromotionDecision:
        return cls(
            proposal_id=str(payload.get("proposal_id") or ""),
            accepted=bool(payload.get("accepted", False)),
            mean_gain=_finite(payload.get("mean_gain", 0.0), field_name="mean_gain"),
            harm_rate=_finite(payload.get("harm_rate", 0.0), field_name="harm_rate"),
            support=int(payload.get("support", 0)),
            total_validation=int(payload.get("total_validation", 0)),
            mean_cost=_finite(payload.get("mean_cost", 0.0), field_name="mean_cost"),
            reason=str(payload.get("reason") or ""),
            threshold=_finite(payload.get("threshold", 0.0), field_name="threshold"),
            max_harm_rate=_finite(payload.get("max_harm_rate", 0.0), field_name="max_harm_rate"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "accepted": self.accepted,
            "mean_gain": self.mean_gain,
            "harm_rate": self.harm_rate,
            "support": self.support,
            "total_validation": self.total_validation,
            "mean_cost": self.mean_cost,
            "reason": self.reason,
            "threshold": self.threshold,
            "max_harm_rate": self.max_harm_rate,
        }


class ScaffoldRegistry:
    """Transactional route registry with an auditable event log.

    A route is not part of the active Scaffold until ``promote`` succeeds.
    ``apply`` only creates a tentative version; a failed validation therefore
    cannot leak into later routing decisions.
    """

    def __init__(
        self,
        initial_routes: Iterable[ScaffoldRoute],
        *,
        run_id: str = "",
        clock: Callable[[], str] | None = None,
    ) -> None:
        self.run_id = str(run_id)
        self._clock = clock or _now_iso
        routes = self._unique_routes(initial_routes)
        self._current = ScaffoldVersion(
            version=0,
            routes=routes,
            parent_version=None,
            reason="initial",
            created_at=self._clock(),
            diff={"added": [route.key for route in routes], "removed": []},
        )
        self._proposals: dict[str, dict[str, Any]] = {}
        self._events: list[dict[str, Any]] = []
        self._event_index = 0

    @staticmethod
    def _unique_routes(routes: Iterable[ScaffoldRoute]) -> tuple[ScaffoldRoute, ...]:
        result: dict[str, ScaffoldRoute] = {}
        for route in routes:
            if not isinstance(route, ScaffoldRoute):
                route = ScaffoldRoute.from_dict(route)  # type: ignore[arg-type]
            if route.key in result:
                raise ValueError(f"duplicate Scaffold route: {route.key}")
            result[route.key] = route
        if not result:
            raise ValueError("initial Scaffold must contain at least one route")
        return tuple(result[key] for key in sorted(result))

    @property
    def current(self) -> ScaffoldVersion:
        return self._current

    @property
    def routes(self) -> tuple[ScaffoldRoute, ...]:
        return self._current.routes

    @property
    def events(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._events)

    @property
    def proposals(self) -> dict[str, dict[str, Any]]:
        return copy.deepcopy(self._proposals)

    def has_route(self, route_or_key: ScaffoldRoute | str) -> bool:
        key = route_or_key.key if isinstance(route_or_key, ScaffoldRoute) else normalize_route_key(route_or_key)
        return key in {route.key for route in self.routes}

    def _emit(self, event: str, *, proposal_id: str | None = None, payload: Mapping[str, Any] | None = None) -> None:
        self._event_index += 1
        row = {
            "schema_version": SCHEMA_VERSION,
            "event_index": self._event_index,
            "event": event,
            "run_id": self.run_id,
            "timestamp": self._clock(),
            "scaffold_version": self.current.version,
        }
        if proposal_id is not None:
            row["proposal_id"] = proposal_id
        if payload:
            row["payload"] = copy.deepcopy(dict(payload))
        self._events.append(row)

    def _proposal_record(self, proposal_id: str) -> dict[str, Any]:
        try:
            return self._proposals[proposal_id]
        except KeyError as exc:
            raise KeyError(f"unknown Scaffold proposal: {proposal_id}") from exc

    def propose(
        self,
        route: ScaffoldRoute,
        *,
        proposer: str,
        rationale: str = "",
        evidence_ids: Iterable[str] = (),
        expected_gain: float | None = None,
        cost_estimate: float = 0.0,
        proposal_id: str | None = None,
        action: Any | None = None,
    ) -> RouteProposal:
        if self.has_route(route):
            raise ValueError(f"route already active: {route.key}")
        for record in self._proposals.values():
            proposal = record["proposal"]
            if proposal.route.key == route.key and record["status"] not in {"rejected", "rolled_back"}:
                raise ValueError(f"route already has a pending proposal: {route.key}")
        if expected_gain is not None:
            expected_gain = _finite(expected_gain, field_name="expected_gain")
        cost_estimate = _finite(cost_estimate, field_name="cost_estimate")
        if cost_estimate < 0:
            raise ValueError("cost_estimate must be non-negative")
        if proposal_id is None:
            stem = {
                "route": route.to_dict(),
                "base_version": self.current.version,
                "proposer": proposer,
                "ordinal": len(self._proposals),
            }
            proposal_id = f"proposal-{_sha256(stem)[:16]}"
        if proposal_id in self._proposals:
            raise ValueError(f"duplicate proposal_id: {proposal_id}")

        action_payload: dict[str, Any] | None = None
        if action is not None:
            if hasattr(action, "to_dict"):
                action_payload = copy.deepcopy(dict(action.to_dict()))
            elif isinstance(action, Mapping):
                action_payload = copy.deepcopy(dict(action))
            else:
                raise TypeError("action must be a mapping or expose to_dict()")
            raw_route = action_payload.get("route")
            if isinstance(raw_route, Mapping):
                bound_route = ScaffoldRoute.from_dict(raw_route)
                if bound_route.key != route.key:
                    raise ValueError(
                        "proposal route does not match the bound native action: "
                        f"{route.key!r} != {bound_route.key!r}"
                    )
            else:
                raise ValueError("bound native action is missing its route payload")
        proposal = RouteProposal(
            proposal_id=str(proposal_id),
            route=route,
            base_version=self.current.version,
            proposer=str(proposer),
            rationale=str(rationale),
            evidence_ids=tuple(str(item) for item in evidence_ids),
            expected_gain=expected_gain,
            cost_estimate=cost_estimate,
            action=action_payload,
        )
        self._proposals[proposal.proposal_id] = {
            "proposal": proposal,
            "status": "proposed",
            "tentative_version": None,
            "decision": None,
        }
        self._emit("propose", proposal_id=proposal.proposal_id, payload=proposal.to_dict())
        return proposal

    def propose_action(
        self,
        action: Any,
        *,
        proposer: str,
        rationale: str = "",
        evidence_ids: Iterable[str] = (),
        expected_gain: float | None = None,
        cost_estimate: float = 0.0,
        proposal_id: str | None = None,
    ) -> RouteProposal:
        """Propose a scope-bound native action and retain its lineage.

        ``action`` is intentionally duck-typed so this registry remains
        independent of the native candidate module.  In normal use it is a
        ``ScopedAction`` from :mod:`scaffold_actions`.
        """

        if not hasattr(action, "route"):
            raise TypeError("scope-bound action must expose a route")
        return self.propose(
            action.route,
            proposer=proposer,
            rationale=rationale,
            evidence_ids=evidence_ids,
            expected_gain=expected_gain,
            cost_estimate=cost_estimate,
            proposal_id=proposal_id,
            action=action,
        )

    def initialize(self, proposal_id: str, *, initializer: str = "default", payload: Mapping[str, Any] | None = None) -> None:
        record = self._proposal_record(proposal_id)
        if record["status"] != "proposed":
            raise ValueError(f"proposal {proposal_id} cannot initialize from {record['status']}")
        record["status"] = "initialized"
        record["initialization"] = {"initializer": initializer, **dict(payload or {})}
        self._emit("initialize", proposal_id=proposal_id, payload=record["initialization"])

    def apply(self, proposal_id: str) -> ScaffoldVersion:
        record = self._proposal_record(proposal_id)
        if record["status"] != "initialized":
            raise ValueError(f"proposal {proposal_id} cannot apply from {record['status']}")
        proposal: RouteProposal = record["proposal"]
        if proposal.base_version != self.current.version:
            raise RuntimeError(
                f"stale proposal {proposal_id}: base={proposal.base_version}, "
                f"current={self.current.version}"
            )
        tentative = ScaffoldVersion(
            version=self.current.version + 1,
            routes=self._unique_routes((*self.current.routes, proposal.route)),
            parent_version=self.current.version,
            reason=f"tentative:{proposal_id}",
            created_at=self._clock(),
            diff={
                "added": [proposal.route.key],
                "removed": [],
                "proposal_id": proposal_id,
            },
        )
        record["status"] = "applied"
        record["tentative_version"] = tentative
        self._emit(
            "apply",
            proposal_id=proposal_id,
            payload={"tentative_version": tentative.to_dict(), "diff": tentative.diff},
        )
        return tentative

    def accept(self, proposal_id: str, decision: PromotionDecision) -> None:
        record = self._proposal_record(proposal_id)
        if record["status"] != "applied":
            raise ValueError(f"proposal {proposal_id} cannot accept from {record['status']}")
        if decision.proposal_id != proposal_id:
            raise ValueError("decision proposal_id does not match")
        record["decision"] = decision
        record["status"] = "accepted" if decision.accepted else "rejected"
        self._emit("accept" if decision.accepted else "reject", proposal_id=proposal_id, payload=decision.to_dict())
        if not decision.accepted:
            # Rejection is a terminal rollback of the tentative version.  Keep
            # the status ``rejected`` so analyses can distinguish it from an
            # operator-initiated rollback.
            self._emit(
                "rollback",
                proposal_id=proposal_id,
                payload={"reason": decision.reason, "preserved_version": self.current.version},
            )

    def rollback(self, proposal_id: str, *, reason: str) -> None:
        record = self._proposal_record(proposal_id)
        if record["status"] not in {"applied", "accepted"}:
            raise ValueError(f"proposal {proposal_id} cannot rollback from {record['status']}")
        record["status"] = "rolled_back"
        self._emit(
            "rollback",
            proposal_id=proposal_id,
            payload={"reason": str(reason), "preserved_version": self.current.version},
        )

    def promote(self, proposal_id: str) -> ScaffoldVersion:
        record = self._proposal_record(proposal_id)
        if record["status"] != "accepted":
            raise ValueError(f"proposal {proposal_id} cannot promote from {record['status']}")
        proposal: RouteProposal = record["proposal"]
        tentative: ScaffoldVersion = record["tentative_version"]
        if tentative is None or tentative.parent_version != self.current.version:
            raise RuntimeError(f"proposal {proposal_id} has no current tentative version")
        self._current = ScaffoldVersion(
            version=self.current.version + 1,
            routes=tentative.routes,
            parent_version=self.current.version,
            reason=f"promote:{proposal_id}",
            created_at=self._clock(),
            diff=copy.deepcopy(tentative.diff),
        )
        record["status"] = "promoted"
        self._emit(
            "promote",
            proposal_id=proposal_id,
            payload={"route": proposal.route.to_dict(), "new_version": self.current.to_dict()},
        )
        return self.current

    def proposal_status(self, proposal_id: str) -> str:
        return str(self._proposal_record(proposal_id)["status"])

    def to_dict(self) -> dict[str, Any]:
        proposals: dict[str, Any] = {}
        for proposal_id, record in sorted(self._proposals.items()):
            proposal: RouteProposal = record["proposal"]
            proposals[proposal_id] = {
                "proposal": proposal.to_dict(),
                "status": record["status"],
                "initialization": copy.deepcopy(record.get("initialization")),
                "tentative_version": (
                    record["tentative_version"].to_dict()
                    if record.get("tentative_version") is not None
                    else None
                ),
                "decision": (
                    record["decision"].to_dict()
                    if record.get("decision") is not None
                    else None
                ),
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "current": self.current.to_dict(),
            "proposals": proposals,
            "events": self.events,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ScaffoldRegistry:
        """Restore a registry checkpoint written by :meth:`write_json`.

        Restoring keeps proposal statuses and the complete event log intact so
        a resumed run cannot silently re-propose a rejected route.  The clock
        is intentionally reset to the current process clock; historical event
        timestamps remain unchanged and only newly emitted events use it.
        """

        if int(payload.get("schema_version", 0)) != SCHEMA_VERSION:
            raise ValueError("unsupported Scaffold registry schema")
        current_payload = payload.get("current")
        if not isinstance(current_payload, Mapping):
            raise TypeError("Scaffold registry checkpoint is missing current version")
        current = ScaffoldVersion.from_dict(current_payload)
        registry = cls(
            current.routes,
            run_id=str(payload.get("run_id") or ""),
        )
        registry._current = current

        raw_proposals = payload.get("proposals") or {}
        if not isinstance(raw_proposals, Mapping):
            raise TypeError("Scaffold registry proposals must be an object")
        registry._proposals = {}
        for raw_id, raw_record in raw_proposals.items():
            if not isinstance(raw_record, Mapping):
                raise TypeError(f"invalid proposal record for {raw_id}")
            proposal_payload = raw_record.get("proposal")
            if not isinstance(proposal_payload, Mapping):
                raise TypeError(f"proposal {raw_id} is missing proposal payload")
            proposal = RouteProposal.from_dict(proposal_payload)
            proposal_id = str(raw_id)
            if proposal.proposal_id != proposal_id:
                raise ValueError(f"proposal key mismatch for {proposal_id}")
            tentative_payload = raw_record.get("tentative_version")
            decision_payload = raw_record.get("decision")
            registry._proposals[proposal_id] = {
                "proposal": proposal,
                "status": str(raw_record.get("status") or "proposed"),
                "tentative_version": (
                    ScaffoldVersion.from_dict(tentative_payload)
                    if isinstance(tentative_payload, Mapping)
                    else None
                ),
                "decision": (
                    PromotionDecision.from_dict(decision_payload)
                    if isinstance(decision_payload, Mapping)
                    else None
                ),
            }
            if raw_record.get("initialization") is not None:
                registry._proposals[proposal_id]["initialization"] = copy.deepcopy(
                    raw_record["initialization"]
                )

        raw_events = payload.get("events") or []
        if not isinstance(raw_events, list) or not all(
            isinstance(event, Mapping) for event in raw_events
        ):
            raise ValueError("Scaffold registry events must be a list of objects")
        registry._events = [copy.deepcopy(dict(event)) for event in raw_events]
        registry._event_index = max(
            (int(event.get("event_index", 0)) for event in registry._events),
            default=0,
        )
        return registry

    @classmethod
    def restore(cls, path: str | Path) -> ScaffoldRegistry:
        """Load a registry checkpoint from JSON."""

        source = Path(path)
        with source.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, Mapping):
            raise TypeError("Scaffold registry checkpoint must be a JSON object")
        return cls.from_dict(payload)

    def write_json(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)

    def write_events_jsonl(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            "".join(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n" for event in self._events)
        )


@dataclass(frozen=True)
class QueryRecord:
    """A frozen per-query outcome table used by the provider-free runner."""

    qid: str
    split: str
    category: str = ""
    failure_type: str = ""
    baseline_score: float = 0.0
    route_scores: dict[str, float] = field(default_factory=dict)
    route_costs: dict[str, float] = field(default_factory=dict)
    diagnosis: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.qid).strip():
            raise ValueError("qid cannot be empty")
        object.__setattr__(self, "qid", str(self.qid))
        object.__setattr__(self, "split", normalize_split(self.split))
        object.__setattr__(self, "category", str(self.category or ""))
        object.__setattr__(self, "failure_type", str(self.failure_type or ""))
        object.__setattr__(self, "baseline_score", _finite(self.baseline_score, field_name="baseline_score"))
        object.__setattr__(
            self,
            "route_scores",
            {normalize_route_key(key): _finite(value, field_name=f"route_scores[{key}]") for key, value in dict(self.route_scores or {}).items()},
        )
        object.__setattr__(
            self,
            "route_costs",
            {normalize_route_key(key): max(0.0, _finite(value, field_name=f"route_costs[{key}]") ) for key, value in dict(self.route_costs or {}).items()},
        )
        object.__setattr__(self, "diagnosis", copy.deepcopy(dict(self.diagnosis or {})))
        object.__setattr__(self, "metadata", copy.deepcopy(dict(self.metadata or {})))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> QueryRecord:
        route_scores = dict(payload.get("route_scores") or payload.get("scores") or {})
        route_costs = dict(payload.get("route_costs") or payload.get("costs") or {})
        return cls(
            qid=str(payload.get("qid") or payload.get("query_id") or ""),
            split=str(payload.get("split") or payload.get("partition") or ""),
            category=str(payload.get("category") or payload.get("category_id") or ""),
            failure_type=str(payload.get("failure_type") or payload.get("error_type") or ""),
            baseline_score=payload.get("baseline_score", payload.get("baseline", payload.get("score", 0.0))),
            route_scores=route_scores,
            route_costs=route_costs,
            diagnosis=dict(payload.get("diagnosis") or {}),
            metadata=dict(payload.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "qid": self.qid,
            "split": self.split,
            "category": self.category,
            "failure_type": self.failure_type,
            "baseline_score": self.baseline_score,
            "route_scores": dict(sorted(self.route_scores.items())),
            "route_costs": dict(sorted(self.route_costs.items())),
            "diagnosis": copy.deepcopy(self.diagnosis),
            "metadata": copy.deepcopy(self.metadata),
        }


def normalize_split(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    aliases = {
        "train": "evolution_train",
        "evolution": "evolution_train",
        "evolution_train": "evolution_train",
        "promotion": "promotion_validation",
        "validation": "promotion_validation",
        "promotion_validation": "promotion_validation",
        "future": "future_test",
        "test": "future_test",
        "future_test": "future_test",
    }
    if text not in aliases:
        raise ValueError(
            f"unsupported split {value!r}; use evolution_train, "
            "promotion_validation, or future_test"
        )
    return aliases[text]


class RouteScorer(Protocol):
    def __call__(self, record: QueryRecord, route: ScaffoldRoute) -> float | None:
        """Return a score for a route, or None when it is not applicable."""


def _default_score(record: QueryRecord, route: ScaffoldRoute) -> float | None:
    return record.route_scores.get(route.key)


def _default_cost(record: QueryRecord, route: ScaffoldRoute) -> float:
    return float(record.route_costs.get(route.key, route.metadata.get("default_cost", 1.0)))


def _route_allowed(route: ScaffoldRoute, record: QueryRecord) -> bool:
    metadata = route.metadata
    qids = metadata.get("query_ids")
    if qids and record.qid not in {str(item) for item in qids}:
        return False
    categories = metadata.get("categories")
    if categories and str(record.category) not in {str(item) for item in categories}:
        return False
    failures = metadata.get("failure_types")
    if failures:
        return str(record.failure_type) in {str(item) for item in failures}
    return True


class RouteRouter:
    """A leakage-safe, feature-conditional route selector.

    The router is fit only on records supplied by the caller.  It never reads
    the future record's route scores when selecting a route; those scores are
    used only after selection to measure outcome.
    """

    def __init__(self, *, shrinkage: float = 2.0) -> None:
        self.shrinkage = max(0.0, float(shrinkage))
        self._global: dict[str, tuple[float, int]] = {}
        self._features: dict[str, dict[str, tuple[float, int]]] = {}

    @staticmethod
    def _feature_keys(record: QueryRecord) -> tuple[str, ...]:
        keys: list[str] = []
        if record.failure_type:
            keys.append(f"failure:{record.failure_type}")
        if record.category:
            keys.append(f"category:{record.category}")
        return tuple(keys)

    def fit(self, records: Iterable[QueryRecord], routes: Sequence[ScaffoldRoute]) -> RouteRouter:
        route_keys = {route.key for route in routes}
        global_sum: dict[str, float] = defaultdict(float)
        global_n: Counter[str] = Counter()
        feature_sum: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        feature_n: dict[str, Counter[str]] = defaultdict(Counter)
        for record in records:
            for route_key in route_keys:
                score = record.route_scores.get(route_key)
                if score is None:
                    continue
                global_sum[route_key] += score
                global_n[route_key] += 1
                for feature in self._feature_keys(record):
                    feature_sum[feature][route_key] += score
                    feature_n[feature][route_key] += 1
        self._global = {
            key: (global_sum[key], global_n[key]) for key in sorted(global_sum)
        }
        self._features = {
            feature: {
                key: (feature_sum[feature][key], feature_n[feature][key])
                for key in sorted(feature_sum[feature])
            }
            for feature in sorted(feature_sum)
        }
        return self

    def _estimate(self, record: QueryRecord, route: ScaffoldRoute) -> float:
        key = route.key
        global_sum, global_n = self._global.get(key, (0.0, 0))
        global_mean = global_sum / global_n if global_n else record.baseline_score
        # More specific features are consulted first.  Shrink sparse estimates
        # toward the global route mean rather than letting one example dominate.
        for feature in self._feature_keys(record):
            value = self._features.get(feature, {}).get(key)
            if value is None:
                continue
            feature_sum, feature_n = value
            if feature_n <= 0:
                continue
            return (feature_sum + self.shrinkage * global_mean) / (feature_n + self.shrinkage)
        return global_mean

    def choose(self, record: QueryRecord, routes: Sequence[ScaffoldRoute]) -> ScaffoldRoute:
        eligible = [route for route in routes if _route_allowed(route, record)]
        if not eligible:
            raise ValueError(f"no eligible route for query {record.qid}")
        return max(eligible, key=lambda route: (self._estimate(record, route), route.key))


def score_record(
    record: QueryRecord,
    route: ScaffoldRoute,
    *,
    scorer: RouteScorer | None = None,
) -> float:
    value = (scorer or _default_score)(record, route)
    if value is None:
        return float(record.baseline_score)
    return _finite(value, field_name=f"score[{record.qid},{route.key}]")


def evaluate_records(
    records: Sequence[QueryRecord],
    routes: Sequence[ScaffoldRoute],
    router: RouteRouter,
    *,
    scorer: RouteScorer | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for record in records:
        route = router.choose(record, routes)
        score = score_record(record, route, scorer=scorer)
        gain = score - record.baseline_score
        rows.append({
            "qid": record.qid,
            "category": record.category,
            "failure_type": record.failure_type,
            "selected_route": route.key,
            "score": score,
            "baseline_score": record.baseline_score,
            "gain": gain,
            "harmed": gain < 0.0,
            "cost": _default_cost(record, route),
        })
    n = len(rows)
    mean_score = sum(row["score"] for row in rows) / n if n else 0.0
    baseline = sum(row["baseline_score"] for row in rows) / n if n else 0.0
    gains = [row["gain"] for row in rows]
    return {
        "n": n,
        "mean_score": mean_score,
        "baseline_mean": baseline,
        "gain": mean_score - baseline,
        "harm_rate": sum(row["harmed"] for row in rows) / n if n else 0.0,
        "total_cost": sum(row["cost"] for row in rows),
        "mean_cost": sum(row["cost"] for row in rows) / n if n else 0.0,
        "route_usage": dict(sorted(Counter(row["selected_route"] for row in rows).items())),
        "per_query": rows,
        "gain_values": gains,
    }


class ProposalPolicy(Protocol):
    def propose(
        self,
        registry: ScaffoldRegistry,
        records: Sequence[QueryRecord],
        rng: random.Random,
    ) -> ScaffoldRoute | None:
        """Return a route candidate without reading held-out outcomes."""


class FixedProposalPolicy:
    def propose(self, registry: ScaffoldRegistry, records: Sequence[QueryRecord], rng: random.Random) -> None:
        return None


class DiagnosticProposalPolicy:
    """Proposal policy driven by precomputed diagnostic signals.

    ``diagnosis.suggested_routes`` is intended to be populated by the agent's
    diagnosis step.  It is an *observable proposal signal*, not a gold score;
    validation remains independent and is what decides promotion.
    """

    def __init__(self, candidates: Sequence[ScaffoldRoute], *, min_support: int = 1) -> None:
        self.candidates = tuple(candidates)
        self.min_support = max(1, int(min_support))

    def propose(self, registry: ScaffoldRegistry, records: Sequence[QueryRecord], rng: random.Random) -> ScaffoldRoute | None:
        active = {route.key for route in registry.routes}
        rejected = {
            record["proposal"].route.key
            for record in registry.proposals.values()
            if record["status"] in {"rejected", "rolled_back"}
        }
        support: Counter[str] = Counter()
        for record in records:
            suggestions = record.diagnosis.get("suggested_routes") or record.diagnosis.get("candidate_routes") or []
            if isinstance(suggestions, str):
                suggestions = [suggestions]
            for suggestion in suggestions:
                try:
                    support[normalize_route_key(suggestion)] += 1
                except ValueError:
                    continue
        available = [route for route in self.candidates if route.key not in active and route.key not in rejected]
        available = [route for route in available if support[route.key] >= self.min_support]
        if not available:
            return None
        return min(
            available,
            key=lambda route: (
                -support[route.key],
                -float(route.metadata.get("proposal_priority", 0.0)),
                route.key,
            ),
        )


class RawHistoryProposalPolicy(DiagnosticProposalPolicy):
    """Raw-history ablation without a compressed experience/diagnosis book.

    Rows may expose ``diagnosis.raw_history_routes`` or
    ``metadata.raw_history_routes``.  The policy intentionally does not read
    route scores; it only counts historical route mentions and then uses the
    same registry and rejection gates as the online policy.
    """

    def propose(self, registry: ScaffoldRegistry, records: Sequence[QueryRecord], rng: random.Random) -> ScaffoldRoute | None:
        active = {route.key for route in registry.routes}
        rejected = {
            record["proposal"].route.key
            for record in registry.proposals.values()
            if record["status"] in {"rejected", "rolled_back"}
        }
        support: Counter[str] = Counter()
        for record in records:
            suggestions = (
                record.diagnosis.get("raw_history_routes")
                or record.metadata.get("raw_history_routes")
                or []
            )
            if isinstance(suggestions, str):
                suggestions = [suggestions]
            for suggestion in suggestions:
                try:
                    support[normalize_route_key(suggestion)] += 1
                except ValueError:
                    continue
        available = [route for route in self.candidates if route.key not in active and route.key not in rejected]
        available = [route for route in available if support[route.key] > 0]
        if not available:
            return None
        return min(
            available,
            key=lambda route: (-support[route.key], -float(route.metadata.get("proposal_priority", 0.0)), route.key),
        )


class RandomProposalPolicy:
    def __init__(self, candidates: Sequence[ScaffoldRoute]) -> None:
        self.candidates = tuple(candidates)

    def propose(self, registry: ScaffoldRegistry, records: Sequence[QueryRecord], rng: random.Random) -> ScaffoldRoute | None:
        active = {route.key for route in registry.routes}
        rejected = {
            record["proposal"].route.key
            for record in registry.proposals.values()
            if record["status"] in {"rejected", "rolled_back"}
        }
        available = [route for route in self.candidates if route.key not in active and route.key not in rejected]
        return rng.choice(available) if available else None


class RegistryPriorityProposalPolicy:
    """No-experience control: choose by frozen registry priority only."""

    def __init__(self, candidates: Sequence[ScaffoldRoute]) -> None:
        self.candidates = tuple(candidates)

    def propose(self, registry: ScaffoldRegistry, records: Sequence[QueryRecord], rng: random.Random) -> ScaffoldRoute | None:
        active = {route.key for route in registry.routes}
        rejected = {
            record["proposal"].route.key
            for record in registry.proposals.values()
            if record["status"] in {"rejected", "rolled_back"}
        }
        available = [route for route in self.candidates if route.key not in active and route.key not in rejected]
        if not available:
            return None
        return min(
            available,
            key=lambda route: (-float(route.metadata.get("proposal_priority", 0.0)), route.key),
        )


def load_query_records(path: str | Path) -> list[QueryRecord]:
    """Load JSONL or a JSON list/object containing ``records``."""

    source = Path(path)
    if source.suffix.lower() == ".jsonl":
        payload = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    else:
        loaded = json.loads(source.read_text())
        payload = loaded.get("records", []) if isinstance(loaded, Mapping) else loaded
    if not isinstance(payload, list):
        raise TypeError("input must be a JSON list or an object with a records list")
    return [QueryRecord.from_dict(row) for row in payload]


def write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temporary.replace(destination)


class ScaffoldExperimentRunner:
    """Run a fixed-vs-dynamic scaffold expansion comparison.

    The runner enforces a three-way temporal split:

    ``evolution_train`` → propose/fit;
    ``promotion_validation`` → independently accept or reject a route;
    ``future_test`` → untouched final evaluation.
    """

    def __init__(
        self,
        *,
        strategy: str,
        initial_routes: Sequence[ScaffoldRoute],
        candidate_routes: Sequence[ScaffoldRoute] = DEFAULT_CANDIDATE_ROUTES,
        seed: int = 0,
        promotion_threshold: float = 0.0,
        max_harm_rate: float = 0.25,
        min_validation_support: int = 1,
        max_proposals: int = 1,
        cost_budget: float | None = None,
        experience_mode: str = "diagnosis",
        use_experience: bool | None = None,
        guard_enabled: bool = True,
        scorer: RouteScorer | None = None,
        route_actions: Mapping[str | ScaffoldRoute, Any] | None = None,
    ) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
        self.strategy = strategy
        self.initial_routes = tuple(initial_routes)
        self.candidate_routes = tuple(candidate_routes)
        self.seed = int(seed)
        self.promotion_threshold = float(promotion_threshold)
        self.max_harm_rate = float(max_harm_rate)
        self.min_validation_support = max(1, int(min_validation_support))
        self.max_proposals = max(0, int(max_proposals))
        self.cost_budget = None if cost_budget is None else max(0.0, float(cost_budget))
        if use_experience is not None:
            # Backward-compatible shorthand used by the first runner version.
            experience_mode = "diagnosis" if use_experience else "empty"
        experience_mode = str(experience_mode).strip().lower()
        if experience_mode not in {"diagnosis", "raw_history", "empty", "registry_priority"}:
            raise ValueError(
                "experience_mode must be diagnosis, raw_history, empty, or registry_priority"
            )
        self.experience_mode = experience_mode
        self.guard_enabled = bool(guard_enabled)
        self.scorer = scorer
        self.route_actions: dict[str, Any] = {}
        for raw_key, action in (route_actions or {}).items():
            if isinstance(raw_key, ScaffoldRoute):
                key = raw_key.key
            else:
                key = normalize_route_key(raw_key)
            self.route_actions[key] = action

    def _policy(self) -> ProposalPolicy:
        if self.strategy == "dynamic":
            if self.experience_mode == "diagnosis":
                return DiagnosticProposalPolicy(self.candidate_routes)
            if self.experience_mode == "raw_history":
                return RawHistoryProposalPolicy(self.candidate_routes)
            if self.experience_mode == "empty":
                return FixedProposalPolicy()
            return RegistryPriorityProposalPolicy(self.candidate_routes)
        if self.strategy == "random":
            return RandomProposalPolicy(self.candidate_routes)
        return FixedProposalPolicy()

    @staticmethod
    def _split(records: Sequence[QueryRecord], split: str) -> list[QueryRecord]:
        return [record for record in records if record.split == split]

    @staticmethod
    def _validation_batch(
        records: Sequence[QueryRecord],
        proposal_round: int,
        proposal_count: int,
    ) -> list[QueryRecord]:
        """Give each proposal a disjoint deterministic promotion slice."""

        if proposal_count <= 1:
            return list(records)
        return [
            record
            for index, record in enumerate(records)
            if index % proposal_count == proposal_round
        ]

    def _validate_route(
        self,
        route: ScaffoldRoute,
        current_routes: Sequence[ScaffoldRoute],
        validation: Sequence[QueryRecord],
        router: RouteRouter,
    ) -> tuple[PromotionDecision, dict[str, Any]]:
        gains: list[float] = []
        costs: list[float] = []
        rows: list[dict[str, Any]] = []
        for record in validation:
            if not _route_allowed(route, record):
                continue
            candidate_score = (self.scorer or _default_score)(record, route)
            if candidate_score is None:
                continue
            incumbent = router.choose(record, current_routes)
            incumbent_score = score_record(record, incumbent, scorer=self.scorer)
            gain = float(candidate_score) - incumbent_score
            cost = _default_cost(record, route)
            gains.append(gain)
            costs.append(cost)
            rows.append({
                "qid": record.qid,
                "incumbent_route": incumbent.key,
                "candidate_route": route.key,
                "incumbent_score": incumbent_score,
                "candidate_score": float(candidate_score),
                "gain": gain,
                "cost": cost,
            })
        support = len(gains)
        total = len(validation)
        mean_gain = sum(gains) / support if support else 0.0
        harm_rate = sum(value < 0.0 for value in gains) / support if support else 1.0
        mean_cost = sum(costs) / support if support else 0.0
        reasons: list[str] = []
        if support < self.min_validation_support:
            reasons.append("insufficient_validation_support")
        if mean_gain < self.promotion_threshold:
            reasons.append("mean_gain_below_threshold")
        if self.guard_enabled and harm_rate > self.max_harm_rate:
            reasons.append("harm_rate_above_limit")
        if not reasons:
            reasons.append("passed_validation_gate")
        decision = PromotionDecision(
            proposal_id="",
            accepted=not any(reason != "passed_validation_gate" for reason in reasons),
            mean_gain=mean_gain,
            harm_rate=harm_rate,
            support=support,
            total_validation=total,
            mean_cost=mean_cost,
            reason=";".join(reasons),
            threshold=self.promotion_threshold,
            max_harm_rate=self.max_harm_rate,
        )
        return decision, {"rows": rows, "gains": gains, "costs": costs}

    def run(self, records: Sequence[QueryRecord]) -> dict[str, Any]:
        normalized = [record if isinstance(record, QueryRecord) else QueryRecord.from_dict(record) for record in records]  # type: ignore[arg-type]
        train = self._split(normalized, "evolution_train")
        validation = self._split(normalized, "promotion_validation")
        future = self._split(normalized, "future_test")
        if not train or not validation or not future:
            raise ValueError("scaffold experiment requires all three temporal splits")
        rng = random.Random(self.seed)
        registry = ScaffoldRegistry(self.initial_routes, run_id=f"{self.strategy}:seed={self.seed}")
        policy = self._policy()
        promotions: list[dict[str, Any]] = []
        spent_budget = 0.0

        for proposal_round in range(self.max_proposals):
            route = policy.propose(registry, train, rng)
            if route is None:
                break
            proposal = registry.propose(
                route,
                proposer=self.strategy,
                rationale="diagnostic_candidate" if self.strategy == "dynamic" else "budget_matched_random_candidate",
                evidence_ids=[record.qid for record in train if route.key in (record.diagnosis.get("suggested_routes") or [])][:8],
                cost_estimate=float(route.metadata.get("default_cost", 1.0)),
                action=self.route_actions.get(route.key),
            )
            # Freeze the incumbent route set before the tentative application.
            # The candidate must be compared against the route policy that was
            # actually deployed, never against a router that can already see
            # the candidate (which would make validation circular).
            incumbent_routes = registry.routes
            registry.initialize(proposal.proposal_id, initializer="route_registry")
            registry.apply(proposal.proposal_id)
            current_router = RouteRouter().fit(train, incumbent_routes)
            validation_batch = self._validation_batch(
                validation,
                proposal_round,
                self.max_proposals,
            )
            decision, validation_detail = self._validate_route(
                route,
                incumbent_routes,
                validation_batch,
                current_router,
            )
            validation_detail["validation_qids"] = [record.qid for record in validation_batch]
            cost = decision.mean_cost * decision.support
            budget_ok = self.cost_budget is None or spent_budget + cost <= self.cost_budget
            if not budget_ok:
                decision = PromotionDecision(
                    proposal_id=proposal.proposal_id,
                    accepted=False,
                    mean_gain=decision.mean_gain,
                    harm_rate=decision.harm_rate,
                    support=decision.support,
                    total_validation=decision.total_validation,
                    mean_cost=decision.mean_cost,
                    reason=f"cost_budget_exceeded;{decision.reason}",
                    threshold=decision.threshold,
                    max_harm_rate=decision.max_harm_rate,
                )
            else:
                decision = PromotionDecision(
                    proposal_id=proposal.proposal_id,
                    accepted=decision.accepted,
                    mean_gain=decision.mean_gain,
                    harm_rate=decision.harm_rate,
                    support=decision.support,
                    total_validation=decision.total_validation,
                    mean_cost=decision.mean_cost,
                    reason=decision.reason,
                    threshold=decision.threshold,
                    max_harm_rate=decision.max_harm_rate,
                )
            registry.accept(proposal.proposal_id, decision)
            if decision.accepted:
                registry.promote(proposal.proposal_id)
                spent_budget += cost
            promotions.append({
                "round": proposal_round,
                "proposal": proposal.to_dict(),
                "decision": decision.to_dict(),
                "validation": validation_detail,
                "promoted_version": registry.current.version,
            })

        fit_records = [*train, *validation]
        router = RouteRouter().fit(fit_records, registry.routes)
        evaluations = {
            "evolution_train": evaluate_records(train, registry.routes, router, scorer=self.scorer),
            "promotion_validation": evaluate_records(validation, registry.routes, router, scorer=self.scorer),
            "future_test": evaluate_records(future, registry.routes, router, scorer=self.scorer),
        }
        rejected = [
            item["proposal"].route.key
            for item in registry.proposals.values()
            if item["status"] == "rejected"
        ]
        return {
            "schema_version": SCHEMA_VERSION,
            "protocol": "scaffold_evolution_v1",
            "strategy": self.strategy,
            "seed": self.seed,
            "initial_scaffold": [route.to_dict() for route in self.initial_routes],
            "final_scaffold": [route.to_dict() for route in registry.routes],
            "candidate_routes": [route.to_dict() for route in self.candidate_routes],
            "config": {
                "promotion_threshold": self.promotion_threshold,
                "max_harm_rate": self.max_harm_rate,
                "min_validation_support": self.min_validation_support,
                "max_proposals": self.max_proposals,
                "cost_budget": self.cost_budget,
                "experience_mode": self.experience_mode,
                "guard_enabled": self.guard_enabled,
                "bound_action_routes": sorted(self.route_actions),
            },
            "counts": {
                "train": len(train),
                "validation": len(validation),
                "future": len(future),
                "proposed": len(promotions),
                "promoted": sum(item["decision"]["accepted"] for item in promotions),
                "rejected": len(rejected),
            },
            "spent_budget": spent_budget,
            "promotions": promotions,
            "rejected_routes": rejected,
            "evaluations": evaluations,
            "registry": registry.to_dict(),
        }


def run_all_strategies(
    records: Sequence[QueryRecord],
    *,
    seed: int = 0,
    promotion_threshold: float = 0.0,
    max_harm_rate: float = 0.25,
    min_validation_support: int = 1,
    max_proposals: int = 1,
    cost_budget: float | None = None,
    experience_mode: str = "diagnosis",
    use_experience: bool | None = None,
    guard_enabled: bool = True,
    candidate_routes: Sequence[ScaffoldRoute] = DEFAULT_CANDIDATE_ROUTES,
    route_actions: Mapping[str | ScaffoldRoute, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run the four preregistered arms with matched protocol settings."""

    initial_by_strategy = {
        "fixed_em": EVOLVE_MEM_ROUTES,
        "fixed_ours": OURS_ROUTES,
        "dynamic": EVOLVE_MEM_ROUTES,
        "random": EVOLVE_MEM_ROUTES,
    }
    return {
        strategy: ScaffoldExperimentRunner(
            strategy=strategy,
            initial_routes=initial_by_strategy[strategy],
            candidate_routes=candidate_routes,
            seed=seed,
            promotion_threshold=promotion_threshold,
            max_harm_rate=max_harm_rate,
            min_validation_support=min_validation_support,
            max_proposals=max_proposals,
            cost_budget=cost_budget,
            experience_mode=experience_mode,
            use_experience=use_experience,
            guard_enabled=guard_enabled,
            route_actions=route_actions,
        ).run(records)
        for strategy in STRATEGIES
    }


def demo_records(*, seed: int = 0, n_train: int = 24, n_validation: int = 12, n_future: int = 24) -> list[QueryRecord]:
    """Create a deterministic provider-free fixture for protocol sanity tests."""

    rng = random.Random(seed)
    records: list[QueryRecord] = []
    total = n_train + n_validation + n_future
    for index in range(total):
        if index < n_train:
            split = "evolution_train"
        elif index < n_train + n_validation:
            split = "promotion_validation"
        else:
            split = "future_test"
        repairable = index % 3 != 0
        failure = "retrieval_miss" if repairable else "answer_format"
        category = str((index % 3) + 1)
        baseline = 0.48 + rng.random() * 0.04
        # The positive-control route repairs retrieval misses and is neutral on
        # unrelated failures.  Keeping the latter at baseline makes the
        # default harm gate meaningful without baking in an unsafe oracle.
        query_memory = baseline + (0.20 + rng.random() * 0.05 if repairable else 0.0)
        query_retrieval = baseline + (0.01 if repairable else -0.01)
        query_harness = baseline + (0.015 if failure == "answer_format" else -0.005)
        diagnosis = {
            "suggested_routes": ["query:memory"] if repairable else ["query:harness"],
            "failure_layer": failure,
            "raw_history_routes": ["query:memory"] if repairable else [],
        }
        records.append(QueryRecord(
            qid=f"demo-{index:04d}",
            split=split,
            category=category,
            failure_type=failure,
            baseline_score=baseline,
            route_scores={
                "global:retrieval": baseline,
                "category:harness": baseline,
                "query:memory": query_memory,
                "query:retrieval": query_retrieval,
                "query:harness": query_harness,
                "category:retrieval": baseline + 0.002,
            },
            route_costs={
                "global:retrieval": 1.0,
                "category:harness": 1.1,
                "query:memory": 1.5,
                "query:retrieval": 1.3,
                "query:harness": 1.2,
                "category:retrieval": 1.2,
            },
            diagnosis=diagnosis,
        ))
    return records
