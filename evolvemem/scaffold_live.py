"""Live-run protocol primitives for the D and F9 Scaffold arms.

This module contains the provider-free part of the live experiment: arm
definitions, leakage-safe conversation splits, scope materialisation, the
promotion guard, and predecessor gating.  The executable runner lives in
``scripts/run_scaffold_evolution_live.py`` and supplies the real LoCoMo
evaluator and memory extractor.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .cluster_candidates import ActionCandidate
from .scaffold_actions import ExistingActionSpace, ScopedAction, ScopedConfiguration
from .scaffold_evolution import EVOLVE_MEM_ROUTES, FULL_ROUTE_SPACE, ScaffoldRoute

ARM_DYNAMIC = "D"
ARM_FULL9 = "F9"
ARM_ORDER = (ARM_DYNAMIC, ARM_FULL9)
SPLITS = ("evolution_train", "promotion_validation", "future_test")
ALL_ROUTE_KEYS = tuple(route.key for route in FULL_ROUTE_SPACE)
NATIVE_ROUTE_KEYS = tuple(route.key for route in EVOLVE_MEM_ROUTES)


def _stable_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def qid_of(item: Mapping[str, Any]) -> str:
    """Return the canonical qid from either an input QA or an evaluation row."""

    meta = item.get("meta")
    qid = item.get("qid")
    if qid in (None, "") and isinstance(meta, Mapping):
        qid = meta.get("qid")
    value = str(qid or "").strip()
    if not value:
        raise ValueError("QA/result row is missing qid")
    return value


def conversation_id_of(item: Mapping[str, Any]) -> str:
    """Return a conversation id without consulting answer or score fields."""

    for key in ("_sample_id", "conversation_id", "sample_id"):
        value = item.get(key)
        if value not in (None, ""):
            return str(value)
    trajectory = item.get("trajectory")
    if isinstance(trajectory, Mapping):
        inputs = trajectory.get("input")
        if isinstance(inputs, Mapping):
            for key in ("sample_id", "conversation_id"):
                value = inputs.get(key)
                if value not in (None, ""):
                    return str(value)
    raise ValueError(f"row {qid_of(item)!r} is missing conversation id")


def category_of(item: Mapping[str, Any]) -> str:
    value = item.get("category")
    if value in (None, ""):
        meta = item.get("meta")
        if isinstance(meta, Mapping):
            value = meta.get("category")
    if value in (None, ""):
        raise ValueError(f"row {qid_of(item)!r} is missing category")
    return str(value)


def route_by_key(route_key: str) -> ScaffoldRoute:
    for route in FULL_ROUTE_SPACE:
        if route.key == route_key:
            return route
    raise ValueError(f"unknown route {route_key!r}")


def initial_active_routes(arm: str) -> tuple[str, ...]:
    if arm == ARM_DYNAMIC:
        return NATIVE_ROUTE_KEYS
    if arm == ARM_FULL9:
        return ALL_ROUTE_KEYS
    raise ValueError(f"unsupported live Scaffold arm {arm!r}")


def proposal_eligibility(
    arm: str,
    *,
    active_routes: Sequence[str],
    episodes: Sequence[Mapping[str, Any]],
    dynamic_expansion_patience: int,
    f9_global_patience: int,
) -> dict[str, Any]:
    """Return the deterministic route subset visible to the manager.

    Arm D exploits its current active Scaffold until the configured number of
    consecutive rejected actions signals stagnation. It then exposes the full
    registry so an inactive route can be proposed; any accepted action resets
    the rejection streak and returns the next round to active-only proposals.

    Arm F9 begins with only global routes visible. Once the configured number
    of consecutive rejected global actions is observed, category and query
    routes are unlocked permanently for the remainder of that arm. The unlock
    is reconstructed from chronological episodes so resume is deterministic.
    """

    if int(dynamic_expansion_patience) < 1:
        raise ValueError("dynamic_expansion_patience must be positive")
    if int(f9_global_patience) < 1:
        raise ValueError("f9_global_patience must be positive")
    active = set(active_routes)
    if not active or not active.issubset(set(ALL_ROUTE_KEYS)):
        raise ValueError("active_routes must be a nonempty subset of the route registry")

    def accepted(episode: Mapping[str, Any]) -> bool:
        if "accepted" not in episode:
            raise ValueError("proposal episode is missing accepted")
        return bool(episode["accepted"])

    if arm == ARM_DYNAMIC:
        rejection_streak = 0
        for episode in reversed(episodes):
            if accepted(episode):
                break
            rejection_streak += 1
        expansion_open = rejection_streak >= int(dynamic_expansion_patience)
        eligible = (
            ALL_ROUTE_KEYS
            if expansion_open
            else tuple(route for route in ALL_ROUTE_KEYS if route in active)
        )
        return {
            "mode": "expansion_open" if expansion_open else "active_only",
            "eligible_routes": eligible,
            "rejection_streak": rejection_streak,
            "patience": int(dynamic_expansion_patience),
            "unlock_is_sticky": False,
        }

    if arm == ARM_FULL9:
        global_rejection_streak = 0
        lower_scopes_unlocked = False
        for episode in episodes:
            route_key = str(episode.get("route") or "")
            route_by_key(route_key)
            if not route_key.startswith("global:"):
                lower_scopes_unlocked = True
                break
            if accepted(episode):
                global_rejection_streak = 0
            else:
                global_rejection_streak += 1
                if global_rejection_streak >= int(f9_global_patience):
                    lower_scopes_unlocked = True
                    break
        eligible = (
            ALL_ROUTE_KEYS
            if lower_scopes_unlocked
            else tuple(
                route for route in ALL_ROUTE_KEYS if route_by_key(route).scope == "global"
            )
        )
        return {
            "mode": "full9" if lower_scopes_unlocked else "global_only",
            "eligible_routes": eligible,
            "rejection_streak": global_rejection_streak,
            "patience": int(f9_global_patience),
            "unlock_is_sticky": True,
        }

    raise ValueError(f"unsupported live Scaffold arm {arm!r}")


@dataclass(frozen=True)
class SplitManifest:
    seed: int
    conversation_to_split: dict[str, str]
    qid_to_split: dict[str, str]
    validation_slice_by_qid: dict[str, int]
    action_rounds: int
    sha256: str

    def qids(self, split: str, *, validation_slice: int | None = None) -> set[str]:
        if split not in SPLITS:
            raise ValueError(f"unsupported split {split!r}")
        selected = {
            qid for qid, assigned in self.qid_to_split.items() if assigned == split
        }
        if validation_slice is not None:
            if split != "promotion_validation":
                raise ValueError("validation_slice applies only to promotion_validation")
            selected = {
                qid
                for qid in selected
                if self.validation_slice_by_qid[qid] == validation_slice
            }
        return selected

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "seed": self.seed,
            "splits": list(SPLITS),
            "conversation_to_split": dict(self.conversation_to_split),
            "qid_to_split": dict(self.qid_to_split),
            "validation_slice_by_qid": dict(self.validation_slice_by_qid),
            "action_rounds": self.action_rounds,
            "sha256": self.sha256,
        }


def build_split_manifest(
    qa_items: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    action_rounds: int = 7,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> SplitManifest:
    """Split complete conversations deterministically into train/validation/future.

    The split uses only ``seed`` and conversation identity.  It never reads a
    question, prediction, reference answer, or score.  Validation
    conversations are assigned to one of the action rounds, so an acceptance
    label is not reused by two proposals.
    """

    if action_rounds < 1:
        raise ValueError("action_rounds must be positive")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be in (0, 1)")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError("train + validation fractions must leave future_test")
    qids = [qid_of(item) for item in qa_items]
    if len(qids) != len(set(qids)):
        raise ValueError("QA input contains duplicate qids")
    grouped: dict[str, list[str]] = defaultdict(list)
    for item in qa_items:
        grouped[conversation_id_of(item)].append(qid_of(item))
    if len(grouped) < 3:
        raise ValueError("at least three conversations are required")

    ordered = sorted(
        grouped,
        key=lambda conversation_id: (
            _stable_hash({"seed": int(seed), "conversation_id": conversation_id}),
            conversation_id,
        ),
    )
    train_end = max(1, min(len(ordered) - 2, round(len(ordered) * train_fraction)))
    validation_count = max(1, round(len(ordered) * validation_fraction))
    validation_end = min(len(ordered) - 1, train_end + validation_count)
    conversation_to_split: dict[str, str] = {}
    for index, conversation_id in enumerate(ordered):
        if index < train_end:
            split = "evolution_train"
        elif index < validation_end:
            split = "promotion_validation"
        else:
            split = "future_test"
        conversation_to_split[conversation_id] = split

    qid_to_split = {
        qid: conversation_to_split[conversation_id]
        for conversation_id, conversation_qids in grouped.items()
        for qid in conversation_qids
    }
    validation_conversations = [
        conversation_id
        for conversation_id in ordered
        if conversation_to_split[conversation_id] == "promotion_validation"
    ]
    validation_slice_by_qid: dict[str, int] = {}
    for index, conversation_id in enumerate(validation_conversations):
        validation_slice = index % action_rounds
        for qid in grouped[conversation_id]:
            validation_slice_by_qid[qid] = validation_slice
    counts = {split: sum(value == split for value in qid_to_split.values()) for split in SPLITS}
    if any(counts[split] == 0 for split in SPLITS):
        raise RuntimeError(f"empty Scaffold split: {counts}")
    payload = {
        "seed": int(seed),
        "conversation_to_split": conversation_to_split,
        "qid_to_split": qid_to_split,
        "validation_slice_by_qid": validation_slice_by_qid,
        "action_rounds": int(action_rounds),
    }
    return SplitManifest(
        seed=int(seed),
        conversation_to_split=conversation_to_split,
        qid_to_split=qid_to_split,
        validation_slice_by_qid=validation_slice_by_qid,
        action_rounds=int(action_rounds),
        sha256=_stable_hash(payload),
    )


def weakest_category(train_rows: Sequence[Mapping[str, Any]]) -> str:
    values: dict[str, list[float]] = defaultdict(list)
    for row in train_rows:
        score = float(row.get("f1", 0.0))
        if not math.isfinite(score):
            raise ValueError(f"non-finite f1 for {qid_of(row)}")
        values[category_of(row)].append(score)
    if not values:
        raise ValueError("cannot select a category from no training rows")
    return min(values, key=lambda category: (sum(values[category]) / len(values[category]), category))


@dataclass(frozen=True)
class RouteTarget:
    route_key: str
    selector_policy: str
    category: str | None
    target_qids: frozenset[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_key": self.route_key,
            "selector_policy": self.selector_policy,
            "category": self.category,
            "target_qids": sorted(self.target_qids),
            "target_qids_sha256": _stable_hash(sorted(self.target_qids)),
        }


def target_for_route(
    route_key: str,
    *,
    qa_items: Sequence[Mapping[str, Any]],
    train_rows: Sequence[Mapping[str, Any]],
) -> RouteTarget:
    """Bind a route using a selector learned only from evolution_train.

    Global routes target every qid.  Category and query routes use the
    weakest train category.  A query route is materialised as one independent
    qid binding for every qid satisfying that train-derived selector; it is
    not represented as a category override.
    """

    route = route_by_key(route_key)
    all_qids = {qid_of(item) for item in qa_items}
    if route.scope == "global":
        return RouteTarget(route.key, "all_queries", None, frozenset(all_qids))
    category = weakest_category(train_rows)
    target_qids = {
        qid_of(item) for item in qa_items if category_of(item) == category
    }
    if not target_qids:
        raise RuntimeError(f"selector produced no qids for category {category}")
    policy = "weakest_train_category" if route.scope == "category" else "per_query_in_weakest_train_category"
    return RouteTarget(route.key, policy, category, frozenset(target_qids))


def _project_for_target(
    candidate: ActionCandidate,
    *,
    route: ScaffoldRoute,
    category: str | None,
    current_config: Mapping[str, Any],
) -> ActionCandidate:
    space = ExistingActionSpace(current_config=current_config)
    projected = space.project(candidate, mechanism=route.mechanism)
    nested = projected.patch.get("per_category_overrides")
    if isinstance(nested, Mapping) and route.scope in {"global", "query"}:
        selected = None if category is None else nested.get(str(category))
        if category is None and len(nested) == 1:
            # Native harness diagnosis commonly proposes one category-local
            # patch.  Rebinding that single concrete patch to global scope is
            # unambiguous; a multi-category patch is rejected below rather
            # than silently choosing one category.
            selected = next(iter(nested.values()))
        if selected is None and category is not None:
            try:
                selected = nested.get(int(category))
            except (TypeError, ValueError):
                selected = None
        direct = {
            key: copy.deepcopy(value)
            for key, value in projected.patch.items()
            if key != "per_category_overrides"
        }
        if isinstance(selected, Mapping):
            direct.update(copy.deepcopy(dict(selected)))
        if not direct:
            raise ValueError(
                f"native action {candidate.action_id!r} has no direct patch for "
                f"{route.key} selector={category!r}"
            )
        resulting = copy.deepcopy(dict(current_config))
        resulting.update(direct)
        projected = ActionCandidate(
            action_id=projected.action_id,
            source=projected.source,
            patch=direct,
            resulting_config=resulting,
            native_rank=projected.native_rank,
            native_score=projected.native_score,
            expected_lift_pp=projected.expected_lift_pp,
            atomic=projected.atomic,
            provenance=projected.provenance,
        )
    return projected


def bind_and_apply(
    state: ScopedConfiguration,
    *,
    route_key: str,
    candidate: ActionCandidate,
    target: RouteTarget,
) -> tuple[ScopedConfiguration, list[ScopedAction]]:
    """Apply one native candidate at global, category, or per-query scope."""

    route = route_by_key(route_key)
    if target.route_key != route.key:
        raise ValueError("target was created for a different route")
    projected = _project_for_target(
        candidate,
        route=route,
        category=target.category,
        current_config=state.global_config,
    )
    space = ExistingActionSpace(current_config=state.global_config)
    if route.scope == "global":
        actions = [space.bind(route, projected)]
    elif route.scope == "category":
        actions = [space.bind(route, projected, selector=target.category)]
    else:
        actions = [
            space.bind(route, projected, selector=qid)
            for qid in sorted(target.target_qids)
        ]
    updated = copy.deepcopy(state)
    for action in actions:
        updated = updated.apply(action)
    return updated, actions


def scoped_configuration_from_dict(payload: Mapping[str, Any]) -> ScopedConfiguration:
    return ScopedConfiguration(
        global_config=copy.deepcopy(dict(payload.get("global_config") or {})),
        category_overrides=copy.deepcopy(dict(payload.get("category_overrides") or {})),
        query_overrides=copy.deepcopy(dict(payload.get("query_overrides") or {})),
        memory_actions=copy.deepcopy(list(payload.get("memory_actions") or [])),
    )


def configs_for_qa(
    state: ScopedConfiguration,
    qa_items: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    return {
        qid_of(item): asdict(
            state.materialize_retrieval_config(
                category=category_of(item),
                qid=qid_of(item),
            )
        )
        for item in qa_items
    }


def scope_memory_additions(
    additions: Sequence[Mapping[str, Any]],
    *,
    route_key: str,
    target: RouteTarget,
) -> list[dict[str, Any]]:
    """Enforce the visibility boundary for newly extracted memories."""

    route = route_by_key(route_key)
    if route.mechanism != "memory":
        raise ValueError("scope_memory_additions requires a memory route")
    if target.route_key != route.key:
        raise ValueError("target was created for a different route")
    result: list[dict[str, Any]] = []
    allowed_qids = set(target.target_qids)
    for raw in additions:
        memory = copy.deepcopy(dict(raw))
        observed = {str(qid) for qid in (memory.get("target_qids") or [])}
        if route.scope == "global":
            memory.pop("target_qids", None)
        elif route.scope == "category":
            memory["target_qids"] = sorted(allowed_qids)
        else:
            if not observed:
                raise RuntimeError("query-scoped memory is missing target_qids")
            if not observed.issubset(allowed_qids):
                raise RuntimeError(
                    f"query-scoped memory escaped target set: {sorted(observed - allowed_qids)[:5]}"
                )
            memory["target_qids"] = sorted(observed)
        memory["scaffold_route"] = route.key
        memory["scaffold_scope"] = route.scope
        memory["scaffold_selector_policy"] = target.selector_policy
        if target.category is not None:
            memory["scaffold_category"] = target.category
        result.append(memory)
    return result


def merge_target_rows(
    incumbent: Sequence[Mapping[str, Any]],
    candidate_target_rows: Sequence[Mapping[str, Any]],
    *,
    target_qids: set[str] | frozenset[str],
) -> list[dict[str, Any]]:
    incumbent_map = {qid_of(row): copy.deepcopy(dict(row)) for row in incumbent}
    candidate_map = {
        qid_of(row): copy.deepcopy(dict(row)) for row in candidate_target_rows
    }
    wanted = set(target_qids)
    if set(candidate_map) != wanted:
        missing = sorted(wanted - set(candidate_map))[:5]
        unexpected = sorted(set(candidate_map) - wanted)[:5]
        raise RuntimeError(
            f"candidate target population mismatch: missing={missing}, unexpected={unexpected}"
        )
    if not wanted.issubset(incumbent_map):
        raise RuntimeError("candidate contains qids outside incumbent population")
    incumbent_map.update(candidate_map)
    return [incumbent_map[qid] for qid in sorted(incumbent_map)]


def changed_qids(
    incumbent: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
) -> set[str]:
    left = {qid_of(row): row for row in incumbent}
    right = {qid_of(row): row for row in candidate}
    if set(left) != set(right):
        raise RuntimeError("cannot compare different qid populations")
    return {
        qid
        for qid in left
        if (
            left[qid].get("prediction") != right[qid].get("prediction")
            or float(left[qid].get("f1", 0.0))
            != float(right[qid].get("f1", 0.0))
        )
    }


def promotion_guard(
    incumbent: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
    *,
    validation_qids: set[str] | frozenset[str],
    target_qids: set[str] | frozenset[str],
    max_harm_rate: float,
    min_support: int,
) -> dict[str, Any]:
    """Gate one action on its fresh validation slice and intended targets."""

    if not 0.0 <= max_harm_rate <= 1.0:
        raise ValueError("max_harm_rate must be in [0, 1]")
    if min_support < 1:
        raise ValueError("min_support must be positive")
    left = {qid_of(row): row for row in incumbent}
    right = {qid_of(row): row for row in candidate}
    if set(left) != set(right):
        raise RuntimeError("guard requires identical qid populations")
    support_qids = sorted(set(validation_qids) & set(target_qids))
    deltas = [
        float(right[qid].get("f1", 0.0)) - float(left[qid].get("f1", 0.0))
        for qid in support_qids
    ]
    mean_gain = sum(deltas) / len(deltas) if deltas else 0.0
    harmed = [qid for qid, delta in zip(support_qids, deltas) if delta < 0.0]
    improved = [qid for qid, delta in zip(support_qids, deltas) if delta > 0.0]
    harm_rate = len(harmed) / len(deltas) if deltas else 1.0
    support_ok = len(deltas) >= min_support
    gain_ok = mean_gain > 0.0
    harm_ok = harm_rate <= max_harm_rate
    accepted = support_ok and gain_ok and harm_ok
    return {
        "rule": "fresh_validation_mean_gain_and_harm_rate",
        "accepted": accepted,
        "support": len(deltas),
        "min_support": int(min_support),
        "support_ok": support_ok,
        "mean_gain_pp": 100.0 * mean_gain,
        "gain_ok": gain_ok,
        "harm_rate": harm_rate,
        "max_harm_rate": float(max_harm_rate),
        "harm_ok": harm_ok,
        "improved_qids": improved,
        "harmed_qids": harmed,
        "validation_qids_sha256": _stable_hash(sorted(validation_qids)),
        "target_qids_sha256": _stable_hash(sorted(target_qids)),
    }


def promote_route(active_routes: Sequence[str], route_key: str, *, arm: str) -> tuple[str, ...]:
    route_by_key(route_key)
    active = set(active_routes)
    if arm == ARM_DYNAMIC:
        active.add(route_key)
    elif arm == ARM_FULL9:
        active = set(ALL_ROUTE_KEYS)
    else:
        raise ValueError(f"unsupported live Scaffold arm {arm!r}")
    return tuple(route for route in ALL_ROUTE_KEYS if route in active)


def predecessor_status(root: Path) -> dict[str, Any]:
    """Return a fail-closed completion receipt for the experiment dependency."""

    root = root.resolve()
    completed = root / "completed.json"
    report = root / "REPORT.json"
    status = root / "status.json"
    missing = [str(path.name) for path in (completed, report, status) if not path.exists()]
    if missing:
        return {"ready": False, "root": str(root), "reason": "missing_markers", "missing": missing}
    try:
        completed_payload = json.loads(completed.read_text(encoding="utf-8"))
        report_payload = json.loads(report.read_text(encoding="utf-8"))
        status_payload = json.loads(status.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return {
            "ready": False,
            "root": str(root),
            "reason": f"invalid_marker:{type(exc).__name__}",
        }
    terminal_values = {
        str(completed_payload.get("status") or "").lower(),
        str(report_payload.get("status") or "").lower(),
        str(status_payload.get("status") or "").lower(),
    }
    ready = terminal_values <= {"completed", "complete"} and bool(terminal_values)
    return {
        "ready": ready,
        "root": str(root),
        "reason": "completed" if ready else "non_terminal_status",
        "statuses": sorted(terminal_values),
        "completed_sha256": hashlib.sha256(completed.read_bytes()).hexdigest(),
        "report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
        "status_sha256": hashlib.sha256(status.read_bytes()).hexdigest(),
    }


@dataclass
class LiveArmState:
    arm: str
    active_routes: tuple[str, ...]
    configuration: ScopedConfiguration
    route_events: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def initial(cls, arm: str, theta: Mapping[str, Any]) -> "LiveArmState":
        return cls(
            arm=arm,
            active_routes=initial_active_routes(arm),
            configuration=ScopedConfiguration.from_config(theta),
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "LiveArmState":
        arm = str(payload.get("arm") or "")
        active = tuple(str(value) for value in (payload.get("active_routes") or []))
        expected = set(initial_active_routes(arm))
        if arm == ARM_DYNAMIC and not expected.issubset(active):
            raise ValueError("dynamic state lost a native EvolveMem route")
        if arm == ARM_FULL9 and set(active) != set(ALL_ROUTE_KEYS):
            raise ValueError("F9 state does not contain all nine routes")
        return cls(
            arm=arm,
            active_routes=active,
            configuration=scoped_configuration_from_dict(
                dict(payload.get("configuration") or {})
            ),
            route_events=copy.deepcopy(list(payload.get("route_events") or [])),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "arm": self.arm,
            "active_routes": list(self.active_routes),
            "configuration": self.configuration.to_dict(),
            "route_events": copy.deepcopy(self.route_events),
            "state_sha256": _stable_hash(
                {
                    "arm": self.arm,
                    "active_routes": self.active_routes,
                    "configuration": self.configuration.to_dict(),
                    "route_events": self.route_events,
                }
            ),
        }
