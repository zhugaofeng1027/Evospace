"""Chronological controller and durable state for cluster self-evolution."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .cluster_candidates import ActionCandidate
from .cluster_priority import ClusterPriorityModel, PriorityDecision
from .cluster_structure import ClusterStructureLearner, StructureConfig


@dataclass(frozen=True)
class RuntimeConfig:
    override_margin: float = 0.01
    shrinkage_kappa: float = 8.0
    lcb_z: float = 1.645
    prior_std: float = 0.05
    posterior_temperature: float = 0.05
    structure_interval: int = 50
    structure: StructureConfig = field(default_factory=StructureConfig)
    routing_confidence_threshold: float = 0.6
    control_fraction: float = 0.1
    exploration_fraction: float = 0.15
    override_whitelist: tuple[str, ...] = (
        "weight_semantic", "weight_keyword", "weight_structured",
        "keyword_top_k", "semantic_top_k", "structured_top_k",
        "fusion_mode", "max_context", "enable_answer_verification",
        "verification_style", "enable_intent_planning",
    )


@dataclass(frozen=True)
class PendingAction:
    action_id: str
    selected_round: int
    baseline_score: float
    posterior: dict[str, float]


class ClusterEvolutionRuntime:
    SCHEMA_VERSION = 1

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        self.config = config or RuntimeConfig()
        self.priority = ClusterPriorityModel(
            override_margin=self.config.override_margin,
            shrinkage_kappa=self.config.shrinkage_kappa,
            lcb_z=self.config.lcb_z,
            prior_std=self.config.prior_std,
        )
        self.profiles: dict[str, dict[str, list[float]]] = {}
        self.pending: dict[str, PendingAction] = {}
        self.consumed_observation_ids: set[str] = set()
        self.structure_audit: list[dict[str, Any]] = []
        self.revision = 0
        self.resolved_observations = 0
        self.last_structure_check_observations = 0
        self._trace_buffer: list[dict[str, Any]] = []
        self.selection_history: list[dict[str, Any]] = []
        self.feedback_history: list[dict[str, Any]] = []
        self.cluster_configs: dict[str, dict[str, Any]] = {}
        self.cluster_overrides: dict[str, dict[str, Any]] = {}
        self.cluster_action_ids: dict[str, str] = {}
        self.control_queries: set[str] = set()
        self.exploration_queries: set[str] = set()
        self.query_overrides: dict[str, dict[str, Any]] = {}
        self.query_action_ids: dict[str, str] = {}

    def select(
        self,
        query_ids: Sequence[str],
        candidates: Sequence[ActionCandidate],
    ) -> PriorityDecision:
        query_ids = tuple(str(query_id) for query_id in query_ids)
        if not query_ids:
            query_ids = ("__run__",)
        adjustments = {
            candidate.action_id: sum(
                self.priority.adjustment(query_id, candidate.action_id)
                for query_id in query_ids
            ) / len(query_ids)
            for candidate in candidates
        }
        scores = {
            candidate.action_id: candidate.native_score + adjustments[candidate.action_id]
            for candidate in candidates
        }
        selected = max(
            candidates,
            key=lambda candidate: (
                scores[candidate.action_id], -candidate.native_rank, candidate.action_id,
            ),
        )
        posterior = {
            cluster_id: sum(self.priority.posterior(q).get(cluster_id, 0.0) for q in query_ids) / len(query_ids)
            for cluster_id in self.priority.cluster_ids
        }
        return PriorityDecision(selected, posterior, adjustments, scores)

    def select_and_register(
        self,
        *,
        query_ids: Sequence[str],
        candidates: Sequence[ActionCandidate],
        round_id: int,
        baseline_scores: Mapping[str, float],
    ) -> PriorityDecision:
        decision = self.select(query_ids, candidates)
        for query_id in query_ids:
            query_id = str(query_id)
            baseline = float(baseline_scores[query_id])
            if not math.isfinite(baseline):
                raise ValueError("baseline score must be finite")
            self.pending[query_id] = PendingAction(
                action_id=decision.selected.action_id,
                selected_round=int(round_id),
                baseline_score=baseline,
                posterior=self.priority.posterior(query_id),
            )
        event = {
            "event": "selection",
            "round_id": int(round_id),
            "query_ids": [str(query_id) for query_id in query_ids],
            "posterior": decision.posterior,
            "selected_action_id": decision.selected.action_id,
            "candidates": [
                {
                    **candidate.to_dict(),
                    "cluster_adjustment": decision.adjustments[candidate.action_id],
                    "final_score": decision.final_scores[candidate.action_id],
                }
                for candidate in candidates
            ],
            "revision": self.revision,
        }
        self._trace_buffer.append(event)
        self.selection_history.append(event)
        return decision

    def select_per_cluster(
        self,
        *,
        query_ids: Sequence[str],
        candidates: Sequence[ActionCandidate],
        round_id: int,
        baseline_scores: Mapping[str, float],
        global_config: Mapping[str, Any],
        seed: int = 0,
    ) -> dict[str, Any]:
        """Choose a candidate per discovered cluster and prepare routing.

        The native rank-0 candidate is always the global branch. Cluster
        overrides are restricted to a small, auditable config whitelist.
        """
        import hashlib
        ids = [str(q) for q in query_ids]
        by_cluster: dict[str, list[str]] = {c: [] for c in self.priority.cluster_ids}
        for q in ids:
            post = self.priority.posterior(q)
            c, p = max(post.items(), key=lambda x: x[1])
            by_cluster.setdefault(c, []).append(q)
        self.cluster_configs = {}
        self.cluster_overrides = {}
        self.cluster_action_ids = {}
        self.control_queries = set()
        self.exploration_queries = set()
        self.query_overrides = {}
        self.query_action_ids = {}
        selected_by_cluster: dict[str, str] = {}
        for cluster_id, members in by_cluster.items():
            if not members:
                continue
            decision = self.select(members, candidates)
            chosen = decision.selected
            # New/unobserved residuals cannot override the native branch.
            if chosen.native_rank != 0 and self.priority.adjustment(members[0], chosen.action_id) <= 0:
                chosen = candidates[0]
            cfg = dict(global_config)
            override: dict[str, Any] = {}
            if chosen.native_rank != 0:
                for key in self.config.override_whitelist:
                    if key in chosen.resulting_config and chosen.resulting_config[key] != global_config.get(key):
                        override[key] = chosen.resulting_config[key]
                        cfg[key] = chosen.resulting_config[key]
            self.cluster_configs[cluster_id] = cfg
            self.cluster_overrides[cluster_id] = override
            self.cluster_action_ids[cluster_id] = chosen.action_id
            selected_by_cluster[cluster_id] = chosen.action_id
            for q in members:
                h = int(hashlib.sha256(f"{seed}:{round_id}:{q}".encode()).hexdigest()[:8], 16) / 2**32
                if h < self.config.control_fraction:
                    self.control_queries.add(q)
                elif h < self.config.control_fraction + self.config.exploration_fraction:
                    self.exploration_queries.add(q)
                chosen_for_q = candidates[0] if q in self.control_queries else (candidates[min(1, len(candidates)-1)] if q in self.exploration_queries and candidates else chosen)
                q_override = {}
                if q not in self.control_queries:
                    for key in self.config.override_whitelist:
                        if key in chosen_for_q.resulting_config and chosen_for_q.resulting_config[key] != global_config.get(key):
                            q_override[key] = chosen_for_q.resulting_config[key]
                self.query_overrides[q] = q_override
                self.query_action_ids[q] = chosen_for_q.action_id
                self.pending[q] = PendingAction(
                    action_id=chosen_for_q.action_id,
                    selected_round=int(round_id),
                    baseline_score=float(baseline_scores[q]),
                    posterior=self.priority.posterior(q),
                )
                self._trace_buffer.append({
                    "event": "routing_selection", "round_id": int(round_id),
                    "query_id": q, "cluster_id": cluster_id,
                    "assignment_type": ("control" if q in self.control_queries else "exploration" if q in self.exploration_queries else "routed"),
                    "selected_action_id": chosen_for_q.action_id,
                    "cluster_action_id": chosen.action_id,
                    "posterior": self.priority.posterior(q),
                    "revision": self.revision,
                })
        return {"selected_by_cluster": selected_by_cluster, "control_n": len(self.control_queries),
                "exploration_n": len(self.exploration_queries)}

    def route(self, query_id: str, global_config: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        q = str(query_id)
        post = self.priority.posterior(q)
        cluster_id, confidence = max(post.items(), key=lambda x: x[1])
        is_control = q in self.control_queries
        is_exploration = q in self.exploration_queries
        routed = confidence >= self.config.routing_confidence_threshold and not is_control
        # Materialize from the current global snapshot on every call. Stored
        # cluster state is a sparse diff, never a stale full configuration.
        cfg = dict(global_config)
        if routed:
            cfg.update(self.query_overrides.get(q) or self.cluster_overrides.get(cluster_id) or {})
        assignment_type = ("control" if is_control else "exploration" if is_exploration else "routed" if routed else "global_fallback")
        return cfg, {"cluster_id": cluster_id, "posterior": post, "confidence": confidence,
                     "assignment_type": assignment_type,
                     "action_id": self.query_action_ids.get(q, self.cluster_action_ids.get(cluster_id, "native:global"))}

    def resolve_feedback(
        self,
        query_id: str,
        *,
        round_id: int,
        score: float,
        observation_id: str,
    ) -> bool:
        if observation_id in self.consumed_observation_ids:
            return False
        query_id = str(query_id)
        pending = self.pending.get(query_id)
        if pending is None:
            raise ValueError(f"no pending action for query {query_id}")
        if int(round_id) <= pending.selected_round:
            raise ValueError("feedback must come from a later round than selection")
        score = float(score)
        if not math.isfinite(score):
            raise ValueError("score must be finite")
        response = score - pending.baseline_score
        posterior_before = self.priority.posterior(query_id)
        self.profiles.setdefault(query_id, {}).setdefault(pending.action_id, []).append(response)
        self.priority.observe(
            query_id, pending.action_id, response, posterior=pending.posterior,
        )
        del self.pending[query_id]
        self.consumed_observation_ids.add(observation_id)
        self.resolved_observations += 1
        self._update_query_posterior(query_id)
        posterior_after = self.priority.posterior(query_id)
        event = {
            "event": "feedback",
            "round_id": int(round_id),
            "query_id": query_id,
            "observation_id": observation_id,
            "action_id": pending.action_id,
            "selected_round": pending.selected_round,
            "baseline_score": pending.baseline_score,
            "score": score,
            "response": response,
            "posterior_before": posterior_before,
            "posterior_after": posterior_after,
            "revision": self.revision,
        }
        self._trace_buffer.append(event)
        self.feedback_history.append(event)
        self.maybe_evolve_structure()
        return True

    def maybe_evolve_structure(self) -> bool:
        """Run split/merge only after the current pending feedback batch ends."""
        interval = self.config.structure_interval
        if interval <= 0 or self.pending:
            return False
        if self.resolved_observations - self.last_structure_check_observations < interval:
            return False
        self.last_structure_check_observations = self.resolved_observations
        return self.evolve_structure()

    def evolve_structure(self) -> bool:
        assignments = {
            query_id: max(posterior, key=posterior.get)
            for query_id in self.profiles
            for posterior in [self.priority.posterior(query_id)]
        }
        if not assignments:
            return False
        result = ClusterStructureLearner(self.config.structure).evolve(
            profiles=self.profiles, assignments=assignments,
        )
        if not result.changed:
            return False
        cluster_ids = sorted(set(result.assignments.values()))
        posteriors = {
            query_id: {
                cluster_id: 1.0 if cluster_id == result.assignments[query_id] else 0.0
                for cluster_id in cluster_ids
            }
            for query_id in result.assignments
        }
        self.priority.replace_structure(
            cluster_ids=cluster_ids,
            query_posteriors=posteriors,
            observations=self.profiles,
        )
        self.revision += 1
        self.structure_audit.extend({**row, "revision": self.revision} for row in result.audit)
        return True

    def _update_query_posterior(self, query_id: str) -> None:
        if len(self.priority.cluster_ids) == 1:
            self.priority.set_posterior(query_id, {self.priority.cluster_ids[0]: 1.0})
            return
        profile = {
            action_id: sum(values) / len(values)
            for action_id, values in self.profiles.get(query_id, {}).items()
            if values
        }
        logits: dict[str, float] = {}
        for cluster_id in self.priority.cluster_ids:
            distances = []
            for action_id, value in profile.items():
                stats = self.priority._effects.get((cluster_id, action_id))
                if stats is not None and stats.weight > 0:
                    distances.append(abs(value - stats.mean))
            distance = sum(distances) / len(distances) if distances else 1.0
            logits[cluster_id] = -distance / max(self.config.posterior_temperature, 1e-9)
        peak = max(logits.values())
        weights = {cluster_id: math.exp(value - peak) for cluster_id, value in logits.items()}
        self.priority.set_posterior(query_id, weights)

    def persist(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
        try:
            with os.fdopen(fd, "w") as handle:
                json.dump(payload, handle, sort_keys=True, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def append_trace(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a") as handle:
            for row in self._trace_buffer:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        self._trace_buffer.clear()

    def summary(self) -> dict[str, Any]:
        counts = {cluster_id: 0 for cluster_id in self.priority.cluster_ids}
        for query_id in self.profiles:
            posterior = self.priority.posterior(query_id)
            counts[max(posterior, key=posterior.get)] += 1
        selections = self.selection_history
        feedback = self.feedback_history
        return {
            "schema_version": self.SCHEMA_VERSION,
            "revision": self.revision,
            "cluster_count": len(self.priority.cluster_ids),
            "cluster_ids": list(self.priority.cluster_ids),
            "cluster_query_counts": counts,
            "profiled_queries": len(self.profiles),
            "pending_queries": len(self.pending),
            "resolved_observations": self.resolved_observations,
            "last_structure_check_observations": (
                self.last_structure_check_observations
            ),
            "latest_structure_event": (
                self.structure_audit[-1] if self.structure_audit else None
            ),
            "structure_audit": self.structure_audit,
            "recent_selection_events": selections[-20:],
            "recent_feedback_events": feedback[-20:],
            "cluster_action_ids": dict(self.cluster_action_ids),
            "cluster_overrides": self.cluster_overrides,
            "query_overrides": self.query_overrides,
            "control_queries": len(self.control_queries),
            "exploration_queries": len(self.exploration_queries),
        }

    def round_decision_summary(self, round_id: int) -> dict[str, Any]:
        """Summarize how cluster affected action choice for one round."""
        rows = [r for r in self.selection_history if r.get("round_id") == int(round_id)]
        if not rows:
            return {"round": int(round_id), "selection_events": 0, "selected_actions": [], "cluster_overrode_native": False}
        selected = []
        overridden = False
        for row in rows:
            candidates = row.get("candidates") or []
            native = candidates[0].get("action_id") if candidates else None
            action = row.get("selected_action_id")
            did_override = bool(native and action != native)
            overridden = overridden or did_override
            selected.append({
                "action_id": action,
                "native_action_id": native,
                "cluster_overrode_native": did_override,
                "cluster_adjustment": next((c.get("cluster_adjustment", 0.0) for c in candidates if c.get("action_id") == action), 0.0),
                "posterior": row.get("posterior", {}),
            })
        return {
            "round": int(round_id),
            "selection_events": len(rows),
            "selected_actions": selected,
            "cluster_overrode_native": overridden,
            "cluster_revision": self.revision,
        }

    def persist_summary(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
        try:
            with os.fdopen(fd, "w") as handle:
                json.dump(self.summary(), handle, sort_keys=True, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def to_dict(self) -> dict[str, Any]:
        config = asdict(self.config)
        return {
            "schema_version": self.SCHEMA_VERSION,
            "config": config,
            "priority": self.priority.to_dict(),
            "profiles": self.profiles,
            "pending": {
                query_id: asdict(pending) for query_id, pending in sorted(self.pending.items())
            },
            "consumed_observation_ids": sorted(self.consumed_observation_ids),
            "structure_audit": self.structure_audit,
            "revision": self.revision,
            "resolved_observations": self.resolved_observations,
            "last_structure_check_observations": self.last_structure_check_observations,
            "trace_buffer": self._trace_buffer,
            "selection_history": self.selection_history,
            "feedback_history": self.feedback_history,
            "cluster_configs": self.cluster_configs,
            "cluster_overrides": self.cluster_overrides,
            "query_overrides": self.query_overrides,
            "query_action_ids": self.query_action_ids,
            "cluster_action_ids": self.cluster_action_ids,
            "control_queries": sorted(self.control_queries),
            "exploration_queries": sorted(self.exploration_queries),
        }

    @classmethod
    def restore(cls, path: str | Path) -> ClusterEvolutionRuntime:
        with Path(path).open() as handle:
            data = json.load(handle)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClusterEvolutionRuntime:
        if int(data.get("schema_version", 0)) != cls.SCHEMA_VERSION:
            raise ValueError("unsupported cluster runtime schema")
        config_data = dict(data["config"])
        config_data["structure"] = StructureConfig(**config_data["structure"])
        runtime = cls(RuntimeConfig(**config_data))
        runtime.priority = ClusterPriorityModel.from_dict(data["priority"])
        runtime.profiles = {
            str(query_id): {
                str(action_id): [float(value) for value in values]
                for action_id, values in actions.items()
            }
            for query_id, actions in (data.get("profiles") or {}).items()
        }
        runtime.pending = {
            str(query_id): PendingAction(**pending)
            for query_id, pending in (data.get("pending") or {}).items()
        }
        runtime.consumed_observation_ids = set(data.get("consumed_observation_ids") or [])
        runtime.structure_audit = list(data.get("structure_audit") or [])
        runtime.revision = int(data.get("revision", 0))
        runtime.resolved_observations = int(data.get("resolved_observations", 0))
        runtime.last_structure_check_observations = int(
            data.get("last_structure_check_observations", 0)
        )
        runtime._trace_buffer = list(data.get("trace_buffer") or [])
        runtime.selection_history = list(data.get("selection_history") or [])
        runtime.feedback_history = list(data.get("feedback_history") or [])
        runtime.cluster_configs = {str(k): dict(v) for k, v in (data.get("cluster_configs") or {}).items()}
        runtime.cluster_overrides = {str(k): dict(v) for k, v in (data.get("cluster_overrides") or {}).items()}
        runtime.query_overrides = {str(k): dict(v) for k, v in (data.get("query_overrides") or {}).items()}
        runtime.query_action_ids = {str(k): str(v) for k, v in (data.get("query_action_ids") or {}).items()}
        if not runtime.cluster_overrides:
            # Migrate v2.0 states by treating only whitelist differences from
            # the stored global-like snapshot as provisional overrides.
            runtime.cluster_overrides = {str(k): {} for k in runtime.cluster_configs}
        runtime.cluster_action_ids = {str(k): str(v) for k, v in (data.get("cluster_action_ids") or {}).items()}
        runtime.control_queries = set(data.get("control_queries") or [])
        runtime.exploration_queries = set(data.get("exploration_queries") or [])
        return runtime
