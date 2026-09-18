"""Chronological controller and durable state for cluster self-evolution."""

from __future__ import annotations

import json
import hashlib
import logging
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .cluster_candidates import ActionCandidate
from .cluster_priority import ClusterPriorityModel, PriorityDecision
from .cluster_structure import ClusterStructureLearner, StructureConfig


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RuntimeConfig:
    override_margin: float = 0.01
    shrinkage_kappa: float = 8.0
    lcb_z: float = 1.645
    prior_std: float = 0.05
    posterior_temperature: float = 0.05
    structure_interval: int = 50
    structure_observation_fraction: float = 0.5
    min_effect_support: float = 20.0
    effect_window_rounds: int = 2
    require_same_global_config: bool = True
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
    global_config_fingerprint: str | None = None


@dataclass(frozen=True)
class EffectObservation:
    query_id: str
    action_id: str
    response: float
    round_id: int
    global_config_fingerprint: str | None


class ClusterEvolutionRuntime:
    SCHEMA_VERSION = 1

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        self.config = config or RuntimeConfig()
        self.priority = ClusterPriorityModel(
            override_margin=self.config.override_margin,
            shrinkage_kappa=self.config.shrinkage_kappa,
            lcb_z=self.config.lcb_z,
            prior_std=self.config.prior_std,
            min_effect_support=self.config.min_effect_support,
        )
        self.profiles: dict[str, dict[str, list[float]]] = {}
        self.structure_profiles: dict[str, dict[str, list[float]]] = {}
        self.effect_observations: list[EffectObservation] = []
        self.pending: dict[str, PendingAction] = {}
        self.consumed_observation_ids: set[str] = set()
        self.structure_audit: list[dict[str, Any]] = []
        self.revision = 0
        self.resolved_observations = 0
        self.last_structure_check_observations = 0
        self.last_structure_change_round: int | None = None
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
        self.query_selection_details: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _config_fingerprint(config: Mapping[str, Any] | None) -> str | None:
        if config is None:
            return None
        payload = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(payload.encode()).hexdigest()

    def _dataset_role(self, observation_id: str) -> str:
        fraction = min(max(self.config.structure_observation_fraction, 0.0), 1.0)
        value = int(hashlib.sha256(str(observation_id).encode()).hexdigest()[:8], 16) / 2**32
        return "structure" if value < fraction else "effect"

    def _candidate_override(
        self,
        candidate: ActionCandidate,
        global_config: Mapping[str, Any],
    ) -> dict[str, Any]:
        return {
            key: deepcopy(candidate.resulting_config[key])
            for key in self.config.override_whitelist
            if key in candidate.resulting_config
            and candidate.resulting_config[key] != global_config.get(key)
        }

    def _rebuild_effects(
        self,
        *,
        round_id: int,
        global_config: Mapping[str, Any],
    ) -> None:
        fingerprint = self._config_fingerprint(global_config)
        self.priority._effects = {}
        for observation in self.effect_observations:
            if int(round_id) - observation.round_id > self.config.effect_window_rounds:
                continue
            if observation.round_id > int(round_id):
                continue
            if (
                self.config.require_same_global_config
                and observation.global_config_fingerprint != fingerprint
            ):
                continue
            self.priority.observe(
                observation.query_id,
                observation.action_id,
                observation.response,
                posterior=self.priority.posterior(observation.query_id),
            )

    def select_for_global_config(
        self,
        query_ids: Sequence[str],
        candidates: Sequence[ActionCandidate],
        *,
        round_id: int,
        global_config: Mapping[str, Any],
    ) -> PriorityDecision:
        self._rebuild_effects(round_id=round_id, global_config=global_config)
        return self.select(query_ids, candidates)

    @staticmethod
    def _candidate_trace(
        candidates: Sequence[ActionCandidate],
        decision: PriorityDecision,
        ineligible_reasons: Mapping[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        reasons = ineligible_reasons or {}
        return [
            {
                **candidate.to_dict(),
                "eligible": candidate.action_id not in reasons,
                "ineligible_reason": reasons.get(candidate.action_id),
                "cluster_adjustment": decision.adjustments.get(candidate.action_id),
                "final_score": decision.final_scores.get(candidate.action_id),
            }
            for candidate in candidates
        ]

    def selection_for_query(self, query_id: str) -> dict[str, Any] | None:
        detail = self.query_selection_details.get(str(query_id))
        return deepcopy(detail) if detail is not None else None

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
        global_config: Mapping[str, Any] | None = None,
    ) -> PriorityDecision:
        decision = (
            self.select_for_global_config(
                query_ids, candidates, round_id=round_id, global_config=global_config,
            )
            if global_config is not None
            else self.select(query_ids, candidates)
        )
        native = candidates[0]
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
                global_config_fingerprint=self._config_fingerprint(global_config),
            )
            posterior = self.priority.posterior(query_id)
            cluster_id = max(posterior, key=posterior.get)
            detail = {
                "round_id": int(round_id),
                "query_id": query_id,
                "native_without_cluster": {
                    "action_id": native.action_id,
                    "patch": deepcopy(native.patch),
                    "resulting_config": deepcopy(native.resulting_config),
                },
                "cluster_with_override": {
                    "cluster_id": cluster_id,
                    "posterior": posterior,
                    "assignment_type": "global_cluster",
                    "cluster_action_id": decision.selected.action_id,
                    "selected_action_id": decision.selected.action_id,
                    "override": deepcopy(decision.selected.patch),
                    "effective_config": deepcopy(decision.selected.resulting_config),
                },
                "feedback_attribution_action_id": decision.selected.action_id,
                "candidates": self._candidate_trace(candidates, decision),
            }
            self.query_selection_details[query_id] = detail
            self._trace_buffer.append({
                "event": "query_action_selection",
                **deepcopy(detail),
                "posterior": posterior,
                "selected_action_id": decision.selected.action_id,
                "revision": self.revision,
            })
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
        ids = [str(q) for q in query_ids]
        if not candidates:
            raise ValueError("at least one candidate is required")
        native = candidates[0]
        ineligible = [
            {"action_id": candidate.action_id, "reason": "no_executable_override"}
            for candidate in candidates[1:]
            if not self._candidate_override(candidate, global_config)
        ]
        eligible = [native] + [
            candidate for candidate in candidates[1:]
            if self._candidate_override(candidate, global_config)
        ]
        self._rebuild_effects(round_id=round_id, global_config=global_config)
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
        self.query_selection_details = {}
        selected_by_cluster: dict[str, str] = {}
        for cluster_id, members in by_cluster.items():
            if not members:
                continue
            decision = self.select(members, eligible)
            chosen = decision.selected
            cfg = dict(global_config)
            override = self._candidate_override(chosen, global_config)
            cfg.update(override)
            self.cluster_configs[cluster_id] = cfg
            self.cluster_overrides[cluster_id] = override
            self.cluster_action_ids[cluster_id] = chosen.action_id
            selected_by_cluster[cluster_id] = chosen.action_id
            for q in members:
                control_h = int(
                    hashlib.sha256(f"{seed}:control:{q}".encode()).hexdigest()[:8], 16
                ) / 2**32
                exploration_h = int(
                    hashlib.sha256(
                        f"{seed}:exploration:{round_id}:{q}".encode()
                    ).hexdigest()[:8], 16
                ) / 2**32
                if control_h < self.config.control_fraction:
                    self.control_queries.add(q)
                elif exploration_h < self.config.exploration_fraction:
                    self.exploration_queries.add(q)
                posterior = self.priority.posterior(q)
                confidence = max(posterior.values())
                if q in self.control_queries:
                    assignment_type = "control"
                    chosen_for_q = native
                elif confidence < self.config.routing_confidence_threshold:
                    assignment_type = "fallback"
                    chosen_for_q = native
                    self.exploration_queries.discard(q)
                elif q in self.exploration_queries and len(eligible) > 1:
                    assignment_type = "exploration"
                    chosen_for_q = eligible[1]
                else:
                    assignment_type = "routed"
                    chosen_for_q = chosen
                q_override = (
                    self._candidate_override(chosen_for_q, global_config)
                    if assignment_type in {"exploration", "routed"}
                    else {}
                )
                self.query_overrides[q] = q_override
                self.query_action_ids[q] = chosen_for_q.action_id
                self.pending[q] = PendingAction(
                    action_id=chosen_for_q.action_id,
                    selected_round=int(round_id),
                    baseline_score=float(baseline_scores[q]),
                    posterior=self.priority.posterior(q),
                    global_config_fingerprint=self._config_fingerprint(global_config),
                )
                detail = {
                    "round_id": int(round_id),
                    "query_id": q,
                    "native_without_cluster": {
                        "action_id": native.action_id,
                        "patch": deepcopy(native.patch),
                        "resulting_config": deepcopy(native.resulting_config),
                    },
                    "cluster_with_override": {
                        "cluster_id": cluster_id,
                        "posterior": posterior,
                        "assignment_type": assignment_type,
                        "cluster_action_id": chosen.action_id,
                        "selected_action_id": chosen_for_q.action_id,
                        "override": deepcopy(q_override),
                        "effective_config": {
                            **dict(global_config),
                            **deepcopy(q_override),
                        },
                    },
                    "feedback_attribution_action_id": chosen_for_q.action_id,
                    "candidates": self._candidate_trace(
                        candidates,
                        decision,
                        {row["action_id"]: row["reason"] for row in ineligible},
                    ),
                    "ineligible_candidates": deepcopy(ineligible),
                }
                self.query_selection_details[q] = detail
                self._trace_buffer.append({
                    "event": "routing_selection", "round_id": int(round_id),
                    "query_id": q, "cluster_id": cluster_id,
                    "assignment_type": assignment_type,
                    "selected_action_id": chosen_for_q.action_id,
                    "cluster_action_id": chosen.action_id,
                    "posterior": posterior,
                    "decision": deepcopy(detail),
                    "revision": self.revision,
                })
        return {"selected_by_cluster": selected_by_cluster, "control_n": len(self.control_queries),
                "exploration_n": len(self.exploration_queries)}

    def route(self, query_id: str, global_config: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        q = str(query_id)
        post = self.priority.posterior(q)
        cluster_id, confidence = max(post.items(), key=lambda x: x[1])
        selection = self.query_selection_details.get(q) or {}
        cluster_selection = selection.get("cluster_with_override") or {}
        assignment_type = cluster_selection.get("assignment_type")
        if assignment_type is None:
            assignment_type = "control" if q in self.control_queries else "fallback"
        if confidence < self.config.routing_confidence_threshold and assignment_type != "control":
            assignment_type = "fallback"
        routed = assignment_type in {"routed", "exploration"}
        # Materialize from the current global snapshot on every call. Stored
        # cluster state is a sparse diff, never a stale full configuration.
        cfg = dict(global_config)
        override = (
            self.query_overrides[q]
            if q in self.query_overrides
            else self.cluster_overrides.get(cluster_id, {})
        )
        if routed:
            cfg.update(override)
        native = selection.get("native_without_cluster") or {}
        selected_action_id = self.query_action_ids.get(
            q, self.cluster_action_ids.get(cluster_id, "native:global")
        )
        if not routed:
            selected_action_id = native.get("action_id", "native:global")
            self.query_action_ids[q] = selected_action_id
            self.query_overrides[q] = {}
            pending = self.pending.get(q)
            if pending is not None and pending.action_id != selected_action_id:
                self.pending[q] = PendingAction(
                    action_id=selected_action_id,
                    selected_round=pending.selected_round,
                    baseline_score=pending.baseline_score,
                    posterior=pending.posterior,
                    global_config_fingerprint=pending.global_config_fingerprint,
                )
            if cluster_selection:
                cluster_selection["assignment_type"] = assignment_type
                cluster_selection["selected_action_id"] = selected_action_id
                cluster_selection["override"] = {}
                cluster_selection["effective_config"] = dict(global_config)
                selection["feedback_attribution_action_id"] = selected_action_id
        return cfg, {
            "cluster_id": cluster_id,
            "posterior": post,
            "confidence": confidence,
            "assignment_type": assignment_type,
            "action_id": selected_action_id,
            "native_action_id": native.get("action_id", "native:global"),
            "selected_action_id": selected_action_id,
            "global_config_without_cluster": dict(global_config),
            "effective_config_with_cluster": deepcopy(cfg),
            "applied_override": (
                deepcopy(override)
                if routed else {}
            ),
            "selection_round": selection.get("round_id"),
        }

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
        dataset_role = self._dataset_role(observation_id)
        target_profiles = (
            self.structure_profiles if dataset_role == "structure" else self.profiles
        )
        target_profiles.setdefault(query_id, {}).setdefault(
            pending.action_id, []
        ).append(response)
        if dataset_role == "effect":
            self.effect_observations.append(EffectObservation(
                query_id=query_id,
                action_id=pending.action_id,
                response=response,
                round_id=int(round_id),
                global_config_fingerprint=pending.global_config_fingerprint,
            ))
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
            "dataset_role": dataset_role,
            "global_config_fingerprint": pending.global_config_fingerprint,
            "posterior_before": posterior_before,
            "posterior_after": posterior_after,
            "revision": self.revision,
        }
        self._trace_buffer.append(event)
        self.feedback_history.append(event)
        try:
            self.maybe_evolve_structure(round_id=round_id)
        except Exception:
            logger.exception(
                "Cluster structure evolution failed; feedback remains committed"
            )
        return True

    def maybe_evolve_structure(self, *, round_id: int | None = None) -> bool:
        """Run split/merge only after the current pending feedback batch ends."""
        interval = self.config.structure_interval
        if interval <= 0 or self.pending:
            return False
        if self.resolved_observations - self.last_structure_check_observations < interval:
            return False
        cooldown = self.config.structure.split_cooldown_rounds
        if (
            round_id is not None
            and self.last_structure_change_round is not None
            and round_id - self.last_structure_change_round < cooldown
        ):
            return False
        self.last_structure_check_observations = self.resolved_observations
        return self.evolve_structure(round_id=round_id)

    def evolve_structure(self, *, round_id: int | None = None) -> bool:
        assignments = {
            query_id: max(posterior, key=posterior.get)
            for query_id in self.structure_profiles
            for posterior in [self.priority.posterior(query_id)]
        }
        if not assignments:
            return False
        result = ClusterStructureLearner(self.config.structure).evolve(
            profiles=self.structure_profiles, assignments=assignments,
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
            observations={},
        )
        self.revision += 1
        self.last_structure_change_round = round_id
        self.structure_audit.extend({**row, "revision": self.revision} for row in result.audit)
        return True

    def _update_query_posterior(self, query_id: str) -> None:
        if len(self.priority.cluster_ids) == 1:
            self.priority.set_posterior(query_id, {self.priority.cluster_ids[0]: 1.0})
            return
        profile = {
            action_id: sum(values) / len(values)
            for action_id, values in self.structure_profiles.get(query_id, {}).items()
            if values
        }
        assignments = {
            other: max(self.priority.posterior(other), key=self.priority.posterior(other).get)
            for other in self.structure_profiles
        }
        logits: dict[str, float] = {}
        for cluster_id in self.priority.cluster_ids:
            distances = []
            for action_id, value in profile.items():
                peer_values = [
                    response
                    for other, assigned in assignments.items()
                    if other != query_id and assigned == cluster_id
                    for response in self.structure_profiles.get(other, {}).get(action_id, [])
                ]
                if peer_values:
                    distances.append(abs(value - sum(peer_values) / len(peer_values)))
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
        profiled_query_ids = set(self.profiles) | set(self.structure_profiles)
        for query_id in profiled_query_ids:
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
            "profiled_queries": len(profiled_query_ids),
            "structure_profiled_queries": len(self.structure_profiles),
            "effect_profiled_queries": len(self.profiles),
            "effect_observations": len(self.effect_observations),
            "pending_queries": len(self.pending),
            "resolved_observations": self.resolved_observations,
            "last_structure_check_observations": (
                self.last_structure_check_observations
            ),
            "last_structure_change_round": self.last_structure_change_round,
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
            "structure_profiles": self.structure_profiles,
            "effect_observations": [
                asdict(observation) for observation in self.effect_observations
            ],
            "pending": {
                query_id: asdict(pending) for query_id, pending in sorted(self.pending.items())
            },
            "consumed_observation_ids": sorted(self.consumed_observation_ids),
            "structure_audit": self.structure_audit,
            "revision": self.revision,
            "resolved_observations": self.resolved_observations,
            "last_structure_check_observations": self.last_structure_check_observations,
            "last_structure_change_round": self.last_structure_change_round,
            "trace_buffer": self._trace_buffer,
            "selection_history": self.selection_history,
            "feedback_history": self.feedback_history,
            "cluster_configs": self.cluster_configs,
            "cluster_overrides": self.cluster_overrides,
            "query_overrides": self.query_overrides,
            "query_action_ids": self.query_action_ids,
            "query_selection_details": self.query_selection_details,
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
        runtime.priority.min_effect_support = runtime.config.min_effect_support
        runtime.profiles = {
            str(query_id): {
                str(action_id): [float(value) for value in values]
                for action_id, values in actions.items()
            }
            for query_id, actions in (data.get("profiles") or {}).items()
        }
        runtime.structure_profiles = {
            str(query_id): {
                str(action_id): [float(value) for value in values]
                for action_id, values in actions.items()
            }
            for query_id, actions in (data.get("structure_profiles") or {}).items()
        }
        runtime.effect_observations = [
            EffectObservation(
                query_id=str(row["query_id"]),
                action_id=str(row["action_id"]),
                response=float(row["response"]),
                round_id=int(row["round_id"]),
                global_config_fingerprint=row.get("global_config_fingerprint"),
            )
            for row in (data.get("effect_observations") or [])
        ]
        if "structure_profiles" not in data and "effect_observations" not in data:
            # Legacy states mixed split and effect data. Preserve those rows
            # only for structure so resumed runs cannot reuse the biased effects.
            runtime.structure_profiles = runtime.profiles
            runtime.profiles = {}
            runtime.priority._effects = {}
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
        last_change = data.get("last_structure_change_round")
        runtime.last_structure_change_round = (
            int(last_change) if last_change is not None else None
        )
        runtime._trace_buffer = list(data.get("trace_buffer") or [])
        runtime.selection_history = list(data.get("selection_history") or [])
        runtime.feedback_history = list(data.get("feedback_history") or [])
        runtime.cluster_configs = {str(k): dict(v) for k, v in (data.get("cluster_configs") or {}).items()}
        runtime.cluster_overrides = {str(k): dict(v) for k, v in (data.get("cluster_overrides") or {}).items()}
        runtime.query_overrides = {str(k): dict(v) for k, v in (data.get("query_overrides") or {}).items()}
        runtime.query_action_ids = {str(k): str(v) for k, v in (data.get("query_action_ids") or {}).items()}
        runtime.query_selection_details = {
            str(k): dict(v)
            for k, v in (data.get("query_selection_details") or {}).items()
        }
        if not runtime.cluster_overrides:
            # Migrate v2.0 states by treating only whitelist differences from
            # the stored global-like snapshot as provisional overrides.
            runtime.cluster_overrides = {str(k): {} for k in runtime.cluster_configs}
        runtime.cluster_action_ids = {str(k): str(v) for k, v in (data.get("cluster_action_ids") or {}).items()}
        runtime.control_queries = set(data.get("control_queries") or [])
        runtime.exploration_queries = set(data.get("exploration_queries") or [])
        return runtime
