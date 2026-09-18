"""Online cluster-conditioned residual priority model."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .cluster_candidates import ActionCandidate


@dataclass
class WeightedMoments:
    weight: float = 0.0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float, weight: float = 1.0) -> None:
        if weight <= 0:
            return
        total = self.weight + weight
        delta = value - self.mean
        self.mean += weight * delta / total
        self.m2 += weight * delta * (value - self.mean)
        self.weight = total

    @property
    def variance(self) -> float:
        return self.m2 / max(self.weight - 1.0, 1.0)

    def to_dict(self) -> dict[str, float]:
        return {"weight": self.weight, "mean": self.mean, "m2": self.m2}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WeightedMoments:
        return cls(
            weight=float(data.get("weight", 0.0)),
            mean=float(data.get("mean", 0.0)),
            m2=float(data.get("m2", 0.0)),
        )


@dataclass(frozen=True)
class PriorityDecision:
    selected: ActionCandidate
    posterior: dict[str, float]
    adjustments: dict[str, float]
    final_scores: dict[str, float]


@dataclass
class ClusterPriorityModel:
    override_margin: float = 0.01
    shrinkage_kappa: float = 8.0
    lcb_z: float = 1.645
    prior_std: float = 0.05
    min_effect_support: float = 0.0
    _cluster_ids: tuple[str, ...] = ("global",)
    _query_posteriors: dict[str, dict[str, float]] = field(default_factory=dict)
    _effects: dict[tuple[str, str], WeightedMoments] = field(default_factory=dict)

    @property
    def cluster_ids(self) -> tuple[str, ...]:
        return self._cluster_ids

    def posterior(self, query_id: str) -> dict[str, float]:
        stored = self._query_posteriors.get(str(query_id))
        if stored is not None:
            return dict(stored)
        if self._cluster_ids == ("global",):
            return {"global": 1.0}
        mass = 1.0 / len(self._cluster_ids)
        return {cluster_id: mass for cluster_id in self._cluster_ids}

    def set_posterior(self, query_id: str, posterior: Mapping[str, float]) -> None:
        self._query_posteriors[str(query_id)] = self._validate_posterior(posterior)

    def observe(
        self,
        query_id: str,
        action_id: str,
        response: float,
        *,
        posterior: Mapping[str, float] | None = None,
    ) -> None:
        if not isinstance(response, (int, float)) or isinstance(response, bool) or not math.isfinite(response):
            raise ValueError("response must be finite")
        distribution = (
            self._validate_posterior(posterior)
            if posterior is not None
            else self.posterior(query_id)
        )
        for cluster_id, probability in distribution.items():
            if probability <= 0:
                continue
            stats = self._effects.setdefault((cluster_id, str(action_id)), WeightedMoments())
            stats.update(float(response), probability)

    def lower_confidence_bound(self, cluster_id: str, action_id: str) -> float:
        stats = self._effects.get((cluster_id, action_id))
        if stats is None or stats.weight < self.min_effect_support:
            return 0.0
        standard_deviation = max(math.sqrt(max(stats.variance, 0.0)), self.prior_std)
        standard_error = standard_deviation / math.sqrt(stats.weight)
        return stats.mean - self.lcb_z * standard_error

    def adjustment(self, query_id: str, action_id: str) -> float:
        total = 0.0
        for cluster_id, probability in self.posterior(query_id).items():
            stats = self._effects.get((cluster_id, action_id))
            if stats is None or stats.weight < self.min_effect_support:
                continue
            shrinkage = stats.weight / (stats.weight + self.shrinkage_kappa)
            total += probability * shrinkage * self.lower_confidence_bound(cluster_id, action_id)
        return total

    def select(
        self,
        query_id: str,
        candidates: Sequence[ActionCandidate],
    ) -> PriorityDecision:
        if not candidates:
            raise ValueError("at least one candidate is required")
        adjustments = {
            candidate.action_id: self.adjustment(query_id, candidate.action_id)
            for candidate in candidates
        }
        scores = {
            candidate.action_id: candidate.native_score + adjustments[candidate.action_id]
            for candidate in candidates
        }
        selected = max(
            candidates,
            key=lambda candidate: (
                scores[candidate.action_id],
                -candidate.native_rank,
                candidate.action_id,
            ),
        )
        return PriorityDecision(
            selected=selected,
            posterior=self.posterior(query_id),
            adjustments=adjustments,
            final_scores=scores,
        )

    def replace_clusters_for_test(
        self,
        *,
        cluster_ids: tuple[str, ...],
        query_posteriors: Mapping[str, Mapping[str, float]],
    ) -> None:
        if not cluster_ids:
            raise ValueError("cluster_ids cannot be empty")
        self._cluster_ids = tuple(cluster_ids)
        self._query_posteriors = {}
        for query_id, posterior in query_posteriors.items():
            self.set_posterior(query_id, posterior)

    def replace_structure(
        self,
        *,
        cluster_ids: Sequence[str],
        query_posteriors: Mapping[str, Mapping[str, float]],
        observations: Mapping[str, Mapping[str, Sequence[float]]],
    ) -> None:
        """Replace cluster structure and rebuild effects from raw profiles."""
        ids = tuple(sorted(str(cluster_id) for cluster_id in cluster_ids))
        if not ids:
            raise ValueError("cluster_ids cannot be empty")
        self._cluster_ids = ids
        self._query_posteriors = {}
        self._effects = {}
        for query_id, posterior in query_posteriors.items():
            self.set_posterior(query_id, posterior)
        for query_id, actions in observations.items():
            posterior = self.posterior(query_id)
            for action_id, responses in actions.items():
                for response in responses:
                    self.observe(query_id, action_id, float(response), posterior=posterior)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "override_margin": self.override_margin,
            "shrinkage_kappa": self.shrinkage_kappa,
            "lcb_z": self.lcb_z,
            "prior_std": self.prior_std,
            "min_effect_support": self.min_effect_support,
            "cluster_ids": list(self._cluster_ids),
            "query_posteriors": {
                query_id: dict(sorted(posterior.items()))
                for query_id, posterior in sorted(self._query_posteriors.items())
            },
            "effects": [
                {
                    "cluster_id": cluster_id,
                    "action_id": action_id,
                    **stats.to_dict(),
                }
                for (cluster_id, action_id), stats in sorted(self._effects.items())
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClusterPriorityModel:
        if int(data.get("schema_version", 0)) != 1:
            raise ValueError("unsupported cluster priority schema")
        model = cls(
            override_margin=float(data["override_margin"]),
            shrinkage_kappa=float(data["shrinkage_kappa"]),
            lcb_z=float(data["lcb_z"]),
            prior_std=float(data["prior_std"]),
            min_effect_support=float(data.get("min_effect_support", 0.0)),
            _cluster_ids=tuple(str(item) for item in data["cluster_ids"]),
        )
        for query_id, posterior in (data.get("query_posteriors") or {}).items():
            model.set_posterior(query_id, posterior)
        for row in data.get("effects") or []:
            model._effects[(str(row["cluster_id"]), str(row["action_id"]))] = WeightedMoments.from_dict(row)
        return model

    def _validate_posterior(self, posterior: Mapping[str, float]) -> dict[str, float]:
        values = {str(key): float(value) for key, value in posterior.items()}
        if set(values) != set(self._cluster_ids):
            raise ValueError("posterior keys must exactly match current clusters")
        if any(not math.isfinite(value) or value < 0 for value in values.values()):
            raise ValueError("posterior probabilities must be finite and nonnegative")
        total = sum(values.values())
        if total <= 0:
            raise ValueError("posterior must have positive mass")
        return {cluster_id: values[cluster_id] / total for cluster_id in self._cluster_ids}
