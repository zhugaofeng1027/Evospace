"""Conservative online split/merge for sparse action-response profiles."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import mean, median


@dataclass(frozen=True)
class StructureConfig:
    min_queries_per_child: int = 50
    min_action_support: int = 20
    min_mae_improvement: float = 0.005
    min_effect_gap: float = 0.03
    bootstrap_rounds: int = 50
    min_stability: float = 0.8
    merge_effect_tolerance: float = 0.01
    random_seed: int = 0
    max_clusters: int = 4
    split_cooldown_rounds: int = 2


@dataclass(frozen=True)
class StructureResult:
    assignments: dict[str, str]
    changed: bool
    audit: list[dict] = field(default_factory=list)


def _query_means(profile: Mapping[str, Sequence[float]]) -> dict[str, float]:
    return {
        action_id: mean(float(value) for value in values)
        for action_id, values in profile.items()
        if values
    }


class ClusterStructureLearner:
    """Discover response scopes without an external cluster target."""

    def __init__(self, config: StructureConfig | None = None) -> None:
        self.config = config or StructureConfig()

    def evolve(
        self,
        *,
        profiles: Mapping[str, Mapping[str, Sequence[float]]],
        assignments: Mapping[str, str],
        allow_splits: bool = True,
    ) -> StructureResult:
        current = {str(query_id): str(cluster_id) for query_id, cluster_id in assignments.items()}
        audit: list[dict] = []
        changed = False

        for cluster_id in sorted(set(current.values())):
            if not allow_splits or len(set(current.values())) >= self.config.max_clusters:
                break
            members = sorted(query_id for query_id, assigned in current.items() if assigned == cluster_id)
            proposal = self._best_split(cluster_id, members, profiles)
            if proposal is None:
                continue
            left, right, details = proposal
            for query_id in left:
                current[query_id] = f"{cluster_id}.0"
            for query_id in right:
                current[query_id] = f"{cluster_id}.1"
            audit.append({"decision": "split", "parent": cluster_id, **details})
            changed = True

        merged, merge_audit = self._merge_equivalent(profiles, current)
        if merge_audit:
            current = merged
            audit.extend(merge_audit)
            changed = True
        capped, cap_audit = self._merge_to_cap(profiles, current)
        if cap_audit:
            current = capped
            audit.extend(cap_audit)
            changed = True
        return StructureResult(assignments=current, changed=changed, audit=audit)

    def _merge_to_cap(
        self,
        profiles: Mapping[str, Mapping[str, Sequence[float]]],
        assignments: dict[str, str],
    ) -> tuple[dict[str, str], list[dict]]:
        current = dict(assignments)
        audit: list[dict] = []
        while len(set(current.values())) > self.config.max_clusters:
            clusters = sorted(set(current.values()))
            sizes = {
                cluster_id: sum(value == cluster_id for value in current.values())
                for cluster_id in clusters
            }
            pairs = []
            for index, left in enumerate(clusters):
                for right in clusters[index + 1:]:
                    distances = self._cluster_effect_distances(
                        profiles, current, left, right,
                    )
                    distance = max(distances.values()) if distances else float("inf")
                    pairs.append((distance, sizes[left] + sizes[right], left, right))
            _, _, left, right = min(pairs)
            target = min(left, right)
            for query_id, cluster_id in list(current.items()):
                if cluster_id in {left, right}:
                    current[query_id] = target
            audit.append({
                "decision": "merge_cap",
                "clusters": [left, right],
                "result": target,
                "max_clusters": self.config.max_clusters,
            })
        return current, audit

    def _best_split(
        self,
        cluster_id: str,
        members: list[str],
        profiles: Mapping[str, Mapping[str, Sequence[float]]],
    ) -> tuple[list[str], list[str], dict] | None:
        if len(members) < 2 * self.config.min_queries_per_child:
            return None
        means = {query_id: _query_means(profiles.get(query_id, {})) for query_id in members}
        actions = sorted({action for values in means.values() for action in values})
        best = None
        for action_id in actions:
            values = [(query_id, row[action_id]) for query_id, row in means.items() if action_id in row]
            if len(values) < max(self.config.min_action_support, 2 * self.config.min_queries_per_child):
                continue
            threshold = median(value for _, value in values)
            left = sorted(query_id for query_id, value in values if value <= threshold)
            right = sorted(query_id for query_id, value in values if value > threshold)
            unsupported = sorted(set(members) - set(left) - set(right))
            for query_id in unsupported:
                (left if len(left) <= len(right) else right).append(query_id)
            if min(len(left), len(right)) < self.config.min_queries_per_child:
                continue
            left_effects = [
                means[q][action_id] for q in left if action_id in means[q]
            ]
            right_effects = [
                means[q][action_id] for q in right if action_id in means[q]
            ]
            if not left_effects or not right_effects:
                continue
            effect_gap = abs(
                mean(left_effects) - mean(right_effects)
            )
            if effect_gap < self.config.min_effect_gap:
                continue
            parent_mae = self._loo_mae(members, {query_id: cluster_id for query_id in members}, means)
            child_labels = {query_id: "left" if query_id in left else "right" for query_id in members}
            child_mae = self._loo_mae(members, child_labels, means)
            improvement = parent_mae - child_mae
            if improvement < self.config.min_mae_improvement:
                continue
            stability = self._bootstrap_stability(values, threshold)
            if stability < self.config.min_stability:
                continue
            score = (improvement, effect_gap, action_id)
            if best is None or score > best[0]:
                best = (score, left, right, {
                    "action_id": action_id,
                    "effect_gap": effect_gap,
                    "parent_loo_mae": parent_mae,
                    "child_loo_mae": child_mae,
                    "mae_improvement": improvement,
                    "stability": stability,
                    "left_size": len(left),
                    "right_size": len(right),
                })
        if best is None:
            return None
        return best[1], best[2], best[3]

    @staticmethod
    def _loo_mae(
        members: Sequence[str],
        labels: Mapping[str, str],
        means: Mapping[str, Mapping[str, float]],
    ) -> float:
        errors: list[float] = []
        for query_id in members:
            label = labels[query_id]
            for action_id, actual in means[query_id].items():
                peers = [
                    means[other][action_id]
                    for other in members
                    if other != query_id
                    and labels[other] == label
                    and action_id in means[other]
                ]
                if peers:
                    errors.append(abs(actual - mean(peers)))
        return mean(errors) if errors else float("inf")

    def _bootstrap_stability(
        self,
        values: Sequence[tuple[str, float]],
        base_threshold: float,
    ) -> float:
        if self.config.bootstrap_rounds <= 0:
            return 1.0
        ordered = sorted(values)
        base = {query_id: value <= base_threshold for query_id, value in ordered}
        rng = random.Random(self.config.random_seed)
        agreements: list[float] = []
        numeric = [value for _, value in ordered]
        for _ in range(self.config.bootstrap_rounds):
            threshold = median(rng.choice(numeric) for _ in numeric)
            sampled = {query_id: value <= threshold for query_id, value in ordered}
            direct = mean(base[q] == sampled[q] for q, _ in ordered)
            flipped = mean(base[q] != sampled[q] for q, _ in ordered)
            agreements.append(max(direct, flipped))
        return mean(agreements)

    def _merge_equivalent(
        self,
        profiles: Mapping[str, Mapping[str, Sequence[float]]],
        assignments: dict[str, str],
    ) -> tuple[dict[str, str], list[dict]]:
        current = dict(assignments)
        audit: list[dict] = []
        while True:
            clusters = sorted(set(current.values()))
            merged = False
            for index, left in enumerate(clusters):
                for right in clusters[index + 1:]:
                    distances = self._cluster_effect_distances(profiles, current, left, right)
                    if not distances or max(distances.values()) > self.config.merge_effect_tolerance:
                        continue
                    target = min(left, right)
                    for query_id, cluster_id in list(current.items()):
                        if cluster_id in {left, right}:
                            current[query_id] = target
                    audit.append({
                        "decision": "merge",
                        "clusters": [left, right],
                        "result": target,
                        "max_effect_distance": max(distances.values()),
                        "actions_compared": sorted(distances),
                    })
                    merged = True
                    break
                if merged:
                    break
            if not merged:
                return current, audit

    def _cluster_effect_distances(
        self,
        profiles: Mapping[str, Mapping[str, Sequence[float]]],
        assignments: Mapping[str, str],
        left: str,
        right: str,
    ) -> dict[str, float]:
        per_cluster: dict[str, dict[str, list[float]]] = {left: {}, right: {}}
        for query_id, cluster_id in assignments.items():
            if cluster_id not in per_cluster:
                continue
            for action_id, value in _query_means(profiles.get(query_id, {})).items():
                per_cluster[cluster_id].setdefault(action_id, []).append(value)
        distances = {}
        for action_id in sorted(set(per_cluster[left]) & set(per_cluster[right])):
            left_values = per_cluster[left][action_id]
            right_values = per_cluster[right][action_id]
            if min(len(left_values), len(right_values)) < self.config.min_action_support:
                continue
            distances[action_id] = abs(mean(left_values) - mean(right_values))
        return distances
