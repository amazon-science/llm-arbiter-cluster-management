"""
Cluster State Registry — shared data structure for tracking cluster lifecycle.

All methods (baselines and LLM arbiter) use this to maintain and evolve cluster
state across temporal windows.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ClusterInfo:
    """State of a single cluster."""
    cluster_id: int
    centroid: np.ndarray  # Original/reference centroid (for cohesion drift measurement)
    member_count: int = 0
    cohesion_history: list[float] = field(default_factory=list)
    status: str = "active"  # active, retired
    created_window: int = 0
    retired_window: int | None = None
    label: str = ""
    live_centroid: np.ndarray | None = None  # Updated each window from current members (for merge similarity)

    @property
    def current_cohesion(self) -> float | None:
        return self.cohesion_history[-1] if self.cohesion_history else None

    @property
    def cohesion_z_score(self) -> float:
        """Z-score of latest cohesion vs history (higher = more degraded)."""
        if len(self.cohesion_history) < 3:
            return 0.0
        history = self.cohesion_history[:-1]
        mean = np.mean(history)
        std = np.std(history)
        if std < 1e-8:
            return 0.0
        return (self.cohesion_history[-1] - mean) / std


@dataclass
class DecisionRecord:
    """Records a lifecycle decision made by a method."""
    window: int
    action: str  # SPLIT, MERGE, RETIRE, CREATE, NO_ACTION
    target_cluster: int
    merge_with: int | None = None
    reasoning: str = ""          # the METHOD's rationale — for the LLM arbiter this is the LLM's own
                                 # per-cluster reasoning (not a generic execution string), for audit.
    create_pop_frac: float | None = None  # for CREATE only: fraction of the newly-created cluster's
                                 # members that belong to the intended emergent population (set when a
                                 # create_pop_mask is supplied). Used by evaluation for STRICT CREATE
                                 # matching (a CREATE counts only if it actually captured that population).


class ClusterRegistry:
    """
    Maintains the full state of the clustering system across windows.
    Used by all methods to track clusters, compute metrics, and record decisions.
    """

    def __init__(self, kmeans_model, initial_window: int = 0, cluster_labels: dict | None = None):
        self.clusters: dict[int, ClusterInfo] = {}
        self.decisions: list[DecisionRecord] = []
        self._next_id: int = 0

        # Initialize from KMeans model
        for i, centroid in enumerate(kmeans_model.cluster_centers_):
            label = cluster_labels.get(i, f"Cluster_{i}") if cluster_labels else f"Cluster_{i}"
            self.clusters[i] = ClusterInfo(
                cluster_id=i,
                centroid=centroid.copy(),
                created_window=initial_window,
                label=label,
            )
            self._next_id = i + 1

    @property
    def active_clusters(self) -> dict[int, ClusterInfo]:
        return {k: v for k, v in self.clusters.items() if v.status == "active"}

    @property
    def num_active(self) -> int:
        return len(self.active_clusters)

    @property
    def centroids(self) -> np.ndarray:
        """Return centroid matrix for active clusters (ordered by ID)."""
        active = self.active_clusters
        ids = sorted(active.keys())
        return np.array([active[i].centroid for i in ids])

    @property
    def live_centroids(self) -> np.ndarray:
        """Return live centroid matrix (current members) for active clusters.
        Falls back to original centroid if no live centroid yet."""
        active = self.active_clusters
        ids = sorted(active.keys())
        return np.array([
            active[i].live_centroid if active[i].live_centroid is not None else active[i].centroid
            for i in ids
        ])

    @property
    def active_ids(self) -> list[int]:
        return sorted(self.active_clusters.keys())

    def assign_sessions(self, features: np.ndarray) -> np.ndarray:
        """Assign feature vectors to nearest active cluster centroid."""
        centroids = self.centroids
        active_ids = self.active_ids

        # Compute distances to all active centroids
        dists = np.linalg.norm(features[:, None, :] - centroids[None, :, :], axis=2)
        nearest_idx = dists.argmin(axis=1)

        # Map back to cluster IDs
        assignments = np.array([active_ids[i] for i in nearest_idx])
        return assignments

    def update_stats(self, features: np.ndarray, assignments: np.ndarray, window: int):
        """Update cluster statistics after assignment."""
        for cid, info in self.active_clusters.items():
            mask = assignments == cid
            info.member_count = int(mask.sum())

            if info.member_count > 0:
                members = features[mask]
                # Cohesion measured against ORIGINAL centroid (detects drift)
                dists = np.linalg.norm(members - info.centroid, axis=1)
                cohesion = float(dists.mean())
                info.cohesion_history.append(cohesion)
                # Live centroid from current members (for merge similarity check)
                info.live_centroid = members.mean(axis=0)
            else:
                # No members this window — append previous or high value
                info.cohesion_history.append(
                    info.cohesion_history[-1] if info.cohesion_history else 0.0
                )

    def recompute_centroid(self, cluster_id: int, features: np.ndarray, assignments: np.ndarray):
        """Recompute centroid from current members."""
        mask = assignments == cluster_id
        if mask.sum() > 0:
            self.clusters[cluster_id].centroid = features[mask].mean(axis=0)

    def split_cluster(self, cluster_id: int, features: np.ndarray,
                      assignments: np.ndarray, window: int, reasoning: str | None = None) -> int:
        """Split a cluster into two using KMeans(k=2). Returns new cluster ID."""
        from sklearn.cluster import KMeans

        mask = assignments == cluster_id
        if mask.sum() < 4:
            return -1  # Can't split tiny cluster

        members = features[mask]
        km2 = KMeans(n_clusters=2, random_state=42, n_init=5)
        sub_labels = km2.fit_predict(members)

        # Keep larger group as original, smaller becomes new
        if (sub_labels == 0).sum() >= (sub_labels == 1).sum():
            keep_label, new_label = 0, 1
        else:
            keep_label, new_label = 1, 0

        # Update original cluster centroid
        self.clusters[cluster_id].centroid = km2.cluster_centers_[keep_label]

        # Create new cluster
        new_id = self._next_id
        self._next_id += 1
        self.clusters[new_id] = ClusterInfo(
            cluster_id=new_id,
            centroid=km2.cluster_centers_[new_label],
            created_window=window,
            label=f"Cluster_{new_id}",
        )

        self.decisions.append(DecisionRecord(
            window=window, action="SPLIT", target_cluster=cluster_id,
            reasoning=reasoning or f"Split C{cluster_id} into C{cluster_id} + C{new_id}",
        ))
        return new_id

    def merge_clusters(self, cluster_a: int, cluster_b: int,
                       features: np.ndarray, assignments: np.ndarray, window: int,
                       reasoning: str | None = None):
        """Merge cluster_b into cluster_a."""
        # Recompute centroid of merged cluster
        mask_a = assignments == cluster_a
        mask_b = assignments == cluster_b
        combined = features[mask_a | mask_b]
        if len(combined) > 0:
            self.clusters[cluster_a].centroid = combined.mean(axis=0)

        # Retire cluster_b
        self.clusters[cluster_b].status = "retired"
        self.clusters[cluster_b].retired_window = window

        self.decisions.append(DecisionRecord(
            window=window, action="MERGE", target_cluster=cluster_b,
            merge_with=cluster_a,
            reasoning=reasoning or f"Merged C{cluster_b} into C{cluster_a}",
        ))

    def retire_cluster(self, cluster_id: int, window: int, reasoning: str | None = None):
        """Mark a cluster as retired."""
        self.clusters[cluster_id].status = "retired"
        self.clusters[cluster_id].retired_window = window

        self.decisions.append(DecisionRecord(
            window=window, action="RETIRE", target_cluster=cluster_id,
            reasoning=reasoning or f"Retired C{cluster_id} due to inactivity",
        ))

    def create_cluster(self, centroid: np.ndarray, window: int,
                       reasoning: str | None = None, create_pop_frac: float | None = None) -> int:
        """Create a new cluster from a centroid.

        `create_pop_frac`: fraction of the new cluster's members that belong to the intended
        emergent population (for STRICT CREATE evaluation). None when no provenance was supplied.
        """
        new_id = self._next_id
        self._next_id += 1
        self.clusters[new_id] = ClusterInfo(
            cluster_id=new_id,
            centroid=centroid.copy(),
            created_window=window,
            label=f"Cluster_{new_id}",
        )

        self.decisions.append(DecisionRecord(
            window=window, action="CREATE", target_cluster=new_id,
            reasoning=reasoning or f"Created C{new_id} for new pattern",
            create_pop_frac=create_pop_frac,
        ))
        return new_id

    def get_decisions_summary(self) -> list[dict]:
        """Return decisions as list of dicts for evaluation."""
        return [
            {
                "window": d.window,
                "action": d.action,
                "target_cluster": d.target_cluster,
                "merge_with": d.merge_with,
                "reasoning": d.reasoning,
                "create_pop_frac": d.create_pop_frac,
            }
            for d in self.decisions
        ]
