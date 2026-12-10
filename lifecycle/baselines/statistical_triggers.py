"""
Baseline: Statistical Triggers (Pattnayak-style) — Z-score based lifecycle decisions.

Rules:
- SPLIT: If cluster cohesion Z-score >= 2.0, split via KMeans(k=2)
- MERGE: If two active cluster centroids have cosine similarity > 0.92, merge
- RETIRE: If cluster receives 0 members for 2+ consecutive windows, retire
- CREATE: If >10% of sessions are farther than 2x avg cohesion from nearest centroid, create
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from ..cluster_state import ClusterRegistry
from ..evaluation import compute_per_window_metrics, evaluate_decisions

# Thresholds (matching Pattnayak et al.)
Z_SCORE_SPLIT_THRESHOLD = 2.0
MERGE_SIMILARITY_THRESHOLD = 0.92
INACTIVE_WINDOWS_RETIRE = 2
ORPHAN_FRACTION_CREATE = 0.10
ORPHAN_DISTANCE_MULTIPLIER = 2.0


def run(sessions: pd.DataFrame, features: np.ndarray, kmeans_model,
        ground_truths: pd.DataFrame, cluster_labels=None, create_pop_mask=None) -> dict:
    """Run statistical triggers baseline."""
    registry = ClusterRegistry(kmeans_model, initial_window=0, cluster_labels=cluster_labels)
    zero_member_windows: dict[int, int] = {}  # cluster_id → consecutive zero-member windows

    for w in range(int(sessions["window"].max()) + 1):
        w_mask = (sessions["window"] == w).values
        w_features = features[w_mask]
        if len(w_features) == 0:
            continue

        # 1. Assign sessions to nearest centroid
        assignments = registry.assign_sessions(w_features)

        # 2. Update cluster stats
        registry.update_stats(w_features, assignments, w)

        # 3. Check triggers (only after window 1 to have history)
        if w < 2:
            continue

        # --- SPLIT trigger: Z-score on cohesion ---
        for cid, info in list(registry.active_clusters.items()):
            if info.cohesion_z_score >= Z_SCORE_SPLIT_THRESHOLD and info.member_count > 10:
                registry.split_cluster(cid, w_features, assignments, w)

        # --- MERGE trigger: centroid similarity ---
        active_ids = registry.active_ids
        if len(active_ids) >= 2:
            centroids = registry.live_centroids
            sim_matrix = cosine_similarity(centroids)
            for i in range(len(active_ids)):
                for j in range(i + 1, len(active_ids)):
                    if sim_matrix[i, j] > MERGE_SIMILARITY_THRESHOLD:
                        cid_a, cid_b = active_ids[i], active_ids[j]
                        if registry.clusters[cid_a].status == "active" and \
                           registry.clusters[cid_b].status == "active":
                            registry.merge_clusters(cid_a, cid_b, w_features, assignments, w)
                            break  # stop scanning partners for cluster i (the outer loop goes on,
                                   # so more than one merge can happen in a window)

        # --- RETIRE trigger: no members for N windows ---
        for cid, info in list(registry.active_clusters.items()):
            if info.member_count == 0:
                zero_member_windows[cid] = zero_member_windows.get(cid, 0) + 1
                if zero_member_windows[cid] >= INACTIVE_WINDOWS_RETIRE:
                    registry.retire_cluster(cid, w)
            else:
                zero_member_windows[cid] = 0

        # --- CREATE trigger: too many orphan sessions ---
        centroids = registry.centroids
        if len(centroids) > 0:
            dists_to_nearest = np.linalg.norm(
                w_features[:, None, :] - centroids[None, :, :], axis=2
            ).min(axis=1)
            avg_cohesion = np.mean([
                c.current_cohesion for c in registry.active_clusters.values()
                if c.current_cohesion is not None
            ])
            orphan_threshold = avg_cohesion * ORPHAN_DISTANCE_MULTIPLIER
            orphan_mask = dists_to_nearest > orphan_threshold
            orphan_fraction = orphan_mask.sum() / len(w_features)

            if orphan_fraction > ORPHAN_FRACTION_CREATE and orphan_mask.sum() >= 5:
                orphan_centroid = w_features[orphan_mask].mean(axis=0)
                frac = (float(create_pop_mask[np.where(w_mask)[0][orphan_mask]].mean())
                        if create_pop_mask is not None else None)
                registry.create_cluster(orphan_centroid, w, create_pop_frac=frac)

    # Compute metrics
    quality = compute_per_window_metrics(sessions, features, registry)
    decision_metrics = evaluate_decisions(registry.get_decisions_summary(), ground_truths)

    return {
        "method": "statistical_triggers",
        "quality": quality,
        "decisions": decision_metrics,
        "decision_log": registry.get_decisions_summary(),
    }
