"""
Baseline: No Evolution — assign new sessions to nearest centroid, never modify structure.
Lower bound showing how quality degrades without any cluster maintenance.
"""


import numpy as np
import pandas as pd

from ..cluster_state import ClusterRegistry
from ..evaluation import compute_per_window_metrics, evaluate_decisions


def run(sessions: pd.DataFrame, features: np.ndarray, kmeans_model,
        ground_truths: pd.DataFrame, cluster_labels=None) -> dict:
    """Run no-evolution baseline: assign all windows, never change structure."""
    registry = ClusterRegistry(kmeans_model, initial_window=0, cluster_labels=cluster_labels)

    # Process each window: assign and track stats, but never act
    for w in range(int(sessions["window"].max()) + 1):
        w_mask = (sessions["window"] == w).values
        w_features = features[w_mask]
        if len(w_features) == 0:
            continue
        assignments = registry.assign_sessions(w_features)
        registry.update_stats(w_features, assignments, w)

    # Compute metrics
    quality = compute_per_window_metrics(sessions, features, registry)
    decision_metrics = evaluate_decisions(registry.get_decisions_summary(), ground_truths)

    return {
        "method": "no_evolution",
        "quality": quality,
        "decisions": decision_metrics,
        "decision_log": registry.get_decisions_summary(),
        "registry": registry,
    }
