"""
Baseline: Full Retrain — recluster from scratch each window using all data seen so far.
Upper bound on quality but expensive and loses cluster identity continuity.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from ..cluster_state import ClusterRegistry
from ..evaluation import compute_quality_metrics, evaluate_decisions


def run(sessions: pd.DataFrame, features: np.ndarray, kmeans_model,
        ground_truths: pd.DataFrame, cluster_labels=None) -> dict:
    """Run full-retrain baseline: recluster all accumulated data each window."""
    n_clusters = kmeans_model.n_clusters
    quality_records = []

    for w in range(int(sessions["window"].max()) + 1):
        # Accumulate all data up to this window
        cumulative_mask = (sessions["window"] <= w).values
        cum_features = features[cumulative_mask]

        if len(cum_features) < n_clusters * 2:
            continue

        # Retrain from scratch
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = km.fit_predict(cum_features)

        # But measure quality only on current window
        w_mask = (sessions["window"] == w).values
        w_features = features[w_mask]
        w_assignments = km.predict(w_features)

        metrics = compute_quality_metrics(w_features, w_assignments)
        metrics["window"] = w
        metrics["n_sessions"] = len(w_features)
        quality_records.append(metrics)

    quality = pd.DataFrame(quality_records)

    # Full retrain doesn't make explicit lifecycle decisions
    decision_metrics = evaluate_decisions([], ground_truths)

    return {
        "method": "full_retrain",
        "quality": quality,
        "decisions": decision_metrics,
        "decision_log": [],
    }
