"""
Evaluation metrics for cluster lifecycle experiments.

Computes:
1. Cluster quality per window (Silhouette, DBI, avg cohesion)
2. Decision accuracy (precision, recall, F1 vs ground truth)
3. Earliness (how many windows before ground truth does method act)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import davies_bouldin_score, silhouette_score

from . import config as cf
from .cluster_state import ClusterRegistry

# STRICT CREATE: a CREATE is credited only if at least this fraction of the newly-created
# cluster's members belong to the intended emergent population (create_pop_frac, recorded at
# execution). Prevents crediting a CREATE that merely fired near the right window while scooping
# an incoherent orphan mass (which over-credited CREATE, esp. News semantics_only). 0.5 = majority.
CREATE_MIN_PURITY = cf.CREATE_MIN_PURITY


def compute_quality_metrics(features: np.ndarray, assignments: np.ndarray) -> dict:
    """Compute cluster quality metrics for a single window."""
    unique_labels = np.unique(assignments)
    n_clusters = len(unique_labels)

    if n_clusters < 2 or n_clusters >= len(features):
        return {"silhouette": 0.0, "dbi": float("inf"), "n_clusters": n_clusters}

    sample_size = min(3000, len(features))
    sil = silhouette_score(features, assignments, sample_size=sample_size)
    dbi = davies_bouldin_score(features, assignments)

    return {"silhouette": float(sil), "dbi": float(dbi), "n_clusters": n_clusters}


def compute_per_window_metrics(sessions: pd.DataFrame, features: np.ndarray,
                               registry: ClusterRegistry, start_window: int = 0) -> pd.DataFrame:
    """Quality time series (silhouette/DBI per window), scored AS-OF each window.

    Descriptive only — NOT used for the headline claims (those come from the decision log). Each
    window is assigned using only the clusters that EXISTED as of that window (created_window <= w
    and not yet retired), instead of the final registry. Using the final registry leaked
    later-created/-split clusters into earlier windows' scores (a time-travel artifact). NOTE: the
    stored centroid is the cluster's current/evolved value, so residual centroid-drift leakage
    remains; treat these curves as indicative, not exact.
    """
    all_clusters = registry.clusters  # includes retired ones, with created/retired windows
    records = []
    for w in range(start_window, int(sessions["window"].max()) + 1):
        w_mask = (sessions["window"] == w).values
        w_features = features[w_mask]
        if len(w_features) == 0:
            continue

        # As-of-window active set: created on/before w, not retired on/before w.
        asof = [c for c in all_clusters.values()
                if c.created_window <= w and (c.retired_window is None or c.retired_window > w)]
        if len(asof) < 2:
            continue
        cents = np.array([c.centroid for c in asof])
        assignments = np.linalg.norm(w_features[:, None, :] - cents[None, :, :], axis=2).argmin(axis=1)

        metrics = compute_quality_metrics(w_features, assignments)
        metrics["window"] = w
        metrics["n_sessions"] = len(w_features)
        metrics["n_active_clusters"] = len(asof)
        records.append(metrics)

    return pd.DataFrame(records)


def evaluate_restraint(decisions: list[dict], ground_truths: pd.DataFrame) -> dict:
    """Restraint — the method's ability to LEAVE STABLE CLUSTERS ALONE.

    Control clusters are the ground-truth NO_ACTION scenarios (untouched clusters carrying only
    benign drift). Restraint = fraction of those controls that received NO structural action
    (SPLIT / MERGE / RETIRE, or being named as a MERGE target) across all windows. This is a
    co-headline metric: the central thesis is that the arbiter intervenes only when warranted, and
    it is the sharpest contrast with refit-and-track baselines (which re-derive the partition every
    window and therefore churn stable clusters). Pass the FULL ground_truths (incl. NO_ACTION rows).

    Returns restraint in [0,1] (higher = fewer false interventions on stable clusters), plus counts.
    restraint is None when the dataset defines no control clusters.
    """
    controls = {
        int(row["target_cluster"])
        for _, row in ground_truths.iterrows()
        if row["action"] == "NO_ACTION" and int(row["target_cluster"]) >= 0
    }
    if not controls:
        return {"restraint": None, "n_controls": 0, "n_controls_touched": 0}

    touched = set()
    for d in decisions:
        if d.get("action", "NO_ACTION") == "NO_ACTION":
            continue
        for key in ("target_cluster", "merge_with"):
            v = d.get(key)
            if v is not None and not (isinstance(v, float) and np.isnan(v)) and int(v) in controls:
                touched.add(int(v))

    n_touched = len(touched)
    return {
        "restraint": 1.0 - n_touched / len(controls),
        "n_controls": len(controls),
        "n_controls_touched": n_touched,
    }


def evaluate_decisions(decisions: list[dict], ground_truths: pd.DataFrame,
                       window_tolerance: int = cf.WINDOW_TOLERANCE) -> dict:
    """
    Evaluate lifecycle decisions against ground truth.

    Returns precision, recall, F1 per action type and overall,
    a decision matches a ground-truth event of the same action within +/- `window_tolerance`
    windows (paper default 2).
    """
    # Build ground truth lookup: scenario → (action, window)
    gt_actions = {}
    for _, row in ground_truths.iterrows():
        if row["action"] != "NO_ACTION":
            gt_actions[row["scenario"]] = {
                "action": row["action"],
                "window": row["action_window"],
                "target_cluster": row["target_cluster"],
                "merge_with": row.get("merge_with"),   # needed for direction-agnostic MERGE match
            }

    action_types = ["SPLIT", "MERGE", "RETIRE", "CREATE"]

    tp, fp, fn = 0, 0, 0
    detection_windows = []
    per_action = {a: {"tp": 0, "fp": 0, "fn": 0} for a in action_types}

    # Check each ground truth: was it detected?
    gt_detected = {s: False for s in gt_actions}

    for d in decisions:
        action = d["action"]
        if action == "NO_ACTION":
            continue

        # Find matching ground truth (action type + cluster + within 2 windows)
        matched = False
        for scenario, gt in gt_actions.items():
            if gt_detected[scenario]:
                continue
            if action != gt["action"]:
                continue
            within_window = abs(d["window"] - gt["window"]) <= window_tolerance

            if action in ("SPLIT", "RETIRE") and d["target_cluster"] == gt["target_cluster"] and within_window:
                matched = True
            elif action == "MERGE" and within_window:
                # Direction-agnostic: a MERGE fuses a PAIR of clusters. The arbiter may report
                # either cluster as `target_cluster` and the other as `merge_with`, so credit the
                # detection if EITHER of the decision's two clusters matches EITHER of the GT pair's
                # two clusters. (Previously only d.target_cluster was checked against gt.target,
                # and gt.merge_with was never even stored → merges reported as target=survivor were
                # miscounted as false positives.)
                def _norm(v):
                    return None if v is None or (isinstance(v, float) and np.isnan(v)) else int(v)
                gt_pair = {_norm(gt["target_cluster"]), _norm(gt.get("merge_with"))} - {None}
                dec_pair = {_norm(d.get("target_cluster")), _norm(d.get("merge_with"))} - {None}
                # Require BOTH clusters of the merged pair to match the GT pair — i.e. the method
                # merged the two clusters the event actually fused. Overlap>=1 would credit merging
                # a GT cluster with the WRONG partner (and over-credits over-firing baselines).
                if len(gt_pair & dec_pair) >= 2:
                    matched = True
            elif action == "CREATE" and within_window:
                # STRICT CREATE: credit only if the created cluster actually captured the intended
                # emergent population (majority of its members). `create_pop_frac` is recorded at
                # execution when a create_pop_mask was supplied; if absent (None, e.g. data
                # with no injected GT), fall back to window-only matching.
                frac = d.get("create_pop_frac")
                if frac is None or frac >= CREATE_MIN_PURITY:
                    matched = True

            if matched:
                gt_detected[scenario] = True
                detection_windows.append({"scenario": scenario, "decision_window": d["window"],
                                          "gt_window": gt["window"]})
                per_action[action]["tp"] += 1
                tp += 1
                break

        if not matched:
            fp += 1
            if action in per_action:
                per_action[action]["fp"] += 1

    # Count missed ground truths as false negatives
    for scenario, detected in gt_detected.items():
        if not detected:
            fn += 1
            action = gt_actions[scenario]["action"]
            if action in per_action:
                per_action[action]["fn"] += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Intervention efficiency: what fraction of actions taken were correct?
    total_actions = tp + fp
    intervention_efficiency = tp / total_actions if total_actions > 0 else 0.0

    # Actions per detection: how many total actions needed per true positive?
    actions_per_detection = total_actions / tp if tp > 0 else float("inf")

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "intervention_efficiency": intervention_efficiency,
        "actions_per_detection": actions_per_detection,
        "detection_windows": detection_windows,
        "per_action": per_action,
    }
