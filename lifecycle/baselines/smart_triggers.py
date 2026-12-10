"""
Baseline: Smart Statistical Triggers — a strong, hand-TUNED deterministic heuristic that
makes lifecycle decisions from statistical signals via fixed thresholds (no LLM).

HISTORICAL NOTE (2026-08-12): this was originally built as the "same scaffold, minus the LLM"
ablation to isolate the LLM's marginal contribution — it used the SAME pre-filter, guards, and
max-3 cap the LLM arbiter had at the time. That is NO LONGER a clean marginal-LLM ablation: the
arbiter was refactored to global-context (EVERY cluster, no pre-filter gate), NO action cap, and
the hard split guard OFF, while this baseline still uses the pre-filter + cap + guard below. So
treat it as a **strong tuned-threshold baseline** (whose thresholds are calibrated to MOOC and do
NOT transfer — F1 0.27 on MOOC → 0.00 on News), NOT as "the LLM's marginal value." The clean-
ablation role, if wanted, needs a rebuilt no-LLM baseline matching the current arbiter scaffold.

Rules (hand-tuned):
- SPLIT: Z >= 2.0 AND worsening 3-window trend (the k=2 split ratio is NOT part of this rule;
  it is checked only by the execution guard below)
- MERGE: live centroid similarity > 0.92 AND that similarity rising over the last 3 windows AND
  this cluster has fewer members than its neighbour (a size comparison, not a membership trend)
- RETIRE: member_count < 5 for 2+ consecutive windows AND no high-similarity sibling (< 0.88)
- CREATE: orphan % > 8% AND orphan cohesion ratio < 1.5
Pre-filter: Z > 1.8 + 2-window worsening trend, OR membership < 5, OR neighbor similarity > 0.88.
Execution guards: hard split guard (blocks SPLIT if k=2 ratio > 0.85); max 3 actions/window;
priority CREATE → RETIRE → MERGE → SPLIT.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans as KM2
from sklearn.metrics.pairwise import cosine_similarity

from ..cluster_state import ClusterRegistry
from ..evaluation import compute_per_window_metrics, evaluate_decisions


def run(sessions: pd.DataFrame, features: np.ndarray, kmeans_model,
        ground_truths: pd.DataFrame, cluster_labels=None, create_pop_mask=None) -> dict:
    """Run smart statistical triggers baseline."""
    registry = ClusterRegistry(kmeans_model, initial_window=0, cluster_labels=cluster_labels)
    low_member_windows: dict[int, int] = {}
    # Track similarity history to detect convergence (not just high similarity)
    sim_history: dict[tuple, list] = {}  # (cid_a, cid_b) → [sim_w0, sim_w1, ...]

    for w in range(int(sessions["window"].max()) + 1):
        w_mask = (sessions["window"] == w).values
        w_features = features[w_mask]
        if len(w_features) == 0:
            continue

        assignments = registry.assign_sessions(w_features)
        registry.update_stats(w_features, assignments, w)

        if w < 2:
            continue

        active = registry.active_clusters
        active_ids = registry.active_ids

        # Use live centroids for similarity (same as LLM combined)
        live_centroids = registry.live_centroids
        if len(live_centroids) >= 2:
            sim_matrix = cosine_similarity(live_centroids)
        else:
            sim_matrix = np.array([[1.0]])

        # Track pairwise similarity history for convergence detection
        for i, cid_i in enumerate(active_ids):
            for j, cid_j in enumerate(active_ids):
                if j <= i:
                    continue
                pair = (min(cid_i, cid_j), max(cid_i, cid_j))
                if pair not in sim_history:
                    sim_history[pair] = []
                sim_history[pair].append(float(sim_matrix[i, j]))

        # --- PRE-FILTER: same logic as LLM combined mode ---
        flagged_ids = []
        for idx, cid in enumerate(active_ids):
            info = active[cid]
            flag = False
            if info.cohesion_z_score > 1.8 and len(info.cohesion_history) >= 3:
                h = info.cohesion_history
                if h[-1] > h[-2] and h[-2] > h[-3]:
                    flag = True
            if info.member_count < 5:
                flag = True
            if len(active_ids) >= 2:
                sims = sim_matrix[idx].copy()
                sims[idx] = -1
                if sims.max() > 0.88:
                    flag = True
            if flag:
                flagged_ids.append((idx, cid))

        # --- ORPHAN ANALYSIS (for CREATE) ---
        centroids = registry.centroids
        orphan_significant = False
        if len(centroids) > 0 and len(w_features) > 0:
            dists_to_nearest = np.linalg.norm(
                w_features[:, None, :] - centroids[None, :, :], axis=2
            ).min(axis=1)
            avg_dist = dists_to_nearest.mean()
            orphan_mask = dists_to_nearest > avg_dist * 2.0
            n_orphans = int(orphan_mask.sum())
            orphan_pct = n_orphans / len(w_features) * 100

            if n_orphans >= 5:
                orphan_features = w_features[orphan_mask]
                orphan_centroid = orphan_features.mean(axis=0)
                orphan_cohesion = np.linalg.norm(orphan_features - orphan_centroid, axis=1).mean()
                avg_cluster_cohesion = np.mean([
                    c.current_cohesion for c in active.values() if c.current_cohesion is not None
                ]) if active else 1.0
                cohesion_ratio = orphan_cohesion / avg_cluster_cohesion if avg_cluster_cohesion > 0 else 999
                if orphan_pct > 8 and cohesion_ratio < 1.5:
                    orphan_significant = True

        # --- DETERMINISTIC DECISIONS ---
        decisions = []

        # CREATE: if orphan analysis triggers
        if orphan_significant:
            decisions.append({"action": "CREATE", "cluster_id": "NEW"})

        # Evaluate each flagged cluster
        for idx, cid in flagged_ids:
            info = active[cid]

            # RETIRE: low members for sustained period, no high-similarity sibling
            if info.member_count < 5:
                low_member_windows[cid] = low_member_windows.get(cid, 0) + 1
                if low_member_windows[cid] >= 2:
                    # Check no high-similarity sibling (distinguishes RETIRE from MERGE)
                    if len(active_ids) >= 2:
                        sims = sim_matrix[idx].copy()
                        sims[idx] = -1
                        if sims.max() < 0.88:
                            decisions.append({"action": "RETIRE", "cluster_id": cid})
                            continue
            else:
                low_member_windows[cid] = 0

            # MERGE: high similarity + INCREASING similarity (convergence) + one shrinking
            if len(active_ids) >= 2:
                sims = sim_matrix[idx].copy()
                sims[idx] = -1
                nearest_idx = sims.argmax()
                nearest_sim = sims[nearest_idx]
                nearest_id = active_ids[nearest_idx]

                if nearest_sim > 0.92:
                    nearest_info = active[nearest_id]
                    # Require convergence: similarity must be increasing over last 3 windows
                    pair = (min(cid, nearest_id), max(cid, nearest_id))
                    hist = sim_history.get(pair, [])
                    converging = (len(hist) >= 3 and
                                  hist[-1] > hist[-2] > hist[-3])
                    if converging and info.member_count < nearest_info.member_count:
                        decisions.append({
                            "action": "MERGE", "cluster_id": cid,
                            "merge_with": nearest_id
                        })
                        continue

            # SPLIT: Z >= 2.0 + 3-window worsening (no k=2 ratio test here; the hard split guard
            # at execution blocks the SPLIT if the k=2 ratio exceeds 0.85)
            if info.cohesion_z_score >= 2.0 and len(info.cohesion_history) >= 4:
                h = info.cohesion_history
                if h[-1] > h[-2] and h[-2] > h[-3] and h[-3] > h[-4]:
                    decisions.append({"action": "SPLIT", "cluster_id": cid})

        # --- EXECUTE with same priority and guards as LLM ---
        action_priority = {"CREATE": 0, "RETIRE": 1, "MERGE": 2, "SPLIT": 3}
        decisions_sorted = sorted(decisions, key=lambda d: action_priority.get(d["action"], 9))

        executed = 0
        for dec in decisions_sorted:
            if executed >= 3:
                break
            action = dec["action"]
            cid = dec["cluster_id"]

            if action == "CREATE":
                dists = np.linalg.norm(
                    w_features[:, None, :] - centroids[None, :, :], axis=2
                ).min(axis=1)
                orphan_mask = dists > np.percentile(dists, 85)
                if orphan_mask.sum() >= 3:
                    new_centroid = w_features[orphan_mask].mean(axis=0)
                    frac = (float(create_pop_mask[np.where(w_mask)[0][orphan_mask]].mean())
                            if create_pop_mask is not None else None)
                    registry.create_cluster(new_centroid, w, create_pop_frac=frac)
                    executed += 1
                continue

            if cid not in registry.active_clusters:
                continue

            if action == "SPLIT":
                # Hard guard: same as LLM combined
                member_mask = assignments == cid
                member_feats = w_features[member_mask]
                if len(member_feats) >= 6:
                    parent_coh = np.linalg.norm(
                        member_feats - registry.active_clusters[cid].centroid, axis=1
                    ).mean()
                    if parent_coh > 0:
                        km = KM2(n_clusters=2, random_state=42, n_init=3)
                        sl = km.fit_predict(member_feats)
                        s0 = member_feats[sl == 0]
                        s1 = member_feats[sl == 1]
                        c0 = np.linalg.norm(s0 - km.cluster_centers_[0], axis=1).mean() if len(s0) > 0 else 0
                        c1 = np.linalg.norm(s1 - km.cluster_centers_[1], axis=1).mean() if len(s1) > 0 else 0
                        ratio = ((c0 + c1) / 2) / parent_coh
                        if ratio > 0.85:
                            continue  # Blocked by hard guard
                registry.split_cluster(cid, w_features, assignments, w)
                executed += 1
            elif action == "MERGE":
                merge_with = dec.get("merge_with")
                if merge_with is not None and merge_with in registry.active_clusters:
                    registry.merge_clusters(merge_with, cid, w_features, assignments, w)
                    executed += 1
            elif action == "RETIRE":
                registry.retire_cluster(cid, w)
                executed += 1

    # Compute metrics
    quality = compute_per_window_metrics(sessions, features, registry)
    decision_metrics = evaluate_decisions(registry.get_decisions_summary(), ground_truths)

    return {
        "method": "smart_triggers",
        "quality": quality,
        "decisions": decision_metrics,
        "decision_log": registry.get_decisions_summary(),
        "registry": registry,
    }
