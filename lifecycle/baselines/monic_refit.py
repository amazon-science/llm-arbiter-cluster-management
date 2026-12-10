"""
Baseline: MONIC-style refit-and-track (the STEELMAN competitor to the LLM arbiter).

This is the classical evolutionary-clustering paradigm (Spiliopoulou et al., "MONIC: Modeling and
Monitoring Cluster Transitions", KDD 2006). Instead of evolving clusters in place, it REDISCOVERS
the clustering every window and reads lifecycle transitions off how the new clusters align to the
previous ones. It is the honest baseline the arbiter must beat — unlike `full_retrain` (which
refits but records no decisions), MONIC actually names SPLIT/MERGE/RETIRE/CREATE, so it competes
on the same decision task.

Adaptation to this benchmark: successive windows are DISJOINT session sets (new arrivals), so we
cannot align clusters by member overlap (MONIC's original mechanism) — we align by centroid cosine
similarity, which is the standard substitute for streaming/disjoint data. Cluster IDENTITY is
propagated across windows (persistent ids seeded from the initial model) so the transitions can be
scored against the injected ground truth, which references initial cluster ids.

Transition rules (each newly-fit cluster N is matched to its single most similar previous
persistent cluster P, if that cosine similarity is at least the match floor τ):
  - one P → one N              : survival        (NO_ACTION; carry the id)
  - one P → two+ N (both > τ)  : SPLIT P         (one child keeps P's id, others get new ids)
  - two+ P → one N             : MERGE           (NEVER fires in this implementation: each N has
                                                   at most one matched P, so an absorbed P has no
                                                   match and is recorded as RETIRE instead)
  - N with no P match > τ      : CREATE          (emergence; new id)
  - P with no N match > τ      : RETIRE          (disappearance)

MONIC legitimately uses thresholds (τ, and the k-search) — that is the point of it as the
hardcoded-paradigm baseline the threshold-free arbiter is compared against.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

from ..cluster_state import ClusterInfo, ClusterRegistry, DecisionRecord
from ..evaluation import evaluate_decisions

# Centroid-cosine similarity floor for two clusters (across windows) to count as "the same"
# cluster. This is a MONIC threshold and it must be CALIBRATED PER DATASET — the survival vs
# genuine-change boundary sits at a different similarity depending on the feature space:
#   - News (normalized MiniLM): stable self-sim ~0.86-0.95, distinct ~0.38  → tau 0.80
#   - MOOC (un-normalized 387-d composite): stable self-sim ~0.99, distinct ~0.72 → tau 0.86
#   - YooChoose: stable self-sim p10 0.992 vs distinct p90 0.948 → tau 0.97
# That MONIC needs this per-dataset tuning, while the LLM arbiter uses the SAME prompt across
# datasets, is itself part of the paper's argument. Per-dataset values: config.MONIC_TAU; pass
# them as `match_tau` (the runner does). MATCH_TAU is only the fallback default.
MATCH_TAU = 0.80
# Per-window k is chosen by silhouette over prev_k ± K_SEARCH_RADIUS (bounded), so the cluster
# count can grow/shrink — the mechanism that lets refit-align detect CREATE/RETIRE/SPLIT/MERGE.
K_SEARCH_RADIUS = 2


def _fit_best_k(feats: np.ndarray, k_lo: int, k_hi: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit KMeans for k in [k_lo, k_hi], return (centroids, labels) for the best silhouette."""
    n = len(feats)
    k_hi = min(k_hi, n - 1)
    k_lo = max(2, min(k_lo, k_hi))
    best = None
    for k in range(k_lo, k_hi + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=5).fit(feats)
        if k < n:
            sample = min(3000, n)
            score = silhouette_score(feats, km.labels_, sample_size=sample, random_state=42)
        else:
            score = -1.0
        if best is None or score > best[0]:
            best = (score, km.cluster_centers_, km.labels_)
    return best[1], best[2]


def run(sessions: pd.DataFrame, features: np.ndarray, kmeans_model,
        ground_truths: pd.DataFrame, cluster_labels=None, create_pop_mask=None,
        match_tau: float = MATCH_TAU) -> dict:
    """Run the MONIC refit-and-track baseline with survival threshold `match_tau`."""
    # Persistent identity: seed from the initial model (window-0 identity, ids 0..K-1).
    prev_centroids = {i: c.copy() for i, c in enumerate(kmeans_model.cluster_centers_)}
    next_id = len(prev_centroids)

    # Persistent-identity registry, maintained in lockstep with the transitions below. It only
    # reflects lifecycle STATE (centroid / created / retired per persistent id); the decision log
    # and F1 come from `decisions`. next_id (>= K) is the shared id source, so registry keys never
    # collide with the initial 0..K-1 ids.
    registry = ClusterRegistry(kmeans_model, initial_window=0)

    decisions: list[DecisionRecord] = []
    quality_records = []
    n_windows = int(sessions["window"].max()) + 1

    for w in range(n_windows):
        w_mask = (sessions["window"] == w).values
        w_features = features[w_mask]
        if len(w_features) < 4:
            continue

        prev_ids = list(prev_centroids.keys())
        kp = max(2, len(prev_ids))
        new_centroids, new_labels = _fit_best_k(
            w_features, kp - K_SEARCH_RADIUS, kp + K_SEARCH_RADIUS
        )
        n_new = len(new_centroids)

        # Quality (parity with full_retrain / compute_quality_metrics reporting): silhouette AND
        # Davies-Bouldin on this window's refit.
        if 2 <= n_new < len(w_features):
            sample = min(3000, len(w_features))
            sil = silhouette_score(w_features, new_labels, sample_size=sample, random_state=42)
            dbi = davies_bouldin_score(w_features, new_labels)
        else:
            sil, dbi = 0.0, float("inf")
        quality_records.append({"silhouette": float(sil), "dbi": float(dbi), "window": w,
                                "n_sessions": len(w_features), "n_clusters": n_new})

        # Align this window's refit to the previous persistent clusters. Transitions are recorded
        # from the first processed window on (window 0 is aligned to the initial model).
        P = np.array([prev_centroids[i] for i in prev_ids])
        sim = cosine_similarity(new_centroids, P)  # (n_new, n_prev)

        # Best previous match per new cluster (above τ).
        best_prev = sim.argmax(axis=1)
        best_prev_sim = sim.max(axis=1)
        matched_prev_of_new = [prev_ids[best_prev[j]] if best_prev_sim[j] >= match_tau else None
                               for j in range(n_new)]

        # Group new clusters by the previous id they matched.
        prev_to_new: dict[int, list[int]] = {}
        for j, pid in enumerate(matched_prev_of_new):
            if pid is not None:
                prev_to_new.setdefault(pid, []).append(j)

        new_persistent = {}   # new cluster index j -> persistent id (assigned below)

        # RETIRE: previous clusters that no new cluster matched (disappearance).
        for pid in prev_ids:
            if pid not in prev_to_new:
                decisions.append(DecisionRecord(
                    window=w, action="RETIRE", target_cluster=pid,
                    reasoning=f"MONIC: C{pid} has no surviving match (sim<{match_tau}) at W{w}",
                ))
                if pid in registry.clusters:
                    registry.clusters[pid].status = "retired"
                    registry.clusters[pid].retired_window = w

        # SPLIT: one previous cluster matched by ≥2 new clusters.
        for pid, js in prev_to_new.items():
            if len(js) >= 2:
                # Largest child keeps the id; others become new clusters (record one SPLIT).
                sizes = [(new_labels == j).sum() for j in js]
                keep = js[int(np.argmax(sizes))]
                new_persistent[keep] = pid
                for j in js:
                    if j == keep:
                        continue
                    new_persistent[j] = next_id
                    registry.clusters[next_id] = ClusterInfo(
                        cluster_id=next_id, centroid=new_centroids[j].copy(), created_window=w)
                    next_id += 1
                decisions.append(DecisionRecord(
                    window=w, action="SPLIT", target_cluster=pid,
                    reasoning=f"MONIC: C{pid} split into {len(js)} clusters at W{w}",
                ))

        # MERGE: ≥2 previous clusters whose best match is the SAME new cluster (absorption).
        # Unreachable as written: matching is per new cluster, so each j appears under one pid
        # only and `pids` below never has 2 entries. Kept unchanged because it is the code that
        # produced the paper's MONIC numbers (see README, "Known differences").
        new_to_prev: dict[int, list[int]] = {}
        for pid, js in prev_to_new.items():
            if len(js) == 1:  # only 1-to-1 candidates can be a many-to-one merge target
                new_to_prev.setdefault(js[0], []).append(pid)
        for j, pids in new_to_prev.items():
            if len(pids) >= 2:
                # Survivor = the first previous id in matching order (no size test).
                survivor = pids[0]
                new_persistent[j] = survivor
                for pid in pids[1:]:
                    decisions.append(DecisionRecord(
                        window=w, action="MERGE", target_cluster=pid, merge_with=survivor,
                        reasoning=f"MONIC: C{pid} absorbed into C{survivor} at W{w}",
                    ))
                    if pid in registry.clusters:
                        registry.clusters[pid].status = "retired"
                        registry.clusters[pid].retired_window = w
            else:
                new_persistent.setdefault(j, pids[0])  # clean survival

        # CREATE: new clusters with no previous match (emergence).
        for j in range(n_new):
            if j in new_persistent:
                continue
            if matched_prev_of_new[j] is None:
                new_persistent[j] = next_id
                registry.clusters[next_id] = ClusterInfo(
                    cluster_id=next_id, centroid=new_centroids[j].copy(), created_window=w)
                next_id += 1
                # STRICT-CREATE purity: fraction of this emergent cluster's members drawn from the
                # intended emergent population (create_pop_mask aligned to feature rows).
                frac = (float(create_pop_mask[np.where(w_mask)[0][new_labels == j]].mean())
                        if create_pop_mask is not None else None)
                decisions.append(DecisionRecord(
                    window=w, action="CREATE", target_cluster=new_persistent[j],
                    reasoning=f"MONIC: new cluster emerged at W{w} (no prior match)",
                    create_pop_frac=frac,
                ))
            else:
                # 1-to-1 survival not already assigned.
                new_persistent[j] = matched_prev_of_new[j]

        # Evolve each surviving persistent cluster's registry centroid to its current refit value
        # (MONIC re-derives centroids every window; store the latest, mirroring how the other
        # methods' registries carry their current centroid). Retired ids keep their last centroid.
        for j in range(n_new):
            pid = new_persistent.get(j)
            if pid is not None and pid in registry.clusters and registry.clusters[pid].status == "active":
                registry.clusters[pid].centroid = new_centroids[j].copy()

        # Roll identity forward for the next window.
        prev_centroids = {new_persistent[j]: new_centroids[j] for j in range(n_new)}

    decision_log = [
        {"window": d.window, "action": d.action, "target_cluster": d.target_cluster,
         "merge_with": d.merge_with, "reasoning": d.reasoning, "create_pop_frac": d.create_pop_frac}
        for d in decisions
    ]
    quality = pd.DataFrame(quality_records)
    decision_metrics = evaluate_decisions(decision_log, ground_truths)

    return {
        "method": "monic_refit",
        "quality": quality,
        "decisions": decision_metrics,
        "decision_log": decision_log,
        "registry": registry,
    }
