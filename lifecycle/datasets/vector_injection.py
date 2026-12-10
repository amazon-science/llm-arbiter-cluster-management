"""
Drift-injection protocol for the vector datasets (MOOC, YooChoose).

Injects controlled lifecycle events into temporal windows to create ground truth. The raw data
is untouched; drift is applied by perturbing the feature vectors of sessions in specific windows.
Per seed (K=10): 2 SPLIT (C0, C4), 2 MERGE ((C2->C7), (C1->C5)), 2 RETIRE (C8, C9), 1 CREATE
(a novel coherent group far from all centroids), and the untouched clusters (C3, C6) are
NO_ACTION controls used by the restraint metric. The seed drives every random draw.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class GroundTruth:
    """Records the expected lifecycle action for a drift scenario."""
    scenario: str
    target_cluster: int
    action: str  # SPLIT, MERGE, RETIRE, CREATE, NO_ACTION
    action_window: int  # Window at which the action should be triggered
    merge_with: int | None = None  # For MERGE: which cluster to merge with
    details: str = ""


@dataclass
class DriftConfig:
    """Event design for K=10 clusters: 7 events (2 SPLIT, 2 MERGE, 2 RETIRE, 1 CREATE) touching
    8 clusters (each MERGE involves a pair); the remaining 2 clusters are NO_ACTION controls."""
    seed: int = 42

    # SPLIT events (2): clusters that fragment into two behaviors
    split_clusters: list = None
    split_start_windows: list = None
    split_duration: int = 3
    # Split shift magnitude as a multiple of ||centroid||, at full progress. Raised from the
    # old shared noise_scale=0.15 because measurement showed the resulting cohesion signal
    # (Z~1.4-2.1) sat 3-4x BELOW natural window-to-window cohesion noise (mean |Z|~5.6), making
    # splits effectively undetectable. 0.60 pushes the injected split well clear of the noise
    # floor so a genuine SPLIT is separable from background fluctuation.
    split_magnitude_scale: float = 0.60

    # MERGE events (2): pairs where BOTH clusters stay active but become indistinguishable
    merge_pairs: list = None  # [(cluster_a, cluster_b), ...]
    merge_start_windows: list = None

    # RETIRE events (2): clusters that lose all members
    death_clusters: list = None
    death_start_windows: list = None

    def __post_init__(self):
        # Non-overlapping cluster assignments for K=10.
        # SPLIT: C0, C4 | RETIRE: C8, C9 | MERGE: (C2,C7), (C1,C5) | Control: C3, C6
        # MERGE NOTE: In hard-assignment clustering, a merge manifests as one cluster
        # absorbing another (the absorbed one shrinks toward zero, sibling grows).
        # We pick pairs that are already similar (realistic merge candidates):
        #   C2<->C7 = 0.84, C1<->C5 = 0.91. Smaller cluster gets absorbed into larger.
        if self.split_clusters is None:
            self.split_clusters = [0, 4]
            self.split_start_windows = [3, 7]
        if self.merge_pairs is None:
            # (absorbed_cluster, absorbing_sibling)
            self.merge_pairs = [(2, 7), (1, 5)]
            self.merge_start_windows = [5, 8]
        if self.death_clusters is None:
            self.death_clusters = [8, 9]
            self.death_start_windows = [4, 7]


def run_injection(seed: int, data_processed: Path, config: DriftConfig | None = None) -> dict:
    """
    Run all drift-injection scenarios for one seed on the processed dataset in `data_processed`
    (sessions.parquet, features.npy, initial_clusters.joblib). K=10: 7 events (2 SPLIT, 2 MERGE,
    2 RETIRE, 1 CREATE) on separate clusters, remaining clusters are NO_ACTION controls.
    """
    if config is None:
        config = DriftConfig(seed=seed)

    rng = np.random.default_rng(seed)

    dp = data_processed
    sessions = pd.read_parquet(dp / "sessions.parquet")
    features = np.load(dp / "features.npy")
    artifacts = joblib.load(dp / "initial_clusters.joblib")
    kmeans = artifacts["kmeans"]

    # Assign ALL sessions to clusters using initial model
    assignments = kmeans.predict(features)

    logger.info(f"Running drift injection | seed={seed} | sessions={len(sessions):,} | K={kmeans.n_clusters}")

    modified = features.copy()
    ground_truths = []

    # 1. Gradual splits (2 events, varying intensity)
    split_fractions = [0.50, 0.70]  # First split: 50% diverge, second: 70% diverge
    for i, (cluster_id, start_w) in enumerate(zip(config.split_clusters, config.split_start_windows)):
        frac = split_fractions[i]
        centroid = kmeans.cluster_centers_[cluster_id]
        split_direction = rng.standard_normal(centroid.shape)
        split_direction = split_direction / np.linalg.norm(split_direction)

        for w in range(start_w, start_w + config.split_duration):
            if w > sessions["window"].max():
                break
            window_mask = (sessions["window"] == w).values
            cluster_mask = assignments == cluster_id
            target_mask = window_mask & cluster_mask
            if target_mask.sum() == 0:
                continue

            target_indices = np.where(target_mask)[0]
            n_shift = int(len(target_indices) * frac)
            shift_indices = rng.choice(target_indices, size=n_shift, replace=False)
            progress = (w - start_w + 1) / config.split_duration
            shift_magnitude = config.split_magnitude_scale * progress * np.linalg.norm(centroid)
            modified[shift_indices] += split_direction * shift_magnitude

        gt = GroundTruth(
            scenario=f"gradual_split_{i}",
            target_cluster=cluster_id,
            action="SPLIT",
            action_window=start_w + config.split_duration - 1,
            details=f"C{cluster_id}: {int(frac*100)}% members split over W{start_w}-{start_w + config.split_duration - 1}",
        )
        ground_truths.append(gt)
        logger.info(f"  {gt.scenario}: {gt.details}")

    # 2. Sudden merges (2 events) — absorption model.
    # The absorbed cluster (ca) gradually moves its members toward the sibling (cb),
    # so ca shrinks and cb absorbs. Detection signal: ca shrinking + high similarity to cb.
    merge_trajectories = {}  # (ca, cb) -> list of (window, ca_size, similarity)
    for i, ((ca, cb), start_w) in enumerate(zip(config.merge_pairs, config.merge_start_windows)):
        centroid_b = kmeans.cluster_centers_[cb]
        traj = []

        for w in range(start_w, int(sessions["window"].max()) + 1):
            window_mask = (sessions["window"] == w).values

            # Progressive absorption: ca members move toward cb centroid, stronger each window
            progress = min(1.0, (w - start_w + 1) / 3)
            strength = 0.4 + 0.5 * progress  # ~0.567 in the first window (progress 1/3) -> 0.9

            mask_a = window_mask & (assignments == ca)
            if mask_a.sum() > 0:
                indices_a = np.where(mask_a)[0]
                for idx in indices_a:
                    modified[idx] += (centroid_b - modified[idx]) * strength
                modified[indices_a] += rng.standard_normal((len(indices_a), features.shape[1])) * 0.02

        gt = GroundTruth(
            scenario=f"sudden_merge_{i}",
            target_cluster=ca,
            action="MERGE",
            action_window=start_w + 1,
            merge_with=cb,
            details=f"C{ca} absorbed into C{cb} (similar pair) from W{start_w}",
        )
        ground_truths.append(gt)
        logger.info(f"  {gt.scenario}: {gt.details}")

    # 3. Cluster deaths (2 events)
    for i, (cluster_id, start_w) in enumerate(zip(config.death_clusters, config.death_start_windows)):
        other_centroids = np.delete(kmeans.cluster_centers_, cluster_id, axis=0)

        for w in range(start_w, int(sessions["window"].max()) + 1):
            window_mask = (sessions["window"] == w).values
            cluster_mask = assignments == cluster_id
            target_mask = window_mask & cluster_mask
            if target_mask.sum() == 0:
                continue

            target_indices = np.where(target_mask)[0]
            for idx in target_indices:
                dists = np.linalg.norm(other_centroids - modified[idx], axis=1)
                nearest_other = other_centroids[dists.argmin()]
                modified[idx] = nearest_other + rng.standard_normal(features.shape[1]) * 0.02

        gt = GroundTruth(
            scenario=f"cluster_death_{i}",
            target_cluster=cluster_id,
            action="RETIRE",
            action_window=start_w + 2,
            details=f"C{cluster_id} emptied from window {start_w}",
        )
        ground_truths.append(gt)
        logger.info(f"  {gt.scenario}: {gt.details}")

    # 4. New pattern (CREATE) — inject novel coherent sessions from a specific window
    create_start_window = 6
    centroids = kmeans.cluster_centers_
    centroid_mean = centroids.mean(axis=0)

    # Create a novel center genuinely FAR from all existing centroids.
    # Search for a direction that maximizes minimum distance to all centroids.
    avg_centroid_norm = np.linalg.norm(centroids, axis=1).mean()
    best_center, best_min_dist = None, -1
    for _ in range(20):
        d = rng.standard_normal(centroids.shape[1])
        d = d / np.linalg.norm(d)
        candidate = centroid_mean + d * avg_centroid_norm * 2.5
        min_dist = np.linalg.norm(centroids - candidate, axis=1).min()
        if min_dist > best_min_dist:
            best_min_dist, best_center = min_dist, candidate
    novel_center = best_center

    # Growing emergence: 5% at start, ramping to 18%
    create_fracs = {}
    max_w = int(sessions["window"].max())
    for wi, w in enumerate(range(create_start_window, max_w + 1)):
        progress = wi / max(1, (max_w - create_start_window))
        create_fracs[w] = 0.05 + 0.13 * progress  # 5% → 18%

    create_pop_mask = np.zeros(len(sessions), dtype=bool)   # provenance: the novel-pattern sessions
    for w in range(create_start_window, max_w + 1):
        window_mask = (sessions["window"] == w).values
        window_indices = np.where(window_mask)[0]
        if len(window_indices) == 0:
            continue

        frac = create_fracs[w]
        num_to_convert = max(5, int(len(window_indices) * frac))
        convert_indices = rng.choice(window_indices, size=num_to_convert, replace=False)

        # Place them tightly around the novel center (coherent group, low spread)
        for idx in convert_indices:
            modified[idx] = novel_center + rng.standard_normal(features.shape[1]) * 0.02
            create_pop_mask[idx] = True

    gt = GroundTruth(
        scenario="new_pattern",
        target_cluster=-1,
        action="CREATE",
        action_window=create_start_window + 1,
        details=f"Novel coherent pattern emerging from W{create_start_window} (5%→18%), "
                f"min_dist_to_centroids={best_min_dist:.2f}",
    )
    ground_truths.append(gt)
    logger.info(f"  {gt.scenario}: {gt.details}")

    # 5. No-change controls (remaining clusters)
    affected = set(config.split_clusters + [p[0] for p in config.merge_pairs] + [p[1] for p in config.merge_pairs] + config.death_clusters)
    control_clusters = [c for c in range(kmeans.n_clusters) if c not in affected]
    for c in control_clusters:
        ground_truths.append(GroundTruth(
            scenario=f"no_change_C{c}", target_cluster=c,
            action="NO_ACTION", action_window=-1,
            details=f"C{c} untouched (control)",
        ))

    logger.info(f"  Controls: {len(control_clusters)} clusters untouched")

    return {
        "features": modified,
        "sessions": sessions,
        "ground_truths": ground_truths,
        "config": config,
        "original_assignments": assignments,
        "create_pop_mask": create_pop_mask,   # bool[len(sessions)]: the injected CREATE population
    }


def save_injection(result: dict, out_dir: Path):
    """Save injected features, the CREATE-population mask and the ground truth to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "features_injected.npy", result["features"])
    np.save(out_dir / "create_pop_mask.npy", result["create_pop_mask"])

    gt_records = []
    for gt in result["ground_truths"]:
        gt_records.append({
            "scenario": gt.scenario,
            "target_cluster": gt.target_cluster,
            "action": gt.action,
            "action_window": gt.action_window,
            "merge_with": gt.merge_with,
            "details": gt.details,
        })
    pd.DataFrame(gt_records).to_csv(out_dir / "ground_truth.csv", index=False)
    logger.info(f"Saved injection artifacts to {out_dir}")
