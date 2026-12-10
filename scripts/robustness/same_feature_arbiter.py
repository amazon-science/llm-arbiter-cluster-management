"""
Robustness: same-numeric-feature, non-LLM arbiter (paper supplement, Table "Same-numeric-feature
learned arbiter"). Offline: no LLM calls; needs only the injected data from steps 1-2.

  python scripts/robustness/same_feature_arbiter.py

WHY (the question this answers)
-------------------------------
The LLM arbiter's win could, in principle, come merely from the RICH per-cluster
feature report it is handed each window rather than from any reasoning over that
report. This script trains a simple, standard supervised classifier on the EXACT
same numeric signals the LLM arbiter sees in `_build_cluster_report` /
`_build_orphan_analysis`, then scores its decisions with the SAME strict scorer
(`evaluation.evaluate_decisions`, +/-2 window matching, strict CREATE purity,
direction-agnostic MERGE). If this learned "same-feature, minus reasoning"
model stays well below the LLM, the win is attributable to reasoning, not the
feature report.

DECISION STRUCTURE (mirrors the statistical/smart triggers — the fair comparator)
---------------------------------------------------------------------------------
Each action type is decided by the mechanism that the numeric signal naturally
supports, exactly as the trigger baselines do (each trigger owns one action):

  * SPLIT / RETIRE  -> a single per-cluster MULTICLASS classifier over
                       {NO_ACTION, SPLIT, RETIRE}. Features = the per-cluster
                       numeric signals from the arbiter report + dataset label
                       richness + per-window residual/orphan stats. A decision is
                       emitted for every (cluster, window>=2) the model predicts
                       SPLIT or RETIRE (triggers likewise fire whenever their
                       condition holds).
  * MERGE           -> decided from the pairwise nearest-neighbor cosine
                       similarity feature (the same signal the triggers merge on).
                       A similarity THRESHOLD is LEARNED on the training folds
                       (swept to maximize MERGE-F1 on training seeds); at test
                       time a cluster whose nearest-neighbor similarity exceeds
                       the threshold is merged with that neighbor (pairs deduped).
  * CREATE          -> decided from the per-window residual/orphan features. An
                       orphan-percentage THRESHOLD is LEARNED on the training
                       folds (swept to maximize CREATE-F1). At test time, when a
                       window's orphan-% exceeds the threshold, a CREATE fires,
                       reproducing the arbiter's execution geometry exactly
                       (percentile-85 orphan mass, >=3 members) so that the
                       recorded `create_pop_frac` feeds the SAME strict-CREATE
                       scorer.

Rows whose GT action is MERGE or CREATE are labeled NO_ACTION for the multiclass
model (those actions are handled by their own mechanism), matching the "one
mechanism per action" structure of the trigger baselines.

FEATURES (all from the arbiter report; NO raw window index -> no leakage of the
injection schedule):
  per-cluster: member_count, current_cohesion, cohesion_z_score,
               nn_similarity (max cosine sim to another live centroid),
               split_ratio (k=2 improvement; NaN if <6 members),
               dist_mean, dist_std
  window-level context: orphan_count, orphan_pct, orphan_cohesion_ratio,
               n_active_clusters, n_sessions
  dataset-level: label richness (0.17 YooChoose / 0.50 MOOC / 0.695 News)

MODEL: sklearn HistGradientBoostingClassifier (handles NaN natively), balanced
class weights (rows are dominated by NO_ACTION).

PROTOCOLS (both reported):
  (A) PER-DATASET leave-one-seed-out CV: train on 14 seeds, predict the held-out
      seed, rotate over all 15. Gives the classifier its best shot (in-domain).
  (B) CROSS-DATASET transfer: train on two datasets (all seeds), test on the
      third (all seeds). Matches the LLM's zero-per-dataset-tuning transfer.

LEAKAGE GUARDS: a test seed's rows never appear in training (A rotates seeds; B
holds out a whole dataset). No raw window index is used as a feature.

OUTPUTS (<RESULTS_ROOT>/robustness/same_feature/ only):
  same_feature_f1.csv            per dataset x protocol: F1 mean/std, precision,
                                 recall, mean #actions, per-action tp/fp/fn
  same_feature_summary.txt       side-by-side vs the paper's LLM numbers
  per_seed_scores.csv            raw per-(dataset,seed,protocol) scores
"""
from __future__ import annotations

import os

# Single-thread the numeric libs BEFORE importing numpy/sklearn. This script calls
# KMeans(k=2) thousands of times on a many-core box; letting each call spawn its own
# BLAS/OpenMP thread pool causes catastrophic oversubscription/contention (observed
# ~24x CPU but ~50x slower wall time). One thread per call + our own outer loop is far
# faster here.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: E402
from lifecycle import config as cf  # noqa: E402
from lifecycle import io  # noqa: E402
from lifecycle.arbiter import ORPHAN_STD_MULTIPLIER  # noqa: E402
from lifecycle.cluster_state import ClusterRegistry  # noqa: E402
from lifecycle.evaluation import CREATE_MIN_PURITY, evaluate_decisions  # noqa: E402

OUT_DIR = None  # set in __main__ (<RESULTS_ROOT>/robustness/same_feature)

SEEDS = cf.SEEDS

# Dataset-level label richness (values used throughout the paper).
RICHNESS = dict(cf.RICHNESS)

# Paper headline numbers for the side-by-side summary (LLM = policy-selected arbiter mode per
# dataset; best_baseline = strongest deployable non-LLM baseline per dataset).
LLM_F1 = {"mooc": 0.348, "news": 0.228, "yoochoose": 0.336}
BEST_BASELINE_F1 = {"mooc": 0.272, "news": 0.116, "yoochoose": 0.223}

MULTICLASS_LABELS = ["NO_ACTION", "SPLIT", "RETIRE"]


def load_seed(dataset: str, seed: int):
    """Return sessions, features, kmeans, cluster_labels, gt(full), create_pop_mask."""
    sd = io.load_seed(dataset, seed)
    return sd.sessions, sd.features, sd.kmeans, sd.cluster_labels, sd.gt_full, sd.create_pop_mask


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION — replay the per-window loop WITHOUT structural actions
# (K fixed), exactly as _build_cluster_report does at w>=2.
# ═══════════════════════════════════════════════════════════════════════════════
def _split_ratio(member_features: np.ndarray, centroid: np.ndarray) -> float:
    """k=2 split-improvement ratio (mean sub-cluster cohesion / parent cohesion).
    Lower = more sub-structure. NaN if too few members (matches report guard)."""
    if len(member_features) < 6:
        return np.nan
    parent = np.linalg.norm(member_features - centroid, axis=1).mean()
    if parent <= 0:
        return np.nan
    km2 = KMeans(n_clusters=2, random_state=42, n_init=3)
    sub = km2.fit_predict(member_features)
    s0, s1 = member_features[sub == 0], member_features[sub == 1]
    c0 = np.linalg.norm(s0 - km2.cluster_centers_[0], axis=1).mean() if len(s0) else 0.0
    c1 = np.linalg.norm(s1 - km2.cluster_centers_[1], axis=1).mean() if len(s1) else 0.0
    return ((c0 + c1) / 2) / parent


def build_rows(dataset: str, seed: int):
    """Return (cluster_rows_df, window_rows_df) for one (dataset, seed).

    cluster_rows: one row per (cluster, window>=2) with per-cluster + window-level
                  features, plus multiclass label and MERGE partner/label.
    window_rows:  one row per (window>=2) with orphan features, CREATE label, and a
                  precomputed create_pop_frac / fireable flag (arbiter's percentile-85
                  execution geometry) so a fired CREATE is scored strictly.
    """
    sessions, features, kmeans, cluster_labels, gt, create_pop_mask = load_seed(dataset, seed)
    richness = RICHNESS[dataset]

    # GT lookups (actionable only).
    gt_act = gt[gt["action"] != "NO_ACTION"]
    split_retire_gt = {}  # cluster_id -> list of (action, window)
    merge_windows = []    # list of (window, {pair})
    create_windows = []   # list of window
    for _, r in gt_act.iterrows():
        a = r["action"]
        w = int(r["action_window"])
        tc = int(r["target_cluster"])
        if a in ("SPLIT", "RETIRE"):
            split_retire_gt.setdefault(tc, []).append((a, w))
        elif a == "MERGE":
            mw = r.get("merge_with")
            pair = {tc}
            if mw is not None and not (isinstance(mw, float) and np.isnan(mw)):
                pair.add(int(mw))
            merge_windows.append((w, pair))
        elif a == "CREATE":
            create_windows.append(w)

    def sr_label(cid, w):
        for a, gw in split_retire_gt.get(cid, []):
            if abs(w - gw) <= 2:
                return a
        return "NO_ACTION"

    def merge_label(cid, w):
        for gw, pair in merge_windows:
            if abs(w - gw) <= 2 and cid in pair:
                return 1
        return 0

    def create_label(w):
        return int(any(abs(w - gw) <= 2 for gw in create_windows))

    registry = ClusterRegistry(kmeans, initial_window=0, cluster_labels=cluster_labels)
    cluster_rows, window_rows = [], []
    max_w = int(sessions["window"].max())

    for w in range(max_w + 1):
        w_mask = (sessions["window"] == w).values
        w_features = features[w_mask]
        if len(w_features) == 0:
            continue
        w_global_idx = np.where(w_mask)[0]

        assignments = registry.assign_sessions(w_features)
        registry.update_stats(w_features, assignments, w)
        if w < 2:
            continue  # no structural actions applied -> K stays fixed (as report does)

        active = registry.active_clusters
        active_ids = registry.active_ids
        live_centroids = registry.live_centroids
        sim_matrix = cosine_similarity(live_centroids) if len(live_centroids) >= 2 else np.array([[1.0]])
        centroids = registry.centroids

        # ---- window-level residual / orphan stats (mirrors _build_orphan_analysis) ----
        dists_to_nearest = np.linalg.norm(
            w_features[:, None, :] - centroids[None, :, :], axis=2
        ).min(axis=1)
        avg_d, std_d = dists_to_nearest.mean(), dists_to_nearest.std()
        orphan_mask = dists_to_nearest > (avg_d + ORPHAN_STD_MULTIPLIER * std_d)
        n_orphans = int(orphan_mask.sum())
        orphan_pct = n_orphans / len(w_features) * 100.0
        if n_orphans >= 5:
            of = w_features[orphan_mask]
            oc = np.linalg.norm(of - of.mean(axis=0), axis=1).mean()
            avg_coh = np.mean([c.current_cohesion for c in active.values()
                               if c.current_cohesion is not None]) if active else 1.0
            orphan_cohesion_ratio = oc / avg_coh if avg_coh > 0 else 999.0
        else:
            orphan_cohesion_ratio = np.nan

        # CREATE execution geometry (arbiter uses percentile-85 orphan mass, >=3 members).
        exec_mask = dists_to_nearest > np.percentile(dists_to_nearest, 85)
        create_fireable = bool(exec_mask.sum() >= 3)
        if create_fireable and create_pop_mask is not None:
            create_frac = float(create_pop_mask[w_global_idx[exec_mask]].mean())
        else:
            create_frac = None  # None -> window-only match in scorer (matches arbiter)

        window_rows.append({
            "dataset": dataset, "seed": seed, "window": w,
            "orphan_count": n_orphans, "orphan_pct": orphan_pct,
            "orphan_cohesion_ratio": orphan_cohesion_ratio,
            "n_active": len(active_ids), "n_sessions": len(w_features),
            "richness": richness,
            "create_label": create_label(w),
            "create_fireable": create_fireable, "create_frac": create_frac,
        })

        # ---- per-cluster rows ----
        for idx, cid in enumerate(active_ids):
            info = active[cid]
            mmask = assignments == cid
            mfeat = w_features[mmask]

            # nearest-neighbor cosine similarity + partner id
            if len(active_ids) >= 2:
                s = sim_matrix[idx].copy()
                s[idx] = -1.0
                j = int(s.argmax())
                nn_sim = float(s[j])
                nn_partner = active_ids[j]
            else:
                nn_sim, nn_partner = 0.0, -1

            if len(mfeat) > 1:
                internal = np.linalg.norm(mfeat - info.centroid, axis=1)
                dist_mean, dist_std = float(internal.mean()), float(internal.std())
            else:
                dist_mean, dist_std = np.nan, np.nan

            cluster_rows.append({
                "dataset": dataset, "seed": seed, "window": w, "cluster": cid,
                # features
                "member_count": info.member_count,
                "current_cohesion": info.current_cohesion if info.current_cohesion is not None else np.nan,
                "cohesion_z": info.cohesion_z_score,
                "nn_similarity": nn_sim,
                "split_ratio": _split_ratio(mfeat, info.centroid),
                "dist_mean": dist_mean, "dist_std": dist_std,
                "orphan_count": n_orphans, "orphan_pct": orphan_pct,
                "orphan_cohesion_ratio": orphan_cohesion_ratio,
                "n_active": len(active_ids), "n_sessions": len(w_features),
                "richness": richness,
                # partner + labels
                "nn_partner": nn_partner,
                "sr_label": sr_label(cid, w),
                "merge_label": merge_label(cid, w),
            })

    return pd.DataFrame(cluster_rows), pd.DataFrame(window_rows)


CLUSTER_FEATURES = [
    "member_count", "current_cohesion", "cohesion_z", "nn_similarity",
    "split_ratio", "dist_mean", "dist_std", "orphan_count", "orphan_pct",
    "orphan_cohesion_ratio", "n_active", "n_sessions", "richness",
]


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL + THRESHOLD LEARNING
# ═══════════════════════════════════════════════════════════════════════════════
def fit_multiclass(train_df: pd.DataFrame) -> HistGradientBoostingClassifier:
    X = train_df[CLUSTER_FEATURES].to_numpy(dtype=float)
    y = train_df["sr_label"].to_numpy()
    clf = HistGradientBoostingClassifier(
        random_state=42, max_iter=200, learning_rate=0.1,
        class_weight="balanced",
    )
    clf.fit(X, y)
    return clf


def _score_action_f1(decisions, gt_full, action):
    """F1 for a single action type from evaluate_decisions per_action counts."""
    res = evaluate_decisions(decisions, gt_full)
    pa = res["per_action"][action]
    tp, fp, fn = pa["tp"], pa["fp"], pa["fn"]
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * p * r / (p + r) if (p + r) else 0.0


def merge_decisions_for_seed(cluster_df_seed: pd.DataFrame, tau: float):
    """Generate MERGE decisions for one seed given a similarity threshold.
    Dedupe symmetric pairs within a window."""
    decs = []
    for w, wdf in cluster_df_seed.groupby("window"):
        seen = set()
        for _, row in wdf.iterrows():
            if row["nn_similarity"] > tau and row["nn_partner"] >= 0:
                a, b = int(row["cluster"]), int(row["nn_partner"])
                key = frozenset((a, b))
                if key in seen:
                    continue
                seen.add(key)
                decs.append({"window": int(w), "action": "MERGE",
                             "target_cluster": a, "merge_with": b,
                             "create_pop_frac": None})
    return decs


def create_decisions_for_seed(window_df_seed: pd.DataFrame, thr: float):
    """Generate CREATE decisions for one seed when orphan_pct exceeds threshold
    and the arbiter's execution geometry could fire (>=3 orphan members)."""
    decs = []
    for _, row in window_df_seed.iterrows():
        if row["orphan_pct"] > thr and row["create_fireable"]:
            decs.append({"window": int(row["window"]), "action": "CREATE",
                         "target_cluster": -1, "merge_with": None,
                         "create_pop_frac": row["create_frac"]})
    return decs


def learn_merge_tau(train_cluster_df, gt_by_seed):
    """Sweep similarity thresholds; pick the one maximizing mean MERGE-F1 over train seeds."""
    sims = train_cluster_df["nn_similarity"].to_numpy()
    cand = np.unique(np.quantile(sims, np.linspace(0.5, 0.999, 40)))
    best_tau, best_f1 = float(cand.max()) + 1.0, -1.0  # default: never merge
    for tau in cand:
        f1s = []
        for (ds, seed), sdf in train_cluster_df.groupby(["dataset", "seed"]):
            decs = merge_decisions_for_seed(sdf, tau)
            f1s.append(_score_action_f1(decs, gt_by_seed[(ds, seed)], "MERGE"))
        m = float(np.mean(f1s))
        if m > best_f1:
            best_f1, best_tau = m, float(tau)
    return best_tau


def learn_create_thr(train_window_df, gt_by_seed):
    """Sweep orphan-% thresholds; pick the one maximizing mean CREATE-F1 over train seeds."""
    pcts = train_window_df["orphan_pct"].to_numpy()
    cand = np.unique(np.quantile(pcts, np.linspace(0.0, 0.99, 40)))
    best_thr, best_f1 = float(cand.max()) + 1.0, -1.0  # default: never create
    for thr in cand:
        f1s = []
        for (ds, seed), sdf in train_window_df.groupby(["dataset", "seed"]):
            decs = create_decisions_for_seed(sdf, thr)
            f1s.append(_score_action_f1(decs, gt_by_seed[(ds, seed)], "CREATE"))
        m = float(np.mean(f1s))
        if m > best_f1:
            best_f1, best_thr = m, float(thr)
    return best_thr


def predict_seed_decisions(clf, tau, thr, cluster_df_seed, window_df_seed):
    """Full decision list for one held-out seed."""
    decs = []
    # SPLIT / RETIRE from multiclass
    X = cluster_df_seed[CLUSTER_FEATURES].to_numpy(dtype=float)
    preds = clf.predict(X)
    for pred, (_, row) in zip(preds, cluster_df_seed.iterrows()):
        if pred in ("SPLIT", "RETIRE"):
            decs.append({"window": int(row["window"]), "action": pred,
                         "target_cluster": int(row["cluster"]),
                         "merge_with": None, "create_pop_frac": None})
    decs += merge_decisions_for_seed(cluster_df_seed, tau)
    decs += create_decisions_for_seed(window_df_seed, thr)
    return decs


# ═══════════════════════════════════════════════════════════════════════════════
# BUILD ALL ROWS ONCE
# ═══════════════════════════════════════════════════════════════════════════════
def build_all():
    cluster_all, window_all, gt_by_seed = [], [], {}
    for ds in ["mooc", "news", "yoochoose"]:
        for seed in SEEDS:
            cdf, wdf = build_rows(ds, seed)
            cluster_all.append(cdf)
            window_all.append(wdf)
            # full gt for scoring
            _, _, _, _, gt, _ = load_seed(ds, seed)
            gt_by_seed[(ds, seed)] = gt
        print(f"  built rows: {ds}", flush=True)
    return (pd.concat(cluster_all, ignore_index=True),
            pd.concat(window_all, ignore_index=True), gt_by_seed)


def score_seed(decs, gt_full):
    r = evaluate_decisions(decs, gt_full)
    return {"precision": r["precision"], "recall": r["recall"], "f1": r["f1"],
            "tp": r["tp"], "fp": r["fp"], "fn": r["fn"], "num_actions": len(decs)}


# ═══════════════════════════════════════════════════════════════════════════════
# PROTOCOL A — per-dataset leave-one-seed-out
# ═══════════════════════════════════════════════════════════════════════════════
def protocol_A(cluster_all, window_all, gt_by_seed):
    rows = []
    for ds in ["mooc", "news", "yoochoose"]:
        cds = cluster_all[cluster_all["dataset"] == ds]
        wds = window_all[window_all["dataset"] == ds]
        for test_seed in SEEDS:
            tr_c = cds[cds["seed"] != test_seed]
            tr_w = wds[wds["seed"] != test_seed]
            te_c = cds[cds["seed"] == test_seed]
            te_w = wds[wds["seed"] == test_seed]
            gt_train = {k: v for k, v in gt_by_seed.items() if k[0] == ds and k[1] != test_seed}
            clf = fit_multiclass(tr_c)
            tau = learn_merge_tau(tr_c, gt_train)
            thr = learn_create_thr(tr_w, gt_train)
            decs = predict_seed_decisions(clf, tau, thr, te_c, te_w)
            sc = score_seed(decs, gt_by_seed[(ds, test_seed)])
            sc.update({"dataset": ds, "seed": test_seed, "protocol": "A_per_dataset_LOSO",
                       "merge_tau": tau, "create_thr": thr})
            rows.append(sc)
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# PROTOCOL B — cross-dataset (train on two, test on the third)
# ═══════════════════════════════════════════════════════════════════════════════
def protocol_B(cluster_all, window_all, gt_by_seed):
    rows = []
    all_ds = ["mooc", "news", "yoochoose"]
    for test_ds in all_ds:
        train_ds = [d for d in all_ds if d != test_ds]
        tr_c = cluster_all[cluster_all["dataset"].isin(train_ds)]
        tr_w = window_all[window_all["dataset"].isin(train_ds)]
        gt_train = {k: v for k, v in gt_by_seed.items() if k[0] in train_ds}
        clf = fit_multiclass(tr_c)
        tau = learn_merge_tau(tr_c, gt_train)
        thr = learn_create_thr(tr_w, gt_train)
        for test_seed in SEEDS:
            te_c = cluster_all[(cluster_all["dataset"] == test_ds) & (cluster_all["seed"] == test_seed)]
            te_w = window_all[(window_all["dataset"] == test_ds) & (window_all["seed"] == test_seed)]
            decs = predict_seed_decisions(clf, tau, thr, te_c, te_w)
            sc = score_seed(decs, gt_by_seed[(test_ds, test_seed)])
            sc.update({"dataset": test_ds, "seed": test_seed, "protocol": "B_cross_dataset",
                       "merge_tau": tau, "create_thr": thr})
            rows.append(sc)
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# AGGREGATE + REPORT
# ═══════════════════════════════════════════════════════════════════════════════
def aggregate(per_seed: pd.DataFrame) -> pd.DataFrame:
    agg = []
    for (ds, proto), g in per_seed.groupby(["dataset", "protocol"]):
        agg.append({
            "dataset": ds, "protocol": proto,
            "f1_mean": g["f1"].mean(), "f1_std": g["f1"].std(),
            "precision_mean": g["precision"].mean(), "recall_mean": g["recall"].mean(),
            "num_actions_mean": g["num_actions"].mean(),
            "tp_sum": g["tp"].sum(), "fp_sum": g["fp"].sum(), "fn_sum": g["fn"].sum(),
            "llm_f1": LLM_F1[ds], "best_baseline_f1": BEST_BASELINE_F1[ds],
        })
    return pd.DataFrame(agg).sort_values(["dataset", "protocol"]).reset_index(drop=True)


def verdict(sf_f1, llm_f1):
    if sf_f1 > llm_f1 + 0.01:
        return "BEATS LLM"
    if sf_f1 >= llm_f1 - 0.01:
        return "MATCHES LLM"
    return "below LLM"


def write_summary(agg: pd.DataFrame):
    lines = []
    lines.append("SAME-FEATURE (non-LLM) ARBITER — F1 vs the paper's LLM numbers")
    lines.append("=" * 78)
    lines.append("Trains a HistGradientBoosting classifier + learned MERGE/CREATE thresholds")
    lines.append("on the EXACT numeric features the LLM arbiter's report exposes; scored with")
    lines.append("the same strict scorer (evaluation.evaluate_decisions).")
    lines.append("")
    lines.append(f"{'dataset':<11}{'protocol':<22}{'SF F1 (mean±std)':<22}"
                 f"{'LLM':<8}{'best base':<11}verdict")
    lines.append("-" * 78)
    for _, r in agg.iterrows():
        sf = f"{r['f1_mean']:.3f} ± {r['f1_std']:.3f}"
        lines.append(f"{r['dataset']:<11}{r['protocol']:<22}{sf:<22}"
                     f"{r['llm_f1']:<8.3f}{r['best_baseline_f1']:<11.3f}"
                     f"{verdict(r['f1_mean'], r['llm_f1'])}")
    lines.append("")
    lines.append("Interpretation: SF F1 well below LLM F1 => the LLM's win is NOT explained by")
    lines.append("the rich feature report alone; it requires the reasoning layer over that report.")
    (OUT_DIR / "same_feature_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    print("Building feature rows (replaying per-window loop, K fixed)...")
    cluster_all, window_all, gt_by_seed = build_all()
    cluster_all.to_csv(OUT_DIR / "cluster_feature_rows.csv", index=False)
    window_all.to_csv(OUT_DIR / "window_feature_rows.csv", index=False)

    print("Protocol A: per-dataset leave-one-seed-out ...")
    a = protocol_A(cluster_all, window_all, gt_by_seed)
    print("Protocol B: cross-dataset transfer ...")
    b = protocol_B(cluster_all, window_all, gt_by_seed)

    per_seed = pd.concat([a, b], ignore_index=True)
    per_seed.to_csv(OUT_DIR / "per_seed_scores.csv", index=False)

    agg = aggregate(per_seed)
    agg.to_csv(OUT_DIR / "same_feature_f1.csv", index=False)
    write_summary(agg)
    print(f"\nOutputs written to {OUT_DIR}")


if __name__ == "__main__":
    import argparse
    ap = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter))
    _bootstrap.apply_roots(ap.parse_args())
    OUT_DIR = io.results_dir() / "robustness" / "same_feature"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    main()
