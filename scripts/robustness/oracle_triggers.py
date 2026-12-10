"""
Oracle-tuned statistical-trigger UPPER BOUND baseline.

Purpose (question: "were the baselines tuned per dataset?"):
For each dataset we grid-search the statistical-trigger thresholds PER DATASET to
MAXIMIZE mean strict-F1 against the *eval ground truth*. This deliberately uses the
test GT (privileged information the LLM arbiter never sees), so the resulting F1 is an
optimistic UPPER BOUND on what a hand-tuned classical trigger baseline could achieve.

Output contract:
  * Writes ONLY under <RESULTS_ROOT>/robustness/oracle_triggers/.

Reuse / faithfulness:
  * State engine : lifecycle/cluster_state.ClusterRegistry — every state mutation (assign bookkeeping,
                   update_stats, split_cluster, merge_clusters, retire_cluster, create_cluster,
                   cohesion_z_score) is the SAME code the stock baseline calls.
  * Scorer       : lifecycle/evaluation.evaluate_decisions — strict ±2-window matching, strict-CREATE
                   purity, direction-agnostic MERGE.
  * Decision loop: `_run_triggers()` below is a byte-for-byte replica of
                   lifecycle/baselines/statistical_triggers.run()'s trigger loop (same order:
                   SPLIT -> MERGE -> RETIRE -> CREATE, same guards, same constants), with the
                   thresholds lifted into a parameter dict. The ONLY change from the original is
                   that the two O(N*K*D) nearest-centroid distance computations
                   (registry.assign_sessions and the CREATE orphan distances) are computed with
                   scipy.cdist instead of the `x[:,None,:]-c[None,:,:]` broadcast. cdist is
                   numerically identical (max abs diff ~4e-14; identical argmin/min) but ~10x
                   faster and low-memory, which makes the grid tractable. Parity against the
                   stock statistical_triggers run is asserted at startup.

Run:  python scripts/robustness/oracle_triggers.py   (offline; needs step-3 baseline results)
"""
from __future__ import annotations

import os

# Pin BLAS/OpenMP to a single thread PER PROCESS: we parallelize across the 120 grid combos with a
# process Pool, so per-run multithreading would only oversubscribe the 48 cores. Must be set before
# numpy import.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import itertools
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: E402
from lifecycle import config as cf  # noqa: E402
from lifecycle import io  # noqa: E402
from lifecycle.cluster_state import ClusterRegistry  # noqa: E402
from lifecycle.evaluation import evaluate_decisions  # noqa: E402

# The stock baseline (used by the startup parity assertion; its constants are the defaults).
from lifecycle.baselines import statistical_triggers  # noqa: E402

OUT_DIR = None  # set in __main__: <RESULTS_ROOT>/robustness/oracle_triggers

ALL_SEEDS = list(cf.SEEDS)

# Fixed constant carried over unchanged from the baseline (not part of the tuned grid).
ORPHAN_DISTANCE_MULTIPLIER = 2.0

# Paper reference numbers for the verdict table.
REFERENCE = {
    "mooc":      {"llm": 0.348, "llm_variant": "stats_only",
                  "best_baseline": 0.272, "best_baseline_name": "smart_triggers"},
    "news":      {"llm": 0.228, "llm_variant": "combined",
                  "best_baseline": 0.116, "best_baseline_name": "monic"},
    "yoochoose": {"llm": 0.336, "llm_variant": "stats_only",
                  "best_baseline": 0.223, "best_baseline_name": "smart_triggers"},
}

# Threshold grid (modest: 5 x 4 x 3 x 2 = 120 combos per dataset).
GRID = {
    "split_z":      [1.0, 1.5, 2.0, 2.5, 3.0],
    "merge_sim":    [0.85, 0.90, 0.92, 0.95],
    "orphan_frac":  [0.05, 0.10, 0.15],
    "retire_empty": [1, 2],
}

# Default thresholds = the stock baseline's constants (used for the parity check).
DEFAULT_THRESHOLDS = {"split_z": 2.0, "merge_sim": 0.92, "orphan_frac": 0.10, "retire_empty": 2}


# ---------------------------------------------------------------------------
# Decision loop — faithful replica of statistical_triggers.run() with cdist distances.
# ---------------------------------------------------------------------------
def _run_triggers(sessions, features, kmeans_model, ground_truths, thresholds,
                  cluster_labels=None, create_pop_mask=None) -> dict:
    z_split = thresholds["split_z"]
    merge_sim = thresholds["merge_sim"]
    orphan_frac = thresholds["orphan_frac"]
    retire_empty = thresholds["retire_empty"]

    registry = ClusterRegistry(kmeans_model, initial_window=0, cluster_labels=cluster_labels)
    zero_member_windows: dict[int, int] = {}

    for w in range(int(sessions["window"].max()) + 1):
        w_mask = (sessions["window"] == w).values
        w_features = features[w_mask]
        if len(w_features) == 0:
            continue

        # 1. Assign sessions to nearest active centroid (cdist replaces the broadcast; identical).
        centroids = registry.centroids
        active_ids = registry.active_ids
        nearest_idx = cdist(w_features, centroids).argmin(axis=1)
        assignments = np.array([active_ids[i] for i in nearest_idx])

        # 2. Update cluster stats (verbatim registry method).
        registry.update_stats(w_features, assignments, w)

        if w < 2:
            continue

        # --- SPLIT: Z-score on cohesion ---
        for cid, info in list(registry.active_clusters.items()):
            if info.cohesion_z_score >= z_split and info.member_count > 10:
                registry.split_cluster(cid, w_features, assignments, w)

        # --- MERGE: centroid similarity ---
        active_ids = registry.active_ids
        if len(active_ids) >= 2:
            centroids = registry.live_centroids
            sim_matrix = cosine_similarity(centroids)
            for i in range(len(active_ids)):
                for j in range(i + 1, len(active_ids)):
                    if sim_matrix[i, j] > merge_sim:
                        cid_a, cid_b = active_ids[i], active_ids[j]
                        if registry.clusters[cid_a].status == "active" and \
                           registry.clusters[cid_b].status == "active":
                            registry.merge_clusters(cid_a, cid_b, w_features, assignments, w)
                            break  # Only one merge per (i) to avoid cascading (matches baseline)

        # --- RETIRE: no members for N windows ---
        for cid, info in list(registry.active_clusters.items()):
            if info.member_count == 0:
                zero_member_windows[cid] = zero_member_windows.get(cid, 0) + 1
                if zero_member_windows[cid] >= retire_empty:
                    registry.retire_cluster(cid, w)
            else:
                zero_member_windows[cid] = 0

        # --- CREATE: too many orphan sessions ---
        centroids = registry.centroids
        if len(centroids) > 0:
            dists_to_nearest = cdist(w_features, centroids).min(axis=1)
            avg_cohesion = np.mean([
                c.current_cohesion for c in registry.active_clusters.values()
                if c.current_cohesion is not None
            ])
            orphan_threshold = avg_cohesion * ORPHAN_DISTANCE_MULTIPLIER
            orphan_mask = dists_to_nearest > orphan_threshold
            orphan_fraction = orphan_mask.sum() / len(w_features)

            if orphan_fraction > orphan_frac and orphan_mask.sum() >= 5:
                orphan_centroid = w_features[orphan_mask].mean(axis=0)
                frac = (float(create_pop_mask[np.where(w_mask)[0][orphan_mask]].mean())
                        if create_pop_mask is not None else None)
                registry.create_cluster(orphan_centroid, w, create_pop_frac=frac)

    decision_log = registry.get_decisions_summary()
    return {
        "decisions": evaluate_decisions(decision_log, ground_truths),
        "decision_log": decision_log,
    }


# ---------------------------------------------------------------------------
# Per-dataset seed loaders -> (sessions, features, kmeans, cluster_labels, gt_actionable, mask)
# ---------------------------------------------------------------------------
def _loader(dataset):
    def load(seed: int):
        sd = io.load_seed(dataset, seed)
        return sd.sessions, sd.features, sd.kmeans, sd.cluster_labels, sd.gt, sd.create_pop_mask
    return load


LOADERS = {"mooc": _loader("mooc"), "news": _loader("news"), "yoochoose": _loader("yoochoose")}


# ---------------------------------------------------------------------------
# Parity check: replica @ default thresholds must equal the stock baseline exactly.
# ---------------------------------------------------------------------------
def _parity_check():
    print("Parity check (replica @ default thresholds vs stock statistical_triggers.run) ...")
    ok = True
    for ds, loader in LOADERS.items():
        for seed in (42, 456, 7777):
            sessions, features, kmeans, cl, gt, mask = loader(seed)
            mine = _run_triggers(sessions, features, kmeans, gt, DEFAULT_THRESHOLDS,
                                 cluster_labels=cl, create_pop_mask=mask)
            stock = statistical_triggers.run(sessions, features, kmeans, gt,
                                             cluster_labels=cl, create_pop_mask=mask)
            m, s = mine["decisions"], stock["decisions"]
            same = (abs(m["f1"] - s["f1"]) < 1e-9 and m["tp"] == s["tp"]
                    and m["fp"] == s["fp"] and m["fn"] == s["fn"]
                    and len(mine["decision_log"]) == len(stock["decision_log"]))
            flag = "OK" if same else "MISMATCH"
            if not same:
                ok = False
            print(f"  {ds:9s} seed {seed:5d}: replica f1={m['f1']:.4f} tp/fp/fn={m['tp']}/{m['fp']}/{m['fn']} "
                  f"| stock f1={s['f1']:.4f} tp/fp/fn={s['tp']}/{s['fp']}/{s['fn']} -> {flag}")
    if not ok:
        raise SystemExit("Parity check FAILED — replica diverges from stock baseline. Aborting.")
    print("  parity OK\n")


def _run_combo_over_seeds(seed_data: list, combo: dict) -> dict:
    f1s, precs, recs, acts = [], [], [], []
    for (sessions, features, kmeans, cl, gt, mask) in seed_data:
        r = _run_triggers(sessions, features, kmeans, gt, combo,
                          cluster_labels=cl, create_pop_mask=mask)
        d = r["decisions"]
        f1s.append(d["f1"]); precs.append(d["precision"]); recs.append(d["recall"])
        acts.append(len(r["decision_log"]))
    return {
        "mean_f1": float(np.mean(f1s)), "std_f1": float(np.std(f1s)),
        "mean_precision": float(np.mean(precs)), "mean_recall": float(np.mean(recs)),
        "mean_actions": float(np.mean(acts)),
    }


# Module-global seed_data for the current dataset — set before the Pool is forked so worker
# processes inherit the (large, read-only) feature arrays via copy-on-write instead of pickling.
_SEED_DATA: list | None = None


def _worker(combo: dict) -> dict:
    return {**combo, **_run_combo_over_seeds(_SEED_DATA, combo)}


N_WORKERS = max(1, min(32, mp.cpu_count() - 2))


def main():
    _parity_check()

    global _SEED_DATA
    combos = [dict(zip(GRID.keys(), vals)) for vals in itertools.product(*GRID.values())]
    print(f"Grid size: {len(combos)} combos x {len(ALL_SEEDS)} seeds = "
          f"{len(combos) * len(ALL_SEEDS)} runs per dataset | workers={N_WORKERS}\n", flush=True)

    ctx = mp.get_context("fork")
    full_grid_rows, best_rows = [], []

    for ds, loader in LOADERS.items():
        print(f"=== {ds.upper()} ===  loading {len(ALL_SEEDS)} seeds ...", flush=True)
        _SEED_DATA = [loader(s) for s in ALL_SEEDS]
        print(f"  loaded. sweeping {len(combos)} threshold combos across {N_WORKERS} workers ...",
              flush=True)

        results = []
        best = None
        done = 0
        with ctx.Pool(processes=N_WORKERS) as pool:  # forked here → inherits _SEED_DATA
            for res in pool.imap_unordered(_worker, combos):
                results.append(res)
                done += 1
                if best is None or res["mean_f1"] > best["mean_f1"]:
                    best = res
                if done % 20 == 0 or done == len(combos):
                    print(f"  [{done:3d}/{len(combos)}] best mean_f1={best['mean_f1']:.4f} "
                          f"(z={best['split_z']}, sim={best['merge_sim']}, "
                          f"orphan={best['orphan_frac']}, retire={best['retire_empty']})", flush=True)
        for res in results:
            full_grid_rows.append({"dataset": ds, **res})

        # Deterministic best: max mean_f1, tie-broken by a stable threshold ordering (imap_unordered
        # returns in arbitrary order, so recompute rather than trust the streaming `best`).
        best = max(results, key=lambda r: (round(r["mean_f1"], 6), -r["split_z"],
                                           -r["merge_sim"], -r["orphan_frac"], -r["retire_empty"]))

        ref = REFERENCE[ds]
        margin = best["mean_f1"] - ref["llm"]
        verdict = "BEATS" if margin > 0.005 else ("below" if margin < -0.005 else "matches")
        best_rows.append({
            "dataset": ds,
            "best_split_z": best["split_z"], "best_merge_sim": best["merge_sim"],
            "best_orphan_frac": best["orphan_frac"], "best_retire_empty": best["retire_empty"],
            "oracle_mean_f1": round(best["mean_f1"], 4), "oracle_std_f1": round(best["std_f1"], 4),
            "oracle_mean_precision": round(best["mean_precision"], 4),
            "oracle_mean_recall": round(best["mean_recall"], 4),
            "oracle_mean_actions": round(best["mean_actions"], 2),
            "llm_f1": ref["llm"], "llm_variant": ref["llm_variant"],
            "current_best_baseline_f1": ref["best_baseline"],
            "current_best_baseline_name": ref["best_baseline_name"],
            "oracle_vs_llm_margin": round(margin, 4),
            "oracle_vs_current_baseline_margin": round(best["mean_f1"] - ref["best_baseline"], 4),
            "verdict_vs_llm": verdict,
        })
        print(f"  BEST {ds}: mean_f1={best['mean_f1']:.4f}+/-{best['std_f1']:.4f} "
              f"| LLM={ref['llm']} -> {verdict} | prev_best_baseline={ref['best_baseline']}\n", flush=True)

    # ------------------------------------------------------------------
    # Save outputs (ONLY under <RESULTS_ROOT>/robustness/oracle_triggers/).
    # ------------------------------------------------------------------
    pd.DataFrame(full_grid_rows).to_csv(OUT_DIR / "oracle_grid_full.csv", index=False)
    best_df = pd.DataFrame(best_rows)
    best_df.to_csv(OUT_DIR / "oracle_triggers_best.csv", index=False)

    lines = [
        "ORACLE-TUNED STATISTICAL-TRIGGER UPPER BOUND",
        "=" * 70,
        "Per-dataset thresholds grid-searched to MAXIMIZE mean strict-F1 against the",
        "eval ground truth (privileged / oracle info the LLM never sees). Optimistic",
        "UPPER BOUND for a hand-tuned classical trigger baseline.",
        f"Grid: split_z{GRID['split_z']} x merge_sim{GRID['merge_sim']} x "
        f"orphan_frac{GRID['orphan_frac']} x retire_empty{GRID['retire_empty']} "
        f"= {len(combos)} combos, {len(ALL_SEEDS)} seeds each.",
        "",
    ]
    for r in best_rows:
        lines += [
            f"[{r['dataset'].upper()}]",
            f"  oracle-tuned trigger F1 = {r['oracle_mean_f1']:.4f} +/- {r['oracle_std_f1']:.4f}"
            f"  (P={r['oracle_mean_precision']:.3f} R={r['oracle_mean_recall']:.3f} "
            f"actions={r['oracle_mean_actions']:.1f})",
            f"  winning thresholds: split_z={r['best_split_z']}, merge_sim={r['best_merge_sim']}, "
            f"orphan_frac={r['best_orphan_frac']}, retire_empty={r['best_retire_empty']}",
            f"  LLM ({r['llm_variant']}) = {r['llm_f1']}  ->  oracle {r['verdict_vs_llm']} LLM "
            f"(margin {r['oracle_vs_llm_margin']:+.4f})",
            f"  prev best baseline ({r['current_best_baseline_name']}) = "
            f"{r['current_best_baseline_f1']}  ->  oracle margin over it "
            f"{r['oracle_vs_current_baseline_margin']:+.4f}",
            "",
        ]
    summary_txt = "\n".join(lines)
    (OUT_DIR / "oracle_summary.txt").write_text(summary_txt)

    print(summary_txt)
    print(f"\nOutputs:\n  {OUT_DIR / 'oracle_triggers_best.csv'}\n  "
          f"{OUT_DIR / 'oracle_grid_full.csv'}\n  {OUT_DIR / 'oracle_summary.txt'}")


if __name__ == "__main__":
    import argparse
    ap = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter))
    _bootstrap.apply_roots(ap.parse_args())
    OUT_DIR = io.results_dir() / "robustness" / "oracle_triggers"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    main()
