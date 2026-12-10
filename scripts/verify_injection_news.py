"""
Optional sanity check: READ-ONLY injection diagnostic for the News-Category experiment (no LLM).

Replays each seed's injected data through the SAME ClusterRegistry the methods use (assign to
nearest centroid + update_stats), WITHOUT any LLM. For every ground-truth event it reports
whether the intended lifecycle signal is actually present in the ASSIGNED members — i.e. is the
ground truth genuinely detectable, before we ask any arbiter to detect it.

This is an honesty guard: the ground truth is calibrated to be real; no detector is tuned to pass.
It also reports, in this dataset's native distance scale, the self-relative residual distribution
the arbiter's CREATE surfacing uses.

Per event it prints:
  SPLIT  — target cluster's assigned-member k=2 split-improvement ratio over windows (lower =
           more sub-structure) + the real-category makeup (did the emerging sub actually pool in?).
  MERGE  — absorbed cluster member trajectory + live-centroid cosine similarity to the survivor
           (should stay high while shrinking; survivor should grow).
  RETIRE — target member trajectory + best-sibling similarity (should die out AND stay isolated).
  CREATE — the held-out category's distance-to-nearest-centroid vs the in-model distribution, and
           what percentile of orphan mass it forms (does a coherent far group actually appear?).

Usage:
  python scripts/verify_injection_news.py --seeds 42
"""
import argparse

import numpy as np
import pandas as pd

import _bootstrap  # noqa: E402
from lifecycle import io  # noqa: E402
from lifecycle.cluster_state import ClusterRegistry  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402


def _split_ratio(member_feats: np.ndarray) -> float:
    """k=2 split-improvement ratio (mean sub-cluster cohesion / parent cohesion); lower = more
    sub-structure. Mirrors the computation in arbiter._build_cluster_report."""
    if len(member_feats) < 6:
        return float("nan")
    parent_coh = np.linalg.norm(member_feats - member_feats.mean(axis=0), axis=1).mean()
    if parent_coh <= 0:
        return float("nan")
    km = KMeans(n_clusters=2, random_state=42, n_init=3).fit(member_feats)
    s0 = member_feats[km.labels_ == 0]
    s1 = member_feats[km.labels_ == 1]
    c0 = np.linalg.norm(s0 - km.cluster_centers_[0], axis=1).mean() if len(s0) else 0.0
    c1 = np.linalg.norm(s1 - km.cluster_centers_[1], axis=1).mean() if len(s1) else 0.0
    return ((c0 + c1) / 2) / parent_coh


def replay(seed: int) -> dict:
    """Replay one seed through the registry; return per-window per-cluster telemetry."""
    artifacts = io.load_initial_model("news")
    km = artifacts["kmeans"]
    labels = artifacts["cluster_labels"]
    di = io.injected_dir("news", seed)
    sessions = pd.read_parquet(di / "articles_injected.parquet")
    features = np.load(di / "features_injected.npy")
    gt = pd.read_csv(di / "ground_truth.csv")

    reg = ClusterRegistry(km, initial_window=0, cluster_labels=labels)
    n_windows = int(sessions["window"].max()) + 1

    # telemetry[w] = dict with per-cluster stats + orphan distribution for that window
    telemetry = []
    for w in range(n_windows):
        m = (sessions["window"] == w).values
        wf = features[m]
        rec = {"window": w, "n": int(m.sum()), "clusters": {}, "orphan": {}}
        if len(wf) == 0:
            telemetry.append(rec)
            continue
        asg = reg.assign_sessions(wf)
        reg.update_stats(wf, asg, w)

        active_ids = reg.active_ids
        live = reg.live_centroids
        sim = cosine_similarity(live) if len(live) >= 2 else np.array([[1.0]])
        w_cats = sessions.loc[m, "category"].values

        for cid in active_ids:
            info = reg.clusters[cid]
            mask = asg == cid
            idx = active_ids.index(cid)
            sib_sim = sim[idx].copy()
            sib_sim[idx] = -1
            nn_idx = int(sib_sim.argmax()) if len(sib_sim) > 1 else -1
            nn_id = active_ids[nn_idx] if nn_idx >= 0 else None
            cats = pd.Series(w_cats[mask]).value_counts().head(4).to_dict() if mask.sum() else {}
            rec["clusters"][cid] = {
                "members": int(mask.sum()),
                "cohesion": info.cohesion_history[-1] if info.cohesion_history else None,
                "z": info.cohesion_z_score,
                "split_ratio": _split_ratio(wf[mask]) if mask.sum() >= 6 else float("nan"),
                "nn_id": nn_id,
                "nn_sim": float(sib_sim[nn_idx]) if nn_idx >= 0 else None,
                "top_cats": cats,
            }

        # Orphan distribution: distance of every article to its NEAREST active centroid, in this
        # dataset's native scale. Report percentiles + how the held-out CREATE category sits.
        cents = reg.centroids
        d_near = np.linalg.norm(wf[:, None, :] - cents[None, :, :], axis=2).min(axis=1)
        rec["orphan"] = {
            "mean": float(d_near.mean()), "p50": float(np.percentile(d_near, 50)),
            "p90": float(np.percentile(d_near, 90)), "p95": float(np.percentile(d_near, 95)),
            "max": float(d_near.max()), "two_x_mean": float(2 * d_near.mean()),
            "d_near": d_near, "cats": w_cats,
        }
        telemetry.append(rec)

    return {"labels": labels, "gt": gt, "telemetry": telemetry, "n_windows": n_windows}


def _fmt_row(vals, w=6, prec=2):
    out = []
    for v in vals:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out.append(f"{'--':>{w}}")
        elif isinstance(v, float):
            out.append(f"{v:>{w}.{prec}f}")
        else:
            out.append(f"{v:>{w}}")
    return " ".join(out)


def report(seed: int):
    r = replay(seed)
    labels, gt, tel, W = r["labels"], r["gt"], r["telemetry"], r["n_windows"]
    hdr = _fmt_row([f"W{w}" for w in range(W)])
    print(f"\n{'='*100}\nSEED {seed}\n{'='*100}")
    print(f"{'':22s} {hdr}")

    def series(cid, key):
        return [t["clusters"].get(cid, {}).get(key) for t in tel]

    for _, e in gt.iterrows():
        act, tc, aw = e["action"], int(e["target_cluster"]), int(e["action_window"])
        if act == "NO_ACTION":
            continue
        name = labels.get(tc, f"C{tc}") if tc >= 0 else e["scenario"]
        print(f"\n--- {act} {e['scenario']}  (target C{tc} '{name}', GT window W{aw}) ---")

        if act == "SPLIT":
            print(f"  members    : {_fmt_row(series(tc,'members'))}")
            print(f"  split_ratio: {_fmt_row(series(tc,'split_ratio'))}   (lower=more sub-structure; want DROP by W{aw})")
            # emerging-sub pooling: show top cats at GT window
            cats = tel[aw]["clusters"].get(tc, {}).get("top_cats", {})
            print(f"  makeup @W{aw}: {cats}")

        elif act == "MERGE":
            surv = int(e["merge_with"])
            print(f"  absorbed C{tc} members: {_fmt_row(series(tc,'members'))}   (want SHRINK from W{aw-1})")
            print(f"  survivor C{surv} members: {_fmt_row(series(surv,'members'))}   (want GROW)")
            # live sim of absorbed to survivor across windows
            sims = []
            for t in tel:
                ci = t["clusters"].get(tc, {})
                sims.append(ci.get("nn_sim") if ci.get("nn_id") == surv else None)
            print(f"  sim(C{tc}->C{surv}) when nearest: {_fmt_row(sims)}   (want HIGH; near-dup)")

        elif act == "RETIRE":
            print(f"  members : {_fmt_row(series(tc,'members'))}   (want ->0 by W{aw})")
            print(f"  nn_sim  : {_fmt_row(series(tc,'nn_sim'))}   (want LOW/isolated, < merge range)")

        elif act == "CREATE":
            ccat = e["scenario"].replace("new_pattern_", "")
            print(f"  held-out category = '{ccat}'; does a coherent FAR orphan mass appear?")
            for w in range(W):
                o = tel[w]["orphan"]
                if not o:
                    continue
                cats = o["cats"]
                cm = cats == ccat
                if cm.sum() == 0:
                    continue
                cd = o["d_near"][cm]
                in_model = o["d_near"][~cm]
                # what fraction of the CREATE category exceeds the absolute 2*mean gate vs p90 rule
                pct_2x = float((cd > o["two_x_mean"]).mean())
                pct_p90 = float((cd > o["p90"]).mean())
                print(f"    W{w}: {ccat} n={cm.sum():>3} | d_near mean={cd.mean():.3f} vs in-model {in_model.mean():.3f} "
                      f"| >2*mean gate: {pct_2x:5.0%} | >p90: {pct_p90:5.0%}")


if __name__ == "__main__":
    parser = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    args = parser.parse_args()
    _bootstrap.apply_roots(args)
    for s in args.seeds:
        report(s)
