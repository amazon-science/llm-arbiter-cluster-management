"""
Oracle-tuned SMART-trigger UPPER BOUND baseline.

Purpose (question: "was even the STRONGEST classical baseline tuned per dataset?"):
`smart_triggers` is the strongest hand-tuned deterministic (no-LLM) lifecycle baseline. A prior
experiment (oracle_triggers.py -> <RESULTS_ROOT>/robustness/oracle_triggers/) already oracle-tuned the WEAKER
`statistical_triggers` family and landed BELOW even the untuned smart triggers. This script closes
the loop: it oracle-tunes the SMART-trigger family PER DATASET to MAXIMIZE mean strict-F1 against
the *eval ground truth* (privileged info the LLM arbiter never sees). The resulting F1 is therefore
an optimistic UPPER BOUND on what a hand-tuned classical trigger paradigm could achieve.

Output contract:
  * Writes ONLY under <RESULTS_ROOT>/robustness/oracle_smart_triggers/.

Reuse / faithfulness:
  * State engine : lifecycle/cluster_state.ClusterRegistry — every state mutation (assign_sessions,
                   update_stats, split_cluster, merge_clusters, retire_cluster, create_cluster,
                   cohesion_z_score) is the SAME code the stock baseline calls.
  * Scorer       : lifecycle/evaluation.evaluate_decisions — strict +-2-window matching, strict-CREATE
                   purity, direction-agnostic MERGE.
  * Decision loop: `_run_smart()` below is a faithful replica of lifecycle/baselines/smart_triggers.run()
                   with all tunable constants lifted into a `params` dict. Decision ORDER and
                   every guard are byte-for-byte the original. The distance computations are kept
                   as the original numpy broadcast (identical to the registry's own assign_sessions)
                   — the runtime is dominated by the thousands of KMeans(k=2) split/split-guard fits,
                   NOT the distances, so no cdist substitution is needed and parity is guaranteed by
                   construction. Parity against the main experiment's smart_triggers decision logs AND
                   its per-seed f1/tp/fp/fn (experiment_results.csv) is asserted at startup.

Search: coordinate descent from the stock defaults + 2 random restarts, 3 passes each, memoized.
Deliberately generous to the baseline (it is an upper bound).

Run:  python scripts/robustness/oracle_smart_triggers.py   (offline; needs step-3 baseline results)
"""
from __future__ import annotations

import os

# Pin BLAS/OpenMP to a single thread PER PROCESS: we parallelize the (params x seed) grid across a
# process Pool, so per-run multithreading would only oversubscribe the box (prior experiment hit a
# ~50x slowdown without this). MUST be set before numpy import.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import multiprocessing as mp
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans as KM2
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: E402
from lifecycle import config as cf  # noqa: E402
from lifecycle import io  # noqa: E402
from lifecycle.cluster_state import ClusterRegistry  # noqa: E402
from lifecycle.evaluation import evaluate_decisions  # noqa: E402

# The stock baseline (used by the startup parity assertion; its constants are the defaults).
from lifecycle.baselines import smart_triggers  # noqa: E402

OUT_DIR = None  # set in __main__: <RESULTS_ROOT>/robustness/oracle_smart_triggers

ALL_SEEDS = list(cf.SEEDS)

# ---------------------------------------------------------------------------
# Fixed constants carried over unchanged from the baseline (NOT part of the tuned grid).
# ---------------------------------------------------------------------------
CREATE_EXEC_PERCENTILE = 85        # line 183 (orphan mass extraction at execution)
CREATE_EXEC_MIN_ORPHANS = 3        # line 184
SPLIT_GUARD_MIN_MEMBERS = 6        # line 199

# ---------------------------------------------------------------------------
# Tunable knobs (candidate sets) and stock defaults.
# Mapping to smart_triggers.py line numbers:
#   split_z            (line 163) split cohesion-Z threshold
#   split_trend        (lines 163-165) # of consecutive worsening cohesion windows for SPLIT (3-window rule)
#   split_guard_ratio  (line 211) hard split guard: block SPLIT if k=2 cohesion ratio > this.
#                        NB: smart_triggers has ONE ratio (the 0.85 execution guard); the task lists
#                        both a "split-improvement-ratio 0.80" and a "split guard 0.85" — since the
#                        code implements only the guard, this single knob is swept over the UNION of
#                        both candidate sets {0.70,0.80,0.85,0.90}.
#   merge_sim          (line 148) MERGE nearest live-centroid similarity cutoff
#   merge_shrinking    (line 155) require the "shrinking" membership condition (member_count < sibling)
#   member_floor       (lines 82 & 127) small-cluster membership floor (pre-filter branch + RETIRE)
#   retire_consecutive (line 129) consecutive low-member windows required to RETIRE
#   sibling_sim        (lines 87 & 134) high-similarity-neighbour cutoff (pre-filter + RETIRE-vs-MERGE)
#   prefilter_z        (line 78) pre-filter cohesion-Z gate
#   prefilter_trend    (lines 78-80) # of consecutive worsening windows for the pre-filter (2-window rule)
#   action_cap         (line 174) max actions executed per window
#   --- CREATE / orphan detection (added so the upper bound is TRUE & generous: every dataset's GT
#       includes a CREATE event, and leaving the orphan gate fixed would keep it out of reach. The
#       prior oracle STAT-trigger experiment likewise tuned its orphan gate. All still classical
#       thresholds.)
#   orphan_dist_mult      (line 100) orphan iff nearest-centroid dist > avg_dist * this
#   orphan_min_count      (line 104) min orphans to consider a CREATE
#   orphan_pct            (line 112) orphan-percentage gate for CREATE significance
#   orphan_cohesion_ratio (line 112) orphan-cohesion / avg-cluster-cohesion must be BELOW this
# ---------------------------------------------------------------------------
KNOB_GRID = {
    "split_z":               [1.0, 1.5, 2.0, 2.5, 3.0],
    "split_trend":           [2, 3],
    "split_guard_ratio":     [0.70, 0.80, 0.85, 0.90],
    "merge_sim":             [0.85, 0.90, 0.92, 0.95],
    "merge_shrinking":       [True, False],
    "member_floor":          [3, 5, 8],
    "retire_consecutive":    [1, 2],
    "sibling_sim":           [0.80, 0.85, 0.88, 0.92],
    "prefilter_z":           [1.5, 1.8, 2.1],
    "prefilter_trend":       [1, 2],
    "action_cap":            [3, 5, 999],
    "orphan_dist_mult":      [1.5, 2.0, 2.5],
    "orphan_min_count":      [3, 5, 8],
    "orphan_pct":            [2.0, 4.0, 8.0, 12.0],
    "orphan_cohesion_ratio": [1.2, 1.5, 2.0, 3.0],
}

DEFAULTS = {
    "split_z": 2.0, "split_trend": 3, "split_guard_ratio": 0.85, "merge_sim": 0.92,
    "merge_shrinking": True, "member_floor": 5, "retire_consecutive": 2, "sibling_sim": 0.88,
    "prefilter_z": 1.8, "prefilter_trend": 2, "action_cap": 3,
    "orphan_dist_mult": 2.0, "orphan_min_count": 5, "orphan_pct": 8.0, "orphan_cohesion_ratio": 1.5,
}

# Paper reference numbers for the verdict table.
REFERENCE = {
    "mooc":      {"llm": 0.348, "llm_variant": "stats_only",
                  "untuned_smart": 0.272, "oracle_stat": 0.133},
    "news":      {"llm": 0.228, "llm_variant": "combined",
                  "untuned_smart": 0.000, "oracle_stat": 0.087},
    "yoochoose": {"llm": 0.336, "llm_variant": "stats_only",
                  "untuned_smart": 0.223, "oracle_stat": 0.105},
}


def _incr_tail(h, n) -> bool:
    """True iff the last (n+1) history values are strictly increasing over the final n steps.
    n=2 -> h[-1]>h[-2] and h[-2]>h[-3] (needs len>=3); matches the baseline's 2-/3-window trend rules."""
    if len(h) < n + 1:
        return False
    return all(h[-i] > h[-i - 1] for i in range(1, n + 1))


# ---------------------------------------------------------------------------
# Decision loop — faithful, parameterized replica of smart_triggers.run().
# Same decision order (CREATE -> RETIRE -> MERGE -> SPLIT priority), same guards, same registry
# state methods. Every literal constant of the original is either a `p[...]` knob or a fixed
# module constant above. At p == DEFAULTS this is byte-for-byte the original logic.
# ---------------------------------------------------------------------------
def _run_smart(sessions, features, kmeans_model, ground_truths, p,
               cluster_labels=None, create_pop_mask=None) -> dict:
    registry = ClusterRegistry(kmeans_model, initial_window=0, cluster_labels=cluster_labels)
    low_member_windows: dict[int, int] = {}
    sim_history: dict[tuple, list] = {}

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

        live_centroids = registry.live_centroids
        if len(live_centroids) >= 2:
            sim_matrix = cosine_similarity(live_centroids)
        else:
            sim_matrix = np.array([[1.0]])

        for i, cid_i in enumerate(active_ids):
            for j, cid_j in enumerate(active_ids):
                if j <= i:
                    continue
                pair = (min(cid_i, cid_j), max(cid_i, cid_j))
                if pair not in sim_history:
                    sim_history[pair] = []
                sim_history[pair].append(float(sim_matrix[i, j]))

        # --- PRE-FILTER ---
        flagged_ids = []
        for idx, cid in enumerate(active_ids):
            info = active[cid]
            flag = False
            if info.cohesion_z_score > p["prefilter_z"] and _incr_tail(info.cohesion_history, p["prefilter_trend"]):
                flag = True
            if info.member_count < p["member_floor"]:
                flag = True
            if len(active_ids) >= 2:
                sims = sim_matrix[idx].copy()
                sims[idx] = -1
                if sims.max() > p["sibling_sim"]:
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
            orphan_mask = dists_to_nearest > avg_dist * p["orphan_dist_mult"]
            n_orphans = int(orphan_mask.sum())
            orphan_pct = n_orphans / len(w_features) * 100

            if n_orphans >= p["orphan_min_count"]:
                orphan_features = w_features[orphan_mask]
                orphan_centroid = orphan_features.mean(axis=0)
                orphan_cohesion = np.linalg.norm(orphan_features - orphan_centroid, axis=1).mean()
                avg_cluster_cohesion = np.mean([
                    c.current_cohesion for c in active.values() if c.current_cohesion is not None
                ]) if active else 1.0
                cohesion_ratio = orphan_cohesion / avg_cluster_cohesion if avg_cluster_cohesion > 0 else 999
                if orphan_pct > p["orphan_pct"] and cohesion_ratio < p["orphan_cohesion_ratio"]:
                    orphan_significant = True

        # --- DETERMINISTIC DECISIONS ---
        decisions = []
        if orphan_significant:
            decisions.append({"action": "CREATE", "cluster_id": "NEW"})

        for idx, cid in flagged_ids:
            info = active[cid]

            # RETIRE
            if info.member_count < p["member_floor"]:
                low_member_windows[cid] = low_member_windows.get(cid, 0) + 1
                if low_member_windows[cid] >= p["retire_consecutive"]:
                    if len(active_ids) >= 2:
                        sims = sim_matrix[idx].copy()
                        sims[idx] = -1
                        if sims.max() < p["sibling_sim"]:
                            decisions.append({"action": "RETIRE", "cluster_id": cid})
                            continue
            else:
                low_member_windows[cid] = 0

            # MERGE
            if len(active_ids) >= 2:
                sims = sim_matrix[idx].copy()
                sims[idx] = -1
                nearest_idx = sims.argmax()
                nearest_sim = sims[nearest_idx]
                nearest_id = active_ids[nearest_idx]

                if nearest_sim > p["merge_sim"]:
                    nearest_info = active[nearest_id]
                    pair = (min(cid, nearest_id), max(cid, nearest_id))
                    hist = sim_history.get(pair, [])
                    converging = (len(hist) >= 3 and hist[-1] > hist[-2] > hist[-3])
                    shrinking_ok = (not p["merge_shrinking"]) or (info.member_count < nearest_info.member_count)
                    if converging and shrinking_ok:
                        decisions.append({
                            "action": "MERGE", "cluster_id": cid, "merge_with": nearest_id
                        })
                        continue

            # SPLIT
            if info.cohesion_z_score >= p["split_z"] and _incr_tail(info.cohesion_history, p["split_trend"]):
                decisions.append({"action": "SPLIT", "cluster_id": cid})

        # --- EXECUTE with same priority and guards ---
        action_priority = {"CREATE": 0, "RETIRE": 1, "MERGE": 2, "SPLIT": 3}
        decisions_sorted = sorted(decisions, key=lambda d: action_priority.get(d["action"], 9))

        executed = 0
        for dec in decisions_sorted:
            if executed >= p["action_cap"]:
                break
            action = dec["action"]
            cid = dec["cluster_id"]

            if action == "CREATE":
                dists = np.linalg.norm(
                    w_features[:, None, :] - centroids[None, :, :], axis=2
                ).min(axis=1)
                orphan_mask = dists > np.percentile(dists, CREATE_EXEC_PERCENTILE)
                if orphan_mask.sum() >= CREATE_EXEC_MIN_ORPHANS:
                    new_centroid = w_features[orphan_mask].mean(axis=0)
                    frac = (float(create_pop_mask[np.where(w_mask)[0][orphan_mask]].mean())
                            if create_pop_mask is not None else None)
                    registry.create_cluster(new_centroid, w, create_pop_frac=frac)
                    executed += 1
                continue

            if cid not in registry.active_clusters:
                continue

            if action == "SPLIT":
                member_mask = assignments == cid
                member_feats = w_features[member_mask]
                if len(member_feats) >= SPLIT_GUARD_MIN_MEMBERS:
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
                        if ratio > p["split_guard_ratio"]:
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

# Main-experiment artifacts (from scripts/03_run_experiment.py) for the parity assertion.
MAIN_RESULTS = {
    ds: {"exp": (lambda ds=ds: io.results_dir(ds) / "experiment_results.csv"),   # lazy: roots set in __main__
         "log": (lambda s, ds=ds: io.results_dir(ds) / f"seed_{s}" / "smart_triggers_decisions.json")}
    for ds in ("mooc", "news", "yoochoose")
}


# ---------------------------------------------------------------------------
# Parity assertion: replica @ DEFAULTS must reproduce (a) stock smart_triggers.run() live,
# (b) the main experiment's per-seed f1/tp/fp/fn, and (c) its decision-log action sequence — EXACTLY.
# ---------------------------------------------------------------------------
def _log_sig(log: list[dict]) -> list[tuple]:
    return [(d["window"], d["action"], d.get("target_cluster"),
             d.get("merge_with") if d.get("merge_with") is not None else None) for d in log]


def _parity_check():
    print("Parity check (replica @ DEFAULTS vs stock smart_triggers.run + main-experiment logs/metrics) ...",
          flush=True)
    ok = True
    for ds, loader in LOADERS.items():
        exp = pd.read_csv(MAIN_RESULTS[ds]["exp"]())
        exp = exp[exp["method"] == "smart_triggers"].set_index("seed")
        for seed in (42, 456, 7777):
            sessions, features, kmeans, cl, gt, mask = loader(seed)
            mine = _run_smart(sessions, features, kmeans, gt, DEFAULTS,
                              cluster_labels=cl, create_pop_mask=mask)
            stock = smart_triggers.run(sessions, features, kmeans, gt,
                                       cluster_labels=cl, create_pop_mask=mask)
            m, s = mine["decisions"], stock["decisions"]
            # (a) vs stock live
            vs_stock = (abs(m["f1"] - s["f1"]) < 1e-9 and m["tp"] == s["tp"]
                        and m["fp"] == s["fp"] and m["fn"] == s["fn"]
                        and _log_sig(mine["decision_log"]) == _log_sig(stock["decision_log"]))
            # (b) vs the main experiment_results.csv
            row = exp.loc[seed]
            vs_csv = (abs(m["f1"] - float(row["f1"])) < 1e-6 and m["tp"] == int(row["tp"])
                      and m["fp"] == int(row["fp"]) and m["fn"] == int(row["fn"]))
            # (c) vs the main decision log json
            log_path = MAIN_RESULTS[ds]["log"](seed)
            cem_log = json.loads(log_path.read_text())
            vs_json = _log_sig(mine["decision_log"]) == _log_sig(cem_log)

            same = vs_stock and vs_csv and vs_json
            ok = ok and same
            flag = "OK" if same else (
                f"MISMATCH[stock={vs_stock} csv={vs_csv} json={vs_json}]")
            print(f"  {ds:9s} seed {seed:5d}: replica f1={m['f1']:.4f} tp/fp/fn={m['tp']}/{m['fp']}/{m['fn']} "
                  f"| csv f1={float(row['f1']):.4f} tp/fp/fn={int(row['tp'])}/{int(row['fp'])}/{int(row['fn'])} "
                  f"| n_dec mine={len(mine['decision_log'])} json={len(cem_log)} -> {flag}", flush=True)
    if not ok:
        raise SystemExit("Parity check FAILED — replica diverges from the main-experiment smart_triggers. Aborting.")
    print("  parity OK\n", flush=True)


# ---------------------------------------------------------------------------
# Search infrastructure: memoized coordinate descent, (params x seed) grid parallelized.
# ---------------------------------------------------------------------------
_SEED_DATA: list | None = None          # set (fork-inherited) per dataset before Pool creation
_NSEEDS = len(ALL_SEEDS)
MEMO: dict[tuple, dict] = {}
TRACE: list[dict] = []
_CUR_DS = None


def _key(p: dict) -> tuple:
    return tuple(sorted(p.items()))


def _eval_one(args):
    p, si = args
    sessions, features, kmeans, cl, gt, mask = _SEED_DATA[si]
    r = _run_smart(sessions, features, kmeans, gt, p, cluster_labels=cl, create_pop_mask=mask)
    d = r["decisions"]
    return (_key(p), d["f1"], d["precision"], d["recall"], len(r["decision_log"]))


def evaluate_batch(pool, param_list: list[dict]) -> list[dict]:
    """Return per-param aggregate stats (mean over all seeds), using MEMO + parallel Pool."""
    uniq, seen = [], set()
    for p in param_list:
        k = _key(p)
        if k not in MEMO and k not in seen:
            seen.add(k)
            uniq.append(p)
    if uniq:
        tasks = [(p, si) for p in uniq for si in range(_NSEEDS)]
        agg = defaultdict(lambda: {"f1": [], "p": [], "r": [], "a": []})
        for (k, f1, pr, rc, na) in pool.imap_unordered(_eval_one, tasks, chunksize=4):
            agg[k]["f1"].append(f1)
            agg[k]["p"].append(pr)
            agg[k]["r"].append(rc)
            agg[k]["a"].append(na)
        for k, v in agg.items():
            stats = {
                "mean_f1": float(np.mean(v["f1"])), "std_f1": float(np.std(v["f1"])),
                "mean_precision": float(np.mean(v["p"])), "mean_recall": float(np.mean(v["r"])),
                "mean_actions": float(np.mean(v["a"])),
            }
            MEMO[k] = stats
            TRACE.append({"dataset": _CUR_DS, **dict(k), **stats})
    return [MEMO[_key(p)] for p in param_list]


def _better(a: dict, b: dict) -> bool:
    """a strictly better than b on mean_f1 (tie -> not better, favours stability / earlier find)."""
    return a["mean_f1"] > b["mean_f1"] + 1e-12


def coordinate_descent(pool, start: dict, passes: int = 3, tag: str = "") -> tuple[dict, dict]:
    best = dict(start)
    best_stats = evaluate_batch(pool, [best])[0]
    for pass_i in range(passes):
        improved = False
        for knob, candidates in KNOB_GRID.items():
            cand_params = [dict(best, **{knob: v}) for v in candidates if v != best[knob]]
            if not cand_params:
                continue
            stats_list = evaluate_batch(pool, cand_params)
            # pick the best single-knob move this sweep
            local_best_p, local_best_s = best, best_stats
            for p, st in zip(cand_params, stats_list):
                if _better(st, local_best_s):
                    local_best_p, local_best_s = p, st
            if _better(local_best_s, best_stats):
                best, best_stats = local_best_p, local_best_s
                improved = True
        print(f"    [{tag}] pass {pass_i + 1}: best mean_f1={best_stats['mean_f1']:.4f}", flush=True)
        if not improved:
            break
    return best, best_stats


def _random_start(rng: random.Random) -> dict:
    return {k: rng.choice(v) for k, v in KNOB_GRID.items()}


N_WORKERS = max(1, min(36, mp.cpu_count() - 4))


def main():
    _parity_check()

    global _SEED_DATA, _CUR_DS
    print(f"Coordinate-descent oracle search | workers={N_WORKERS} | seeds={_NSEEDS}\n", flush=True)

    ctx = mp.get_context("fork")
    best_rows = []

    for ds, loader in LOADERS.items():
        print(f"=== {ds.upper()} ===  loading {_NSEEDS} seeds ...", flush=True)
        _SEED_DATA = [loader(s) for s in ALL_SEEDS]
        _CUR_DS = ds
        MEMO.clear()

        rng = random.Random(20260818)
        starts = [("default", dict(DEFAULTS))]
        for i in range(2):
            starts.append((f"rand{i + 1}", _random_start(rng)))

        with ctx.Pool(processes=N_WORKERS) as pool:  # forked -> inherits _SEED_DATA
            overall_best, overall_stats = None, None
            for tag, start in starts:
                bp, bs = coordinate_descent(pool, start, passes=3, tag=tag)
                if overall_stats is None or _better(bs, overall_stats):
                    overall_best, overall_stats = bp, bs
            print(f"  evaluated {len(MEMO)} unique param settings", flush=True)

        ref = REFERENCE[ds]
        margin_llm = overall_stats["mean_f1"] - ref["llm"]
        verdict = "BEATS" if margin_llm > 0.005 else ("below" if margin_llm < -0.005 else "matches")
        row = {
            "dataset": ds,
            **{f"best_{k}": overall_best[k] for k in KNOB_GRID},
            "oracle_mean_f1": round(overall_stats["mean_f1"], 4),
            "oracle_std_f1": round(overall_stats["std_f1"], 4),
            "oracle_mean_precision": round(overall_stats["mean_precision"], 4),
            "oracle_mean_recall": round(overall_stats["mean_recall"], 4),
            "oracle_mean_actions": round(overall_stats["mean_actions"], 2),
            "llm_f1": ref["llm"], "llm_variant": ref["llm_variant"],
            "untuned_smart_f1": ref["untuned_smart"], "oracle_stat_f1": ref["oracle_stat"],
            "oracle_vs_llm_margin": round(margin_llm, 4),
            "oracle_vs_untuned_smart_margin": round(overall_stats["mean_f1"] - ref["untuned_smart"], 4),
            "oracle_vs_oracle_stat_margin": round(overall_stats["mean_f1"] - ref["oracle_stat"], 4),
            "verdict_vs_llm": verdict,
        }
        best_rows.append(row)
        print(f"  BEST {ds}: mean_f1={overall_stats['mean_f1']:.4f}+/-{overall_stats['std_f1']:.4f} "
              f"| LLM={ref['llm']} -> {verdict} | untuned_smart={ref['untuned_smart']} "
              f"| oracle_stat={ref['oracle_stat']}\n", flush=True)

    # ------------------------------------------------------------------
    # Save outputs (ONLY under <RESULTS_ROOT>/robustness/oracle_smart_triggers/).
    # ------------------------------------------------------------------
    best_df = pd.DataFrame(best_rows)
    best_df.to_csv(OUT_DIR / "oracle_smart_best.csv", index=False)
    pd.DataFrame(TRACE).to_csv(OUT_DIR / "oracle_smart_search_trace.csv", index=False)

    lines = [
        "ORACLE-TUNED SMART-TRIGGER UPPER BOUND",
        "=" * 72,
        "The SMART-trigger family (strongest classical no-LLM baseline) is tuned PER DATASET via",
        "coordinate descent (defaults + 2 random restarts, 3 passes) to MAXIMIZE mean strict-F1",
        "against the eval ground truth (privileged / oracle info the LLM never sees). This is an",
        "optimistic UPPER BOUND for the hand-tuned classical threshold-trigger paradigm.",
        f"Tunable knobs ({len(KNOB_GRID)}): " + ", ".join(KNOB_GRID),
        "Scored with evaluation.evaluate_decisions (strict +-2, strict-CREATE, direction-agnostic MERGE).",
        "",
    ]
    for r in best_rows:
        knobs = ", ".join(f"{k}={r['best_' + k]}" for k in KNOB_GRID)
        lines += [
            f"[{r['dataset'].upper()}]",
            f"  oracle-tuned SMART F1 = {r['oracle_mean_f1']:.4f} +/- {r['oracle_std_f1']:.4f}"
            f"  (P={r['oracle_mean_precision']:.3f} R={r['oracle_mean_recall']:.3f} "
            f"actions={r['oracle_mean_actions']:.1f})",
            f"  winning knobs: {knobs}",
            f"  vs LLM ({r['llm_variant']}) {r['llm_f1']:.3f}      -> oracle {r['verdict_vs_llm']} "
            f"(margin {r['oracle_vs_llm_margin']:+.4f})",
            f"  vs untuned smart_triggers {r['untuned_smart_f1']:.3f} -> margin "
            f"{r['oracle_vs_untuned_smart_margin']:+.4f}",
            f"  vs oracle STAT-triggers {r['oracle_stat_f1']:.3f}   -> margin "
            f"{r['oracle_vs_oracle_stat_margin']:+.4f}",
            "",
        ]

    all_below_llm = all(r["verdict_vs_llm"] == "below" for r in best_rows)
    lines += [
        "-" * 72,
        ("VERDICT: even the ORACLE-TUNED SMART trigger (an upper bound using privileged test GT) "
         "stays BELOW the LLM arbiter on ALL THREE datasets. The LLM's advantage is not an artifact "
         "of un-tuned baselines — it survives against the best possible hand-tuned classical trigger."
         if all_below_llm else
         "VERDICT: the oracle-tuned SMART trigger reaches or exceeds the LLM on at least one dataset "
         "(see per-dataset verdicts above)."),
    ]
    summary_txt = "\n".join(lines)
    (OUT_DIR / "oracle_smart_summary.txt").write_text(summary_txt)

    print(summary_txt)
    print(f"\nOutputs:\n  {OUT_DIR / 'oracle_smart_best.csv'}\n  "
          f"{OUT_DIR / 'oracle_smart_search_trace.csv'}\n  {OUT_DIR / 'oracle_smart_summary.txt'}")


if __name__ == "__main__":
    import argparse
    ap = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter))
    _bootstrap.apply_roots(ap.parse_args())
    OUT_DIR = io.results_dir() / "robustness" / "oracle_smart_triggers"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    main()
