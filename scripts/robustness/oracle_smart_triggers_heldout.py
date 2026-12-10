"""
HELD-OUT (LOSO) oracle SMART-trigger baseline -- the FAIR, deployable version.

Motivation
----------
`oracle_smart_triggers.py` (-> <RESULTS_ROOT>/robustness/oracle_smart_triggers/) tuned the smart_triggers knob
family PER DATASET by fitting thresholds to the TEST ground truth AND evaluating on the SAME 15
seeds. That OVERFITS: tuning on the eval set is a cheating ceiling, not a deployable number.

This script removes the overfit with a standard Leave-One-Seed-Out (LOSO) protocol:
  * For each held-out seed s, run the SAME coordinate-descent + random-restart oracle search as
    oracle_smart_triggers.py, but MAXIMIZE mean strict-F1 over the OTHER 14 (train) seeds ONLY.
  * Take the winning thresholds and evaluate them ONCE on the disjoint held-out seed s.
  * Aggregate the 15 held-out F1s -> mean +/- std = the FAIR held-out oracle number per dataset.

This simulates the only realistic per-dataset tuning available in deployment ("tune on past labeled
drift, deploy forward"). The held-out seed is NEVER in the tuning set, so there is no overfit. The
LLM arbiter, by contrast, uses ZERO tuning.

Reuse
-----
  * `oracle_smart_triggers.py` is imported and its parameterized replica (`_run_smart`), parity
    assertion (`_parity_check`), knob grid (`KNOB_GRID`), stock defaults (`DEFAULTS`), per-dataset
    loaders (`LOADERS`), and scorer wiring are reused verbatim.
  * Writes ONLY under <RESULTS_ROOT>/robustness/oracle_smart_triggers_heldout/.

Reuse note: the search machinery here is the same coordinate descent (defaults + 2 random restarts,
3 passes each, tie = not-better) as the original -- only the objective's seed set changes (14 train
seeds instead of all 15). A global per-(param, seed) result cache makes the 15 overlapping LOSO
searches cheap: each (param, seed) run is deterministic, so it is computed once and reused across
every held-out fold. Held-out evaluation is a free cache lookup (all 15 seeds are always filled).

Run:  python scripts/robustness/oracle_smart_triggers_heldout.py   (offline)
"""
from __future__ import annotations

import os

# Pin BLAS/OpenMP to one thread PER PROCESS before numpy import (thousands of KMeans(k=2) fits
# would otherwise oversubscribe the box). Must precede any numpy import, incl. the imported module's.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import importlib.util
import multiprocessing as mp
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import _bootstrap  # noqa: E402
from lifecycle import io  # noqa: E402

# ---------------------------------------------------------------------------
# Import the overfit-oracle script as a module (main() is guarded behind __main__ and does not run).
# ---------------------------------------------------------------------------
_spec = importlib.util.spec_from_file_location("oracle_smart_triggers", ROOT / "oracle_smart_triggers.py")
ost = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ost)

# Reused, verbatim, from the original:
KNOB_GRID = ost.KNOB_GRID
DEFAULTS = ost.DEFAULTS
LOADERS = ost.LOADERS
ALL_SEEDS = ost.ALL_SEEDS
_run_smart = ost._run_smart      # faithful parameterized smart_triggers replica
_key = ost._key
_better = ost._better            # a strictly better than b on mean_f1 (tie -> not better)
_random_start = ost._random_start

OUT_DIR = None  # set in __main__: <RESULTS_ROOT>/robustness/oracle_smart_triggers_heldout

# Paper reference numbers for the verdict table.
REFERENCE = {
    "mooc":      {"llm": 0.348, "llm_variant": "stats_only", "overfit_oracle": 0.406, "untuned_smart": 0.272},
    "news":      {"llm": 0.228, "llm_variant": "combined",   "overfit_oracle": 0.000, "untuned_smart": 0.000},
    "yoochoose": {"llm": 0.336, "llm_variant": "stats_only", "overfit_oracle": 0.401, "untuned_smart": 0.223},
}

# Restart RNG seed: same fixed value the original used, so the random restarts are IDENTICAL across
# every held-out fold; only the objective's seed subset differs between folds.
RESTART_RNG_SEED = 20260818
N_PASSES = 3
N_RESTARTS = 2

N_WORKERS = max(1, min(36, mp.cpu_count() - 4))

# ---------------------------------------------------------------------------
# Per-dataset state (forked into Pool workers) + global per-(param_key, seed) result cache.
# ---------------------------------------------------------------------------
_DS_DATA: dict[int, tuple] = {}                 # seed -> loaded (sessions, features, km, cl, gt, mask)
CACHE: dict[tuple, tuple] = {}                  # (param_key, seed) -> (f1, precision, recall, n_actions)


def _fill_worker(args):
    param, seed = args
    sessions, features, km, cl, gt, mask = _DS_DATA[seed]
    r = _run_smart(sessions, features, km, gt, param, cluster_labels=cl, create_pop_mask=mask)
    d = r["decisions"]
    return (_key(param), seed, d["f1"], d["precision"], d["recall"], len(r["decision_log"]))


def ensure(pool, params: list[dict]) -> None:
    """Fill CACHE for every (param, seed) over ALL 15 seeds (missing ones only)."""
    kmap: dict[tuple, dict] = {}
    needed: set[tuple] = set()
    for p in params:
        k = _key(p)
        kmap.setdefault(k, p)
        for s in ALL_SEEDS:
            if (k, s) not in CACHE:
                needed.add((k, s))
    if not needed:
        return
    tasks = [(kmap[k], s) for (k, s) in needed]
    for (k, s, f1, pr, rc, na) in pool.imap_unordered(_fill_worker, tasks, chunksize=4):
        CACHE[(k, s)] = (f1, pr, rc, na)


def mean_over(param: dict, seeds: list[int]) -> dict:
    k = _key(param)
    f1 = [CACHE[(k, s)][0] for s in seeds]
    pr = [CACHE[(k, s)][1] for s in seeds]
    rc = [CACHE[(k, s)][2] for s in seeds]
    na = [CACHE[(k, s)][3] for s in seeds]
    return {
        "mean_f1": float(np.mean(f1)), "std_f1": float(np.std(f1)),
        "mean_precision": float(np.mean(pr)), "mean_recall": float(np.mean(rc)),
        "mean_actions": float(np.mean(na)),
    }


def coordinate_descent(pool, start: dict, train_seeds: list[int], passes: int = N_PASSES) -> tuple[dict, dict]:
    """SAME coordinate descent as oracle_smart_triggers.coordinate_descent, but the objective is the
    mean over the TRAIN seed subset only. Tie -> not better (favours the earlier/stabler setting)."""
    best = dict(start)
    ensure(pool, [best])
    best_stats = mean_over(best, train_seeds)
    for _ in range(passes):
        improved = False
        for knob, candidates in KNOB_GRID.items():
            cand_params = [dict(best, **{knob: v}) for v in candidates if v != best[knob]]
            if not cand_params:
                continue
            ensure(pool, cand_params)
            local_best_p, local_best_s = best, best_stats
            for p in cand_params:
                st = mean_over(p, train_seeds)
                if _better(st, local_best_s):
                    local_best_p, local_best_s = p, st
            if _better(local_best_s, best_stats):
                best, best_stats = local_best_p, local_best_s
                improved = True
        if not improved:
            break
    return best, best_stats


def _restart_starts() -> list[tuple[str, dict]]:
    rng = random.Random(RESTART_RNG_SEED)
    starts = [("default", dict(DEFAULTS))]
    for i in range(N_RESTARTS):
        starts.append((f"rand{i + 1}", _random_start(rng)))
    return starts


def loso_for_dataset(ds: str, loader) -> tuple[list[dict], dict]:
    """Run the full LOSO protocol for one dataset. Returns (per-held-out rows, aggregate stats)."""
    global _DS_DATA
    print(f"=== {ds.upper()} ===  loading {len(ALL_SEEDS)} seeds ...", flush=True)
    _DS_DATA = {s: loader(s) for s in ALL_SEEDS}
    CACHE.clear()

    ctx = mp.get_context("fork")
    rows: list[dict] = []
    with ctx.Pool(processes=N_WORKERS) as pool:  # forked -> inherits _DS_DATA
        for held_out in ALL_SEEDS:
            train_seeds = [s for s in ALL_SEEDS if s != held_out]

            # SAME search (defaults + 2 restarts, 3 passes), objective = mean over the 14 TRAIN seeds.
            overall_best, overall_train_stats = None, None
            for _tag, start in _restart_starts():
                bp, bs = coordinate_descent(pool, start, train_seeds)
                if overall_train_stats is None or _better(bs, overall_train_stats):
                    overall_best, overall_train_stats = bp, bs

            # Evaluate the winning thresholds ONCE on the disjoint held-out seed (free cache lookup).
            k = _key(overall_best)
            h_f1, h_pr, h_rc, h_na = CACHE[(k, held_out)]
            rows.append({
                "dataset": ds,
                "held_out_seed": held_out,
                **{f"best_{kk}": overall_best[kk] for kk in KNOB_GRID},
                "train_mean_f1": round(overall_train_stats["mean_f1"], 4),
                "heldout_f1": round(h_f1, 4),
                "heldout_precision": round(h_pr, 4),
                "heldout_recall": round(h_rc, 4),
                "heldout_actions": h_na,
            })
            print(f"  held-out {held_out:5d}: train_mean_f1={overall_train_stats['mean_f1']:.4f} "
                  f"-> HELD-OUT f1={h_f1:.4f} (P={h_pr:.3f} R={h_rc:.3f} act={h_na})", flush=True)
        print(f"  cache size: {len(CACHE)} (param,seed) evaluations", flush=True)

    f1s = [r["heldout_f1"] for r in rows]
    prs = [r["heldout_precision"] for r in rows]
    rcs = [r["heldout_recall"] for r in rows]
    nas = [r["heldout_actions"] for r in rows]
    agg = {
        "dataset": ds,
        "heldout_mean_f1": float(np.mean(f1s)), "heldout_std_f1": float(np.std(f1s)),
        "heldout_mean_precision": float(np.mean(prs)), "heldout_mean_recall": float(np.mean(rcs)),
        "heldout_mean_actions": float(np.mean(nas)),
    }
    return rows, agg


def _verdict(margin: float) -> str:
    return "BEATS" if margin > 0.005 else ("below" if margin < -0.005 else "matches")


def main():
    # STEP 1: re-run the original parity assertion (replica @ DEFAULTS must reproduce the main-experiment
    # smart_triggers logs/metrics EXACTLY). STOP if it fails.
    ost._parity_check()

    print(f"HELD-OUT (LOSO) oracle SMART-trigger search | workers={N_WORKERS} | "
          f"{len(ALL_SEEDS)} seeds -> 14 train / 1 held-out per fold\n", flush=True)

    all_rows: list[dict] = []
    agg_rows: list[dict] = []
    for ds, loader in LOADERS.items():
        rows, agg = loso_for_dataset(ds, loader)
        all_rows.extend(rows)

        ref = REFERENCE[ds]
        m = agg["heldout_mean_f1"]
        agg_full = {
            **agg,
            "llm_f1": ref["llm"], "llm_variant": ref["llm_variant"],
            "overfit_oracle_f1": ref["overfit_oracle"], "untuned_smart_f1": ref["untuned_smart"],
            "heldout_vs_llm_margin": round(m - ref["llm"], 4),
            "heldout_vs_overfit_oracle_margin": round(m - ref["overfit_oracle"], 4),
            "heldout_vs_untuned_smart_margin": round(m - ref["untuned_smart"], 4),
            "verdict_vs_llm": _verdict(m - ref["llm"]),
        }
        agg_rows.append(agg_full)
        print(f"  HELD-OUT ORACLE {ds}: mean_f1={m:.4f}+/-{agg['heldout_std_f1']:.4f} "
              f"| LLM={ref['llm']} -> {agg_full['verdict_vs_llm']} "
              f"| overfit_oracle={ref['overfit_oracle']} | untuned_smart={ref['untuned_smart']}\n",
              flush=True)

    # ------------------------------------------------------------------
    # Save outputs (ONLY under <RESULTS_ROOT>/robustness/oracle_smart_triggers_heldout/).
    # ------------------------------------------------------------------
    per_seed_df = pd.DataFrame(all_rows)
    per_seed_df.to_csv(OUT_DIR / "oracle_smart_heldout_per_seed.csv", index=False)

    agg_df = pd.DataFrame([{
        "dataset": r["dataset"],
        "heldout_mean_f1": round(r["heldout_mean_f1"], 4),
        "heldout_std_f1": round(r["heldout_std_f1"], 4),
        "heldout_mean_precision": round(r["heldout_mean_precision"], 4),
        "heldout_mean_recall": round(r["heldout_mean_recall"], 4),
        "heldout_mean_actions": round(r["heldout_mean_actions"], 2),
        "llm_f1": r["llm_f1"], "llm_variant": r["llm_variant"],
        "overfit_oracle_f1": r["overfit_oracle_f1"], "untuned_smart_f1": r["untuned_smart_f1"],
        "heldout_vs_llm_margin": r["heldout_vs_llm_margin"],
        "heldout_vs_overfit_oracle_margin": r["heldout_vs_overfit_oracle_margin"],
        "heldout_vs_untuned_smart_margin": r["heldout_vs_untuned_smart_margin"],
        "verdict_vs_llm": r["verdict_vs_llm"],
    } for r in agg_rows])
    agg_df.to_csv(OUT_DIR / "oracle_smart_heldout_summary.csv", index=False)

    # Readable summary.
    lines = [
        "HELD-OUT (LOSO) ORACLE SMART-TRIGGER BASELINE -- the FAIR, deployable number",
        "=" * 78,
        "Protocol: leave-one-seed-out. For each held-out seed the SAME coordinate-descent oracle",
        "search as oracle_smart_triggers.py (defaults + 2 random restarts, 3 passes) is run, but the",
        "objective is mean strict-F1 over the OTHER 14 (train) seeds ONLY. The winning thresholds are",
        "then evaluated ONCE on the disjoint held-out seed. The 15 held-out F1s are aggregated.",
        "",
        "This is the honest 'tune on a dev set, deploy forward' number: the held-out seed is never in",
        "the tuning set, so the overfit of the original oracle (which tuned AND scored on the same 15",
        "seeds) is removed. The LLM arbiter uses ZERO tuning.",
        f"Tunable knobs ({len(KNOB_GRID)}): " + ", ".join(KNOB_GRID),
        "Scored with evaluation.evaluate_decisions (strict +-2, strict-CREATE, direction-agnostic MERGE).",
        "",
    ]
    for r in agg_rows:
        lines += [
            f"[{r['dataset'].upper()}]",
            f"  HELD-OUT oracle SMART F1 = {r['heldout_mean_f1']:.4f} +/- {r['heldout_std_f1']:.4f}"
            f"  (P={r['heldout_mean_precision']:.3f} R={r['heldout_mean_recall']:.3f} "
            f"actions={r['heldout_mean_actions']:.1f})",
            f"  vs LLM ({r['llm_variant']}) {r['llm_f1']:.3f}          -> held-out {r['verdict_vs_llm']} "
            f"(margin {r['heldout_vs_llm_margin']:+.4f})",
            f"  vs OVERFIT oracle-smart {r['overfit_oracle_f1']:.3f}     -> margin "
            f"{r['heldout_vs_overfit_oracle_margin']:+.4f} (how much the overfit inflated it)",
            f"  vs untuned smart_triggers {r['untuned_smart_f1']:.3f}   -> margin "
            f"{r['heldout_vs_untuned_smart_margin']:+.4f}",
            "",
        ]

    below = [r["dataset"] for r in agg_rows if r["verdict_vs_llm"] == "below"]
    lines += [
        "-" * 78,
        "HONEST VERDICT (fair, no privileged test-GT tuning on the eval fold):",
        "  * This is the FAIR strong-trigger number: per-dataset thresholds tuned on 14 dev seeds and",
        "    deployed onto a disjoint held-out seed -- the only per-dataset tuning realizable in a real",
        "    (temporal, no-answer-key) deployment. The LLM arbiter, by contrast, uses ZERO tuning.",
        f"  * Held-out oracle stays BELOW the LLM on: {', '.join(below) if below else '(none)'}.",
        "  * Removing the overfit lowers the classical number versus the original oracle-tuned ceiling",
        "    (which fit and scored on the same 15 seeds); the gap is the overfit the ceiling hid.",
    ]
    summary_txt = "\n".join(lines)
    (OUT_DIR / "oracle_smart_heldout_summary.txt").write_text(summary_txt)

    print(summary_txt)
    print(f"\nOutputs:\n  {OUT_DIR / 'oracle_smart_heldout_per_seed.csv'}\n  "
          f"{OUT_DIR / 'oracle_smart_heldout_summary.csv'}\n  {OUT_DIR / 'oracle_smart_heldout_summary.txt'}")


if __name__ == "__main__":
    import argparse
    ap = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter))
    _bootstrap.apply_roots(ap.parse_args())
    OUT_DIR = io.results_dir() / "robustness" / "oracle_smart_triggers_heldout"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    main()
