"""
Step 7: compare your results with the paper's (expected_results/per_seed_metrics/).

For every dataset x method present in BOTH, reports mean F1 / actions / restraint (yours vs
paper) and the per-seed agreement. Expectations:

  * Baselines (no_evolution, full_retrain, statistical_triggers, smart_triggers, monic_refit) are
    deterministic: with the checksum-verified raw data and the frozen initial model they should
    match the paper per seed EXACTLY (status EXACT). A mismatch means the data, the library
    versions, or the code differ.
  * LLM methods depend on a hosted model. Claude Opus 4.8 without sampling parameters was
    near-deterministic for us, but provider-side changes can move individual decisions, so judge
    these by the mean and its 95% CI (status WITHIN_CI when |mean diff| <= the paper's CI
    half-width, else DIFFERS) and by whether the paper's conclusions hold (see README).

It then compares, when you have produced them, the aggregate tables from steps 04/05 and the
robustness summaries with expected_results/aggregate/ and expected_results/robustness/. For each
table it matches rows on the key columns and reports the largest absolute difference in the value
columns (status EXACT when every expected row is present and within 1e-9, else DIFFERS). The
offline robustness studies (oracle triggers, same-feature arbiter) make no LLM calls and use fixed
seeds. The aggregate tables, the label ablation and signal parity depend on the LLM runs, so judge
those by direction, not exact values. These table checks never change the exit code.

  python scripts/07_compare_to_paper.py
"""
import argparse

import numpy as np
import pandas as pd

import _bootstrap
from lifecycle import config as cf
from lifecycle import io

DETERMINISTIC = set(cf.BASELINE_METHODS)
COLS = ["precision", "recall", "f1", "tp", "fp", "fn", "num_actions", "restraint"]


def ci(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def compare(ds):
    mine_p = io.results_dir(ds) / "experiment_results.csv"
    paper_p = cf.EXPECTED_DIR / "per_seed_metrics" / f"{ds}_experiment_results.csv"
    if not mine_p.exists():
        return []
    mine, paper = pd.read_csv(mine_p), pd.read_csv(paper_p)
    rows = []
    for m in [m for m in cf.ALL_METHODS if m in set(mine["method"]) & set(paper["method"])]:
        a = mine[mine["method"] == m].set_index("seed")
        b = paper[paper["method"] == m].set_index("seed")
        seeds = sorted(set(a.index) & set(b.index))
        if not seeds:
            continue
        a, b = a.loc[seeds], b.loc[seeds]
        exact = all(np.allclose(a[c].astype(float).fillna(-1), b[c].astype(float).fillna(-1),
                                atol=1e-9) for c in COLS)
        d_f1 = a["f1"].mean() - b["f1"].mean()
        if m in DETERMINISTIC:
            status = "EXACT" if exact else "MISMATCH"
        else:
            status = "EXACT" if exact else ("WITHIN_CI" if abs(d_f1) <= ci(paper[paper["method"] == m]["f1"]) + 1e-12 else "DIFFERS")
        rows.append({"dataset": ds, "method": m, "seeds_compared": len(seeds),
                     "f1_yours": round(a["f1"].mean(), 3), "f1_paper": round(b["f1"].mean(), 3),
                     "f1_paper_ci95": round(ci(paper[paper["method"] == m]["f1"]), 3),
                     "actions_yours": round(a["num_actions"].mean(), 1),
                     "actions_paper": round(b["num_actions"].mean(), 1),
                     "restraint_yours": round(a["restraint"].mean(), 2),
                     "restraint_paper": round(b["restraint"].mean(), 2),
                     "seeds_identical": int(sum(np.allclose(a.loc[s, COLS].astype(float).fillna(-1),
                                                            b.loc[s, COLS].astype(float).fillna(-1))
                                                for s in seeds)),
                     "status": status})
    return rows


# (name, your file under RESULTS_ROOT, expected file under EXPECTED_DIR, key cols, value cols, kind)
TABLES = [
    ("significance", "analysis/significance.csv", "aggregate/significance.csv",
     ["dataset", "best_llm_method", "baseline_method"],
     ["mean_f1_llm", "mean_f1_baseline", "mean_delta_f1", "wilcoxon_p_llm_gt_baseline"], "LLM"),
    ("per_action", "analysis/per_action_summary.csv", "aggregate/per_action_summary.csv",
     ["dataset", "method", "action"], ["tp", "fp", "fn", "f1"], "LLM + baselines"),
    ("cost", "analysis/cost_summary.csv", "aggregate/cost_summary.csv",
     ["dataset", "method"], ["mean_llm_calls"], "LLM"),
    ("window_tolerance", "analysis/window_tolerance_sensitivity.csv",
     "aggregate/window_tolerance_sensitivity.csv",
     ["dataset", "tol"], ["best_llm_f1", "best_baseline_f1", "llm_minus_baseline"], "LLM"),
    ("label_ablation", "robustness/ablation_labels/summary.csv",
     "robustness/ablation_labels/summary.csv",
     ["dataset", "mode", "perturbation"], ["f1_mean"], "LLM"),
    ("signal_parity", "robustness/signal_parity/summary.csv", "robustness/signal_parity/summary.csv",
     ["dataset", "mode"], ["F1", "actions", "restraint"], "LLM"),
    ("oracle_triggers", "robustness/oracle_triggers/oracle_triggers_best.csv",
     "robustness/oracle_triggers/oracle_triggers_best.csv", ["dataset"], ["oracle_mean_f1"], "offline"),
    ("oracle_smart_triggers", "robustness/oracle_smart_triggers/oracle_smart_best.csv",
     "robustness/oracle_smart_triggers/oracle_smart_best.csv", ["dataset"], ["oracle_mean_f1"], "offline"),
    ("oracle_smart_heldout", "robustness/oracle_smart_triggers_heldout/oracle_smart_heldout_summary.csv",
     "robustness/oracle_smart_triggers_heldout/oracle_smart_heldout_summary.csv",
     ["dataset"], ["heldout_mean_f1"], "offline"),
    ("same_feature", "robustness/same_feature/same_feature_f1.csv",
     "robustness/same_feature/same_feature_f1.csv", ["dataset", "protocol"], ["f1_mean"], "offline"),
]


def compare_tables():
    rows = []
    for name, mine_rel, paper_rel, keys, vals, kind in TABLES:
        mine_p, paper_p = io.results_dir() / mine_rel, cf.EXPECTED_DIR / paper_rel
        if not mine_p.exists() or not paper_p.exists():
            continue
        mine, paper = pd.read_csv(mine_p), pd.read_csv(paper_p)
        for k in keys:   # compare keys as text (e.g. tol 2 vs 2.0, dataset case as written)
            mine[k], paper[k] = mine[k].astype(str), paper[k].astype(str)
        m = paper[keys + vals].merge(mine[keys + vals], on=keys, how="left",
                                     suffixes=("_paper", "_yours"), indicator=True)
        matched = m[m["_merge"] == "both"]
        diffs = [(matched[f"{v}_yours"].astype(float) - matched[f"{v}_paper"].astype(float)).abs()
                 .fillna(0.0).max() if len(matched) else 0.0 for v in vals]
        max_diff = float(max(diffs)) if diffs else 0.0
        # Blank cells must be blank on both sides (e.g. tokens not recorded, reference rows).
        nan_mismatch = any((matched[f"{v}_yours"].isna() != matched[f"{v}_paper"].isna()).any()
                           for v in vals)
        exact = len(matched) == len(paper) and max_diff <= 1e-9 and not nan_mismatch
        rows.append({"table": name, "kind": kind, "rows_expected": len(paper),
                     "rows_matched": len(matched), "max_abs_diff": round(max_diff, 6),
                     "status": "EXACT" if exact else "DIFFERS"})
    return rows


if __name__ == "__main__":
    ap = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter))
    _bootstrap.apply_roots(ap.parse_args())
    rows = [r for ds in cf.DATASETS for r in compare(ds)]
    if not rows:
        raise SystemExit("No results found. Run scripts/03_run_experiment.py first.")
    df = pd.DataFrame(rows)
    out = io.results_dir() / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "comparison_to_paper.csv", index=False)
    print(df.to_string(index=False))
    bad = df[df["status"].isin(["MISMATCH"])]
    print(f"\nwrote {out / 'comparison_to_paper.csv'}")
    if len(bad):
        print(f"\n{len(bad)} deterministic baseline(s) do NOT match the paper exactly: "
              f"{list(zip(bad['dataset'], bad['method']))}. Check data checksums "
              f"(scripts/00_download_data.py --verify-only) and library versions (requirements.txt).")

    trows = compare_tables()
    if trows:
        tdf = pd.DataFrame(trows)
        tdf.to_csv(out / "comparison_tables_to_paper.csv", index=False)
        print("\nAggregate and robustness tables (LLM-dependent tables: judge by direction):")
        print(tdf.to_string(index=False))
        print(f"wrote {out / 'comparison_tables_to_paper.csv'}")

    if len(bad):
        raise SystemExit(1)
