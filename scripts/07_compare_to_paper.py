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
        raise SystemExit(1)
