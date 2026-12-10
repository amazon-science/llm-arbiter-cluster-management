"""
Step 4: paper tables from the experiment results (read-only, deterministic, no LLM calls).

Writes to <RESULTS_ROOT>/analysis/:
  main_table.csv / main_table.md   mean +/- 95% CI (1.96 * sd / sqrt(n)) of P, R, F1, actions,
                                   restraint per dataset x method  (paper Table "Main results")
  significance.csv                 best-LLM vs each structural baseline: paired one-sided Wilcoxon
                                   (LLM > baseline) + 10,000-sample bootstrap 95% CI on the F1 delta
                                   (paper Table "Focal significance": rows with flag_focal_pair)
  per_action_summary.csv           per-action TP/FP/FN/P/R/F1 pooled over seeds (paper per-action
                                   tables), from the saved decision logs and the same strict scorer
  cost_summary.csv                 mean arbiter calls (and tokens, when the backend reported them)
  policy_summary.md                the richness policy's pick per dataset and its rank

  python scripts/04_analyze.py
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import _bootstrap
from lifecycle import config as cf
from lifecycle import io
from lifecycle.evaluation import evaluate_decisions

METHODS_LLM = cf.LLM_METHODS
BASELINES_STRUCTURAL = ["smart_triggers", "monic_refit", "statistical_triggers"]
ACTIONS = ["SPLIT", "MERGE", "RETIRE", "CREATE"]
N_BOOT = 10_000


def load_results(ds):
    p = io.results_dir(ds) / "experiment_results.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df = df[df["seed"].notna()].copy()
    df["seed"] = df["seed"].astype(int)
    return df


# ── 1. main table ────────────────────────────────────────────────────────────────────────────
def ci95(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def main_table(ds, df):
    rows = []
    for m in [m for m in cf.ALL_METHODS if m in set(df["method"])]:
        g = df[df["method"] == m]
        row = {"dataset": ds, "method": m, "n_seeds": g["seed"].nunique(),
               "policy_pick": m == cf.policy_mode(ds)}
        for col, name in [("precision", "P"), ("recall", "R"), ("f1", "F1"),
                          ("num_actions", "actions"), ("restraint", "restraint")]:
            row[name] = float(g[col].mean())
            row[f"{name}_ci95"] = ci95(g[col])
        rows.append(row)
    return rows


# ── 2. significance ──────────────────────────────────────────────────────────────────────────
def paired_bootstrap_ci(diff, rng, n_boot=N_BOOT, alpha=0.05):
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_significance(ds, df, rng):
    mean_f1 = df.groupby("method")["f1"].mean()
    llm = [m for m in METHODS_LLM if m in mean_f1.index]
    base = [m for m in BASELINES_STRUCTURAL if m in mean_f1.index]
    if not llm or not base:
        return []
    # The paper's focal test is best LLM mode vs best baseline (by mean F1). On the paper's runs the
    # best LLM mode is also the richness-policy mode on every dataset (see policy_summary.md).
    best_llm = max(llm, key=lambda m: mean_f1[m])
    best_base = max(base, key=lambda m: mean_f1[m])
    piv = df.pivot_table(index="seed", columns="method", values="f1", aggfunc="mean")
    rows = []
    for b in base:
        pair = piv[[best_llm, b]].dropna()
        diff = (pair[best_llm] - pair[b]).values.astype(float)
        if len(diff) < 3 or np.allclose(diff, 0):
            p = 1.0
        else:
            try:
                p = float(wilcoxon(diff, zero_method="wilcox", alternative="greater").pvalue)
            except ValueError:
                p = 1.0
        lo, hi = paired_bootstrap_ci(diff, rng)
        rows.append({"dataset": ds, "best_llm_method": best_llm, "baseline_method": b,
                     "n_seeds_paired": len(diff), "mean_f1_llm": float(pair[best_llm].mean()),
                     "mean_f1_baseline": float(pair[b].mean()), "mean_delta_f1": float(diff.mean()),
                     "bootstrap_ci_lo_95": lo, "bootstrap_ci_hi_95": hi,
                     "wilcoxon_p_llm_gt_baseline": p, "flag_focal_pair": b == best_base})
    return rows


# ── 3. per-action ────────────────────────────────────────────────────────────────────────────
def per_action(ds):
    counts = {}
    for seed_dir in sorted(io.results_dir(ds).glob("seed_*")):
        gt_path = io.injected_dir(ds, int(seed_dir.name.split("_")[1])) / "ground_truth.csv"
        if not gt_path.exists():
            continue
        gt = pd.read_csv(gt_path)
        for dj in sorted(seed_dir.glob("*_decisions.json")):
            method = dj.name.replace("_decisions.json", "")
            pa = evaluate_decisions(json.loads(dj.read_text()), gt)["per_action"]
            for a in ACTIONS:
                c = counts.setdefault((method, a), {"tp": 0, "fp": 0, "fn": 0})
                for k in c:
                    c[k] += pa[a][k]
    out = []
    for (method, a), c in sorted(counts.items()):
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out.append({"dataset": ds, "method": method, "action": a, "tp": tp, "fp": fp, "fn": fn,
                    "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)})
    return out


# ── 4. cost ──────────────────────────────────────────────────────────────────────────────────
def cost_summary(ds, df):
    rows = []
    for m, g in df[df["method"].isin(METHODS_LLM)].groupby("method"):
        d = {"dataset": ds, "method": m, "n_seeds": len(g), "mean_llm_calls": float(g["llm_calls"].mean())}
        for col in ("llm_input_tokens", "llm_output_tokens"):
            # Only report tokens the backend actually returned. A column of zeros/NaNs means
            # usage was not captured, so the cells stay blank rather than read as a measured 0.
            if col in g.columns and g[col].fillna(0).sum() > 0:
                d[f"mean_{col}"] = float(g[col].fillna(0).mean())
                d[f"total_{col}"] = int(g[col].fillna(0).sum())
        rows.append(d)
    return rows


def to_markdown(mt: pd.DataFrame) -> str:
    lines = ["| Dataset | Method | Precision | Recall | F1 | Actions | Restraint |",
             "|---|---|---|---|---|---|---|"]
    for _, r in mt.iterrows():
        cell = lambda k, d=3: f"{r[k]:.{d}f} ± {r[k + '_ci95']:.{d}f}"  # noqa: E731
        name = r["method"] + (" (π)" if r["policy_pick"] else "")
        lines.append(f"| {r['dataset']} | {name} | {cell('P')} | {cell('R')} | {cell('F1')} | "
                     f"{cell('actions', 1)} | {cell('restraint', 2)} |")
    return "\n".join(lines) + "\n"


def main():
    out = io.results_dir() / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    mt, sig, act, cost, pol = [], [], [], [], []
    # Order matters for exact reproducibility: the bootstrap RNG stream is consumed in this order.
    for ds in ["mooc", "news", "yoochoose"]:
        df = load_results(ds)
        if df is None:
            print(f"[skip] {ds}: no experiment_results.csv")
            continue
        mt += main_table(ds, df)
        sig += paired_significance(ds, df, rng)
        act += per_action(ds)
        cost += cost_summary(ds, df)
        f1 = df.groupby("method")["f1"].mean().sort_values(ascending=False)
        pick = cf.policy_mode(ds)
        if pick in f1.index:
            pol.append(f"- {ds}: richness {cf.RICHNESS[ds]} -> policy picks `{pick}` "
                       f"(F1 {f1[pick]:.3f}, rank {list(f1.index).index(pick) + 1} of {len(f1)}; "
                       f"best overall `{f1.index[0]}` {f1.iloc[0]:.3f})")

    mt_df = pd.DataFrame(mt)
    if len(mt_df):   # display in richness order, as in the paper
        mt_df = mt_df.sort_values("dataset", key=lambda c: c.map(cf.RICHNESS), kind="stable")
    mt_df.to_csv(out / "main_table.csv", index=False)
    (out / "main_table.md").write_text(to_markdown(mt_df) if len(mt_df) else "")
    pd.DataFrame(sig).to_csv(out / "significance.csv", index=False)
    pd.DataFrame(act).to_csv(out / "per_action_summary.csv", index=False)
    pd.DataFrame(cost).to_csv(out / "cost_summary.csv", index=False)
    (out / "policy_summary.md").write_text("\n".join(pol) + "\n")
    print((out / "main_table.md").read_text())
    print("\n".join(pol))
    focal = pd.DataFrame(sig)
    if len(focal):
        print("\nFocal significance (best LLM vs best structural baseline):")
        print(focal[focal["flag_focal_pair"]][["dataset", "best_llm_method", "baseline_method",
              "mean_delta_f1", "bootstrap_ci_lo_95", "bootstrap_ci_hi_95",
              "wilcoxon_p_llm_gt_baseline"]].round(4).to_string(index=False))
    print(f"\nwrote {out}/{{main_table.csv,main_table.md,significance.csv,per_action_summary.csv,"
          f"cost_summary.csv,policy_summary.md}}")


if __name__ == "__main__":
    ap = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter))
    _bootstrap.apply_roots(ap.parse_args())
    main()
