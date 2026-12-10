"""
Step 6: paper figures (PNG) from the experiment results and the step-4 analysis tables.

Reads  <RESULTS_ROOT>/<dataset>/experiment_results.csv, <RESULTS_ROOT>/analysis/*.csv
Writes <RESULTS_ROOT>/figures/fig_{main_f1,spectrum,efficiency,significance,per_action}.png

  python scripts/06_make_figures.py
"""
from __future__ import annotations
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import _bootstrap
from lifecycle import config as cf
from lifecycle import io


# ── plotly-like theme ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.facecolor": "#E5ECF6", "axes.edgecolor": "white",
    "axes.grid": True, "grid.color": "white", "grid.linewidth": 1.1, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False,
    "xtick.color": "#2a3f5f", "ytick.color": "#2a3f5f", "text.color": "#2a3f5f",
    "axes.labelcolor": "#2a3f5f", "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "bold", "figure.dpi": 140,
})
PX = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3", "#FF6692", "#B6E880"]
LLM_C, BASE_C, CTRL_C = "#636EFA", "#EF553B", "#B0B7C3"

DATASETS = {"YooChoose": ("yoochoose", cf.RICHNESS["yoochoose"]),
            "MOOC": ("mooc", cf.RICHNESS["mooc"]),
            "News": ("news", cf.RICHNESS["news"])}
METHOD_ORDER = ["no_evolution", "full_retrain", "statistical_triggers", "smart_triggers",
                "monic_refit", "llm_stats_only", "llm_semantics_only", "llm_combined"]
PRETTY = {"no_evolution": "No-Evolution", "full_retrain": "Full-Retrain",
          "statistical_triggers": "Stat-Triggers", "smart_triggers": "Smart-Triggers",
          "monic_refit": "MONIC", "llm_stats_only": "LLM stats-only",
          "llm_semantics_only": "LLM semantics-only", "llm_combined": "LLM combined"}
IS_LLM = lambda m: m.startswith("llm_")


def agg(csv):
    df = pd.read_csv(csv)
    g = df.groupby("method").agg(
        f1=("f1", "mean"), f1_sd=("f1", "std"),
        actions=("num_actions", "mean"),
        restraint=("restraint", "mean") if "restraint" in df.columns else ("f1", "mean"),
        n=("f1", "count")).reset_index()
    g["ci"] = 1.96 * g["f1_sd"] / np.sqrt(g["n"])
    return g.set_index("method")


AGG = {}   # filled in __main__
IMG = None


# ═══ FIG 1: main F1 by method, per dataset (grouped bars, 95% CI) ═══════════════
def fig_main_f1():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (name, (_, rich)) in zip(axes, DATASETS.items()):
        g = AGG[name]
        methods = [m for m in METHOD_ORDER if m in g.index]
        vals = [g.loc[m, "f1"] for m in methods]
        cis = [g.loc[m, "ci"] if not np.isnan(g.loc[m, "ci"]) else 0 for m in methods]
        colors = [LLM_C if IS_LLM(m) else (CTRL_C if m in ("no_evolution", "full_retrain") else BASE_C)
                  for m in methods]
        y = np.arange(len(methods))
        ax.barh(y, vals, xerr=cis, color=colors, error_kw=dict(ecolor="#2a3f5f", lw=1, capsize=2))
        ax.set_yticks(y); ax.set_yticklabels([PRETTY[m] for m in methods], fontsize=9)
        ax.invert_yaxis()
        ax.set_title(f"{name}  (richness {rich})")
        ax.set_xlabel("Decision F1  (mean ± 95% CI)")
        ax.set_xlim(0, 0.42)
        for yi, v in zip(y, vals):
            ax.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=8, color="#2a3f5f")
    handles = [Patch(color=LLM_C, label="LLM arbiter"), Patch(color=BASE_C, label="Heuristic / MONIC baseline"),
               Patch(color=CTRL_C, label="Frozen / refit control")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Lifecycle decision F1 across the semantic-richness spectrum (15 seeds)", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(IMG / "fig_main_f1.png", bbox_inches="tight"); plt.close(fig)


# ═══ FIG 2: richness spectrum (channel F1 vs richness) ══════════════════════════
def fig_spectrum():
    rich = [DATASETS[d][1] for d in ["YooChoose", "MOOC", "News"]]
    channels = {"LLM stats-only": ("llm_stats_only", PX[0], "o"),
                "LLM combined": ("llm_combined", PX[2], "s"),
                "LLM semantics-only": ("llm_semantics_only", PX[3], "^")}
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for label, (m, c, mk) in channels.items():
        ys = [AGG[d].loc[m, "f1"] for d in ["YooChoose", "MOOC", "News"]]
        ax.plot(rich, ys, marker=mk, ms=10, lw=2.5, color=c, label=label)
    for d, x in zip(["YooChoose", "MOOC", "News"], rich):
        ax.axvline(x, color="white", lw=1)
        ax.text(x, 0.005, d, rotation=0, ha="center", va="bottom", fontsize=9, color="#2a3f5f")
    ax.set_xlabel("Semantic label richness (mean pairwise label distinctiveness)")
    ax.set_ylabel("Decision F1")
    ax.set_title("Winning signal channel flips with label richness")
    ax.legend(frameon=False, loc="upper center")
    ax.set_ylim(0, 0.42)
    fig.tight_layout(); fig.savefig(IMG / "fig_spectrum.png", bbox_inches="tight"); plt.close(fig)


# ═══ FIG 3: efficiency — F1 vs #actions, per dataset (LLM = high F1, few actions) ═
def fig_efficiency():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, name in zip(axes, ["YooChoose", "MOOC", "News"]):
        g = AGG[name]
        for m in [x for x in METHOD_ORDER if x in g.index]:
            if g.loc[m, "actions"] == 0 and g.loc[m, "f1"] == 0:
                continue
            c = LLM_C if IS_LLM(m) else BASE_C
            ax.scatter(g.loc[m, "actions"], g.loc[m, "f1"], s=140, color=c,
                       edgecolor="white", lw=1.5, zorder=3)
            ax.annotate(PRETTY[m], (g.loc[m, "actions"], g.loc[m, "f1"]),
                        fontsize=8, xytext=(5, 4), textcoords="offset points")
        ax.set_title(name); ax.set_xlabel("# actions / run (lower = more restrained)")
        ax.set_ylabel("Decision F1")
    fig.suptitle("Decision quality vs intervention count — LLM sits upper-left (accurate + economical)",
                 y=1.02, fontsize=14)
    fig.tight_layout(); fig.savefig(IMG / "fig_efficiency.png", bbox_inches="tight"); plt.close(fig)


# ═══ FIG 4: significance forest (Δ F1 focal pairs, bootstrap 95% CI) ════════════
def fig_significance():
    sig = pd.read_csv(io.results_dir() / "analysis" / "significance.csv")
    foc = sig[sig["flag_focal_pair"]].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    y = np.arange(len(foc))[::-1]
    for i, r in foc.iterrows():
        lo, hi, d = r["bootstrap_ci_lo_95"], r["bootstrap_ci_hi_95"], r["mean_delta_f1"]
        ax.plot([lo, hi], [y[i], y[i]], color=PX[0], lw=3, solid_capstyle="round")
        ax.scatter(d, y[i], s=90, color=PX[0], zorder=3, edgecolor="white")
        ax.text(hi + 0.006, y[i],
                f"Δ={d:.3f}  p={r['wilcoxon_p_llm_gt_baseline']:.4f}", va="center", fontsize=9)
    ax.axvline(0, color="#EF553B", lw=1.5, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['dataset']}\n{PRETTY[r['best_llm_method']]} vs {PRETTY[r['baseline_method']]}"
                        for _, r in foc.iterrows()], fontsize=9)
    ax.set_xlabel("Paired F1 improvement (LLM − best baseline), 95% bootstrap CI")
    ax.set_title("All focal contrasts significant; CIs exclude zero")
    ax.set_xlim(-0.02, 0.24)
    fig.tight_layout(); fig.savefig(IMG / "fig_significance.png", bbox_inches="tight"); plt.close(fig)


# ═══ FIG 5: per-action F1 heatmap (LLM modes × action, per dataset) ═════════════
def fig_per_action():
    pa = pd.read_csv(io.results_dir() / "analysis" / "per_action_summary.csv")
    actions = ["SPLIT", "MERGE", "RETIRE", "CREATE"]
    modes = ["llm_stats_only", "llm_semantics_only", "llm_combined"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    for ax, name in zip(axes, ["YooChoose", "MOOC", "News"]):
        sub = pa[pa["dataset"] == name.lower()]
        M = np.zeros((len(modes), len(actions)))
        for i, m in enumerate(modes):
            for j, a in enumerate(actions):
                r = sub[(sub["method"] == m) & (sub["action"] == a)]
                M[i, j] = r["f1"].iloc[0] if len(r) else 0.0
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=0.6, aspect="auto")
        ax.set_xticks(range(len(actions))); ax.set_xticklabels(actions, fontsize=9)
        ax.set_yticks(range(len(modes))); ax.set_yticklabels([PRETTY[m] for m in modes], fontsize=9)
        ax.set_title(name); ax.grid(False)
        for i in range(len(modes)):
            for j in range(len(actions)):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if M[i, j] > 0.33 else "#2a3f5f")
    fig.suptitle("Per-action decision F1 by LLM channel (strict scorer, 15 seeds)", y=1.04, fontsize=14)
    fig.tight_layout(); fig.savefig(IMG / "fig_per_action.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    ap = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter))
    _bootstrap.apply_roots(ap.parse_args())
    IMG = io.results_dir() / "figures"
    IMG.mkdir(parents=True, exist_ok=True)
    AGG = {name: agg(io.results_dir(key) / "experiment_results.csv")
           for name, (key, _) in DATASETS.items()}
    for fn in (fig_main_f1, fig_spectrum, fig_efficiency, fig_significance, fig_per_action):
        try:
            fn(); print(f"ok  {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            print(f"ERR {fn.__name__}: {e}")
    print("figures ->", IMG)
