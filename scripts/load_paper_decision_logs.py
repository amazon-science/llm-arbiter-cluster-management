"""
Use the paper's LLM decision logs instead of new LLM runs (no LLM calls, no credentials).

expected_results/decision_logs/<dataset>/seed_<s>/llm_<mode>_decisions.json holds every decision
the arbiter made in the paper's main experiment (3 datasets x 3 modes x 15 seeds = 135 logs),
including its per-decision reasoning. This script installs them into <RESULTS_ROOT> so that
steps 04-07 regenerate the paper's LLM tables from the paper's own decisions.

For each dataset x seed x LLM method it:
  1. copies the log to <RESULTS_ROOT>/<dataset>/seed_<s>/llm_<mode>_decisions.json,
  2. re-scores it with the strict scorer against YOUR ground truth from step 02 and checks that
     TP/FP/FN, precision, recall, F1, restraint and the action count equal the paper's per-seed
     row (expected_results/per_seed_metrics/),
  3. writes the run checkpoint <method>_metrics.json from the paper's per-seed row. Fields a log
     cannot give (silhouette, elapsed time, call count) come from the paper's run.
It then rebuilds <RESULTS_ROOT>/<dataset>/experiment_results.csv.

Run steps 00-02 first (the ground truth comes from step 02), and `03_run_experiment.py
--skip-llm` for the baselines, which 04 compares against. Existing LLM results are never
overwritten unless you pass --force.

  python scripts/load_paper_decision_logs.py --dataset all
  python scripts/04_analyze.py && python scripts/05_window_tolerance.py && python scripts/07_compare_to_paper.py
"""
import argparse
import json
import shutil
import sys

import numpy as np
import pandas as pd

import _bootstrap
from lifecycle import config as cf
from lifecycle import io, runner
from lifecycle.evaluation import evaluate_decisions, evaluate_restraint

CHECK = ["tp", "fp", "fn", "precision", "recall", "f1", "restraint", "n_controls_touched",
         "num_actions"]


def _clean(v):
    """JSON-safe scalar: NaN -> None, numpy -> Python."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return v.item() if hasattr(v, "item") else v


def install(dataset: str, seeds: list[int], methods: list[str], force: bool) -> list[str]:
    paper = pd.read_csv(cf.EXPECTED_DIR / "per_seed_metrics" / f"{dataset}_experiment_results.csv")
    problems = []
    for seed in seeds:
        gt_path = io.injected_dir(dataset, seed) / "ground_truth.csv"
        if not gt_path.exists():
            problems.append(f"{dataset} seed {seed}: no ground truth at {gt_path} (run step 02)")
            continue
        gt_full = pd.read_csv(gt_path)
        gt = gt_full[gt_full["action"] != "NO_ACTION"]
        seed_dir = io.results_dir(dataset) / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        for method in methods:
            src = cf.EXPECTED_DIR / "decision_logs" / dataset / f"seed_{seed}" / f"{method}_decisions.json"
            dst_log, dst_ckpt = seed_dir / f"{method}_decisions.json", seed_dir / f"{method}_metrics.json"
            row = paper[(paper["seed"] == seed) & (paper["method"] == method)]
            if not src.exists() or len(row) != 1:
                problems.append(f"{dataset} seed {seed} {method}: paper log or per-seed row missing")
                continue
            if (dst_log.exists() or dst_ckpt.exists()) and not force:
                problems.append(f"{dataset} seed {seed} {method}: results already exist "
                                f"(pass --force to replace them with the paper's)")
                continue
            log = json.loads(src.read_text())
            d = evaluate_decisions(log, gt)
            r = evaluate_restraint(log, gt_full)
            mine = {**{k: d[k] for k in ["tp", "fp", "fn", "precision", "recall", "f1"]},
                    "restraint": r["restraint"], "n_controls_touched": r["n_controls_touched"],
                    "num_actions": len(log)}
            ref = row.iloc[0]
            bad = [k for k in CHECK if not np.isclose(float(mine[k]), float(ref[k]), atol=1e-9)]
            if bad:
                problems.append(f"{dataset} seed {seed} {method}: re-scored log differs from the "
                                f"paper on {bad} (check the step-02 ground truth)")
                continue
            shutil.copyfile(src, dst_log)
            dst_ckpt.write_text(json.dumps({k: _clean(ref[k]) for k in runner.RESULT_COLUMNS
                                            if k in ref.index}))
        print(f"[{dataset}] seed {seed}: done")
    runner.collect(dataset)
    return problems


if __name__ == "__main__":
    ap = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--dataset", choices=[*cf.DATASETS, "all"], default="all")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(cf.SEEDS))
    ap.add_argument("--methods", nargs="+", choices=list(cf.LLM_METHODS), default=list(cf.LLM_METHODS))
    ap.add_argument("--force", action="store_true", help="replace existing LLM results")
    args = ap.parse_args()
    _bootstrap.apply_roots(args)
    datasets = list(cf.DATASETS) if args.dataset == "all" else [args.dataset]
    problems = [p for ds in datasets for p in install(ds, args.seeds, args.methods, args.force)]
    n = len(datasets) * len(args.seeds) * len(args.methods)
    print(f"\ninstalled and verified {n - len(problems)} of {n} paper decision logs")
    if problems:
        print("\n".join(problems))
        sys.exit(1)
