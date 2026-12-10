"""
Supplementary: window-tolerance sensitivity. Re-scores the SAVED decision logs with the strict
scorer at +/-1, +/-2 (paper default), +/-3 windows and reports best-LLM vs best-baseline at each.
No LLM calls. Writes <RESULTS_ROOT>/analysis/window_tolerance_sensitivity.csv.

  python scripts/05_window_tolerance.py
"""
import argparse
import json

import numpy as np
import pandas as pd

import _bootstrap
from lifecycle import config as cf
from lifecycle import io
from lifecycle.evaluation import evaluate_decisions

DATASETS = {"MOOC": "mooc", "News": "news", "YooChoose": "yoochoose"}
TOLERANCES = [1, 2, 3]


def main():
    summary_rows = []
    for ds, key in DATASETS.items():
        res_root = io.results_dir(key)
        gt_root = io.injected_dir(key)
        seed_dirs = sorted(p for p in res_root.glob("seed_*") if p.is_dir())
        # per (method, tol) -> list of per-seed f1
        acc = {}
        n_seeds = 0
        for sd in seed_dirs:
            seed = sd.name
            gt_path = gt_root / seed / "ground_truth.csv"
            if not gt_path.exists():
                continue
            gt = pd.read_csv(gt_path)
            found_any = False
            for dec_file in sorted(sd.glob("*_decisions.json")):
                method = dec_file.name.replace("_decisions.json", "")
                with open(dec_file) as f:
                    decisions = json.load(f)
                if not isinstance(decisions, list):
                    continue
                found_any = True
                for tol in TOLERANCES:
                    r = evaluate_decisions(decisions, gt, window_tolerance=tol)
                    acc.setdefault((method, tol), []).append(r["f1"])
            if found_any:
                n_seeds += 1

        # aggregate mean F1
        methods = sorted({m for (m, _t) in acc})
        table = {}
        for m in methods:
            table[m] = {tol: float(np.mean(acc[(m, tol)])) for tol in TOLERANCES if (m, tol) in acc}

        # rank at each tol, report ordering + best-LLM vs best-baseline
        llm_methods = set(cf.LLM_METHODS)
        print(f"\n===== {ds}  (seeds scored: {n_seeds}) =====")
        hdr = "method".ljust(24) + "".join(f"  tol=+/-{t}".rjust(12) for t in TOLERANCES)
        print(hdr)
        for m in sorted(methods, key=lambda mm: -table[mm].get(2, 0)):
            line = m.ljust(24) + "".join(f"{table[m].get(t, float('nan')):12.3f}" for t in TOLERANCES)
            print(line)
        # ranking of methods per tol (best->worst) to detect reordering
        for tol in TOLERANCES:
            order = [m for m in sorted(methods, key=lambda mm: -table[mm].get(tol, -1))]
            best_llm = max((m for m in methods if m in llm_methods),
                           key=lambda mm: table[mm].get(tol, -1), default=None)
            best_base = max((m for m in methods if m not in llm_methods),
                            key=lambda mm: table[mm].get(tol, -1), default=None)
            delta = (table[best_llm].get(tol, 0) - table[best_base].get(tol, 0)) if best_llm and best_base else float("nan")
            summary_rows.append({
                "dataset": ds, "tol": tol,
                "top_method": order[0] if order else None,
                "best_llm": best_llm, "best_llm_f1": round(table[best_llm].get(tol, float("nan")), 3) if best_llm else None,
                "best_baseline": best_base, "best_baseline_f1": round(table[best_base].get(tol, float("nan")), 3) if best_base else None,
                "llm_minus_baseline": round(delta, 3),
            })

    print("\n\n===== SUMMARY: best-LLM vs best-baseline across tolerances =====")
    sdf = pd.DataFrame(summary_rows)
    print(sdf.to_string(index=False))
    out = io.results_dir() / "analysis" / "window_tolerance_sensitivity.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    sdf.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    ap = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter))
    _bootstrap.apply_roots(ap.parse_args())
    main()
