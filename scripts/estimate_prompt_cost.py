"""
Supplementary: estimate the arbiter's input-prompt size (and hence cost) WITHOUT any LLM call.

The per-window report is deterministic given the initial model and the injected features, so we
replay the registry loop offline (assign -> update_stats -> build report) at the base cluster count,
exactly as the arbiter does, but without calling the LLM and without applying decisions. Input
tokens are approximated as characters / 4. (Exact token counts are recorded by the runner when
the backend returns usage.)

  python scripts/estimate_prompt_cost.py --dataset mooc --mode stats_only --seed 42
"""
import argparse
import json
import statistics as st

import numpy as np

import _bootstrap
from lifecycle import config as cf
from lifecycle import io
from lifecycle.arbiter import _build_cluster_report
from lifecycle.cluster_state import ClusterRegistry

CHARS_PER_TOKEN = 4
PH = len("{cluster_report}")


def input_estimate(dataset="mooc", mode="stats_only", seed=42):
    sd = io.load_seed(dataset, seed)
    reg = ClusterRegistry(sd.kmeans, 0, sd.cluster_labels)
    tmpl = len((cf.PROMPTS_DIR / f"arbiter_{mode}.txt").read_text())
    text_col = cf.MEMBER_TEXT_COLUMN[dataset]
    reports = []
    for w in range(int(sd.sessions["window"].max()) + 1):
        m = (sd.sessions["window"] == w).values
        wf = sd.features[m]
        if len(wf) == 0:
            continue
        a = reg.assign_sessions(wf)
        reg.update_stats(wf, a, w)
        if w < cf.ARBITER_WARMUP_WINDOWS:
            continue
        texts = sd.sessions.loc[m, text_col].tolist() if text_col and mode != "stats_only" else None
        reports.append(len(_build_cluster_report(reg, wf, a, mode, member_texts=texts)))
    prompt = [tmpl - PH + r for r in reports]
    k = reg.num_active
    return {"dataset": dataset, "mode": mode, "seed": seed, "clusters": k, "windows": len(reports),
            "report_chars_mean": round(st.mean(reports)), "prompt_chars_mean": round(st.mean(prompt)),
            "input_tokens_mean": round(st.mean(prompt) / CHARS_PER_TOKEN),
            "per_cluster_report_chars": round(st.mean(reports) / k)}


if __name__ == "__main__":
    ap = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--dataset", choices=cf.DATASETS, default="mooc")
    ap.add_argument("--mode", choices=["stats_only", "semantics_only", "combined"], default="stats_only")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    _bootstrap.apply_roots(args)
    print(json.dumps(input_estimate(args.dataset, args.mode, args.seed), indent=2))
