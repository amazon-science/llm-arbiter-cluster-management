"""
Robustness: signal parity (paper supplement, paragraph "Signal parity").

`smart_triggers` uses membership across windows (its MERGE rule picks the smaller of two
converging clusters; its RETIRE rule waits for consecutive low-membership windows). The arbiter's
report shows only the CURRENT membership
("- Members this window: N"), so the LLM never sees membership over recent windows. This study
removes that asymmetry: it adds one line per active cluster with the raw per-window member counts
over the last 5 windows, immediately after the "- Members this window" line:

    - Members (last 5 windows): [c_w-4, ..., c_w]

The counts are raw (no threshold, no "shrinking" verdict). A count is recorded each time the
arbiter is called, so the history starts after the two-window warm-up and shows fewer than 5
counts until enough calls have accumulated (as in the paper's runs). Nothing else changes: same prompts, same decision logic, same
scorer. The line is added by wrapping `lifecycle.arbiter._build_cluster_report`; the library
itself is not edited.

Scope: MOOC + YooChoose x stats_only + combined x 15 seeds = 60 arbiter runs (~600 LLM calls).
News is excluded because its LLM gap is semantic, not a membership trend. MOOC and YooChoose have
no member-text column, so `combined` there uses the cluster labels only, as in the main experiment.

  python scripts/robustness/signal_parity.py
Writes <RESULTS_ROOT>/robustness/signal_parity/{per_seed_results.csv,summary.csv,<ds>/seed_*/...}
"""
import argparse
import json
import logging
import re
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: E402
from lifecycle import arbiter  # noqa: E402
from lifecycle import config as cf  # noqa: E402
from lifecycle import io  # noqa: E402
from lifecycle.evaluation import evaluate_restraint  # noqa: E402
from lifecycle.llm_client import arbiter_client  # noqa: E402

logger = logging.getLogger("signal_parity")

DATASETS = ["mooc", "yoochoose"]
MODES = ["stats_only", "combined"]
N_RECENT_WINDOWS = 5
OUT_DIR = None  # set in main()

# ------------------------------------------------------------------------------------------
# Report wrapper: add a raw membership-history line per cluster
# ------------------------------------------------------------------------------------------
_ORIG_BUILD = arbiter._build_cluster_report
_MEMBERSHIP_HISTORY: dict[int, list[int]] = {}  # per run; reset before each condition
_CLUSTER_HDR_RE = re.compile(r"^### Cluster (\d+)")
_MEMBERS_LINE_PREFIX = "- Members this window:"


def _augmented_build_cluster_report(registry, features, assignments, mode, member_texts=None):
    """Record this window's member count for every active cluster (as `update_stats` has just
    set it), build the unmodified report, then insert the membership-history line after each
    cluster's "- Members this window" line."""
    for cid, info in registry.active_clusters.items():
        _MEMBERSHIP_HISTORY.setdefault(int(cid), []).append(int(info.member_count))

    base = _ORIG_BUILD(registry, features, assignments, mode, member_texts=member_texts)

    out_lines = []
    current_cid = None
    for line in base.split("\n"):
        m = _CLUSTER_HDR_RE.match(line)
        if m:
            current_cid = int(m.group(1))
        out_lines.append(line)
        if line.startswith(_MEMBERS_LINE_PREFIX) and current_cid is not None:
            hist = _MEMBERSHIP_HISTORY.get(current_cid, [])[-N_RECENT_WINDOWS:]
            out_lines.append(f"- Members (last {N_RECENT_WINDOWS} windows): {hist}")
    return "\n".join(out_lines)


# `arbiter.run` looks the builder up as a module global, so this swaps it for every run here.
arbiter._build_cluster_report = _augmented_build_cluster_report


# ------------------------------------------------------------------------------------------
# One condition run
# ------------------------------------------------------------------------------------------
def run_condition(dataset: str, mode: str, seed: int, client_factory) -> dict:
    _MEMBERSHIP_HISTORY.clear()  # fresh membership series per condition
    sd = io.load_seed(dataset, seed)

    t0 = time.time()
    result = arbiter.run(
        sd.sessions, sd.features, sd.kmeans, sd.gt, mode=mode,
        llm_client=client_factory(), cluster_labels=sd.cluster_labels,
        member_text_column=cf.MEMBER_TEXT_COLUMN[dataset],  # None for MOOC and YooChoose
        create_pop_mask=sd.create_pop_mask,
    )
    elapsed = time.time() - t0

    d = result["decisions"]
    restraint = evaluate_restraint(result["decision_log"], sd.gt_full)

    seed_dir = OUT_DIR / dataset / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    with open(seed_dir / f"signal_parity_llm_{mode}_decisions.json", "w") as f:
        json.dump(result["decision_log"], f, indent=2)

    return {
        "dataset": dataset, "mode": mode, "seed": seed, "method": f"signal_parity_llm_{mode}",
        "precision": d["precision"], "recall": d["recall"], "f1": d["f1"],
        "tp": d["tp"], "fp": d["fp"], "fn": d["fn"],
        "intervention_efficiency": d.get("intervention_efficiency", 0.0),
        "actions_per_detection": d.get("actions_per_detection", float("inf")),
        "restraint": restraint["restraint"],
        "n_controls_touched": restraint["n_controls_touched"],
        "num_actions": len(result["decision_log"]),
        "avg_silhouette": (float(result["quality"]["silhouette"].mean())
                           if len(result["quality"]) > 0 else 0),
        "llm_calls": result.get("llm_stats", {}).get("calls", 0),
        "elapsed_sec": round(elapsed, 1),
    }


# ------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------
def main():
    global OUT_DIR
    parser = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    parser.add_argument("--seeds", nargs="+", type=int, default=cf.SEEDS)
    parser.add_argument("--backend", choices=["bedrock", "anthropic"], default=cf.ARBITER_BACKEND)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    _bootstrap.apply_roots(args)
    OUT_DIR = io.results_dir() / "robustness" / "signal_parity"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Credentials precheck: one tiny call; stop immediately on failure.
    try:
        probe = arbiter_client(args.backend, args.model)
        probe.invoke_json('Respond with ONLY this JSON array: [{"cluster_id": 0, "action": "NO_ACTION", "reasoning": "smoke"}]')
    except Exception as e:  # noqa: BLE001
        logger.error(f"LLM precheck failed ({type(e).__name__}: {e}). Check credentials/model access.")
        sys.exit(2)
    client_factory = lambda: arbiter_client(args.backend, args.model)  # noqa: E731  fresh call counter per run

    total = len(args.datasets) * len(args.seeds) * len(args.modes)
    logger.info(f"Signal parity | datasets={args.datasets} modes={args.modes} "
                f"seeds={len(args.seeds)} | total runs={total}")

    rows = []
    n = 0
    for dataset in args.datasets:
        for seed in args.seeds:
            for mode in args.modes:
                n += 1
                try:
                    row = run_condition(dataset, mode, seed, client_factory)
                    rows.append(row)
                    logger.info(f"[{n}/{total}] {dataset:9s} seed={seed:<5d} {mode:10s} | "
                                f"P={row['precision']:.2f} R={row['recall']:.2f} F1={row['f1']:.3f} "
                                f"actions={row['num_actions']} restraint={row['restraint']} | "
                                f"{row['elapsed_sec']}s")
                except Exception as e:  # noqa: BLE001
                    logger.error(f"[{n}/{total}] {dataset} seed={seed} {mode} FAILED: {e}")
                    traceback.print_exc()   # failed runs are omitted, never scored as 0
                # Write the per-run CSV incrementally so partial progress survives.
                pd.DataFrame(rows).to_csv(OUT_DIR / "per_seed_results.csv", index=False)

    if not rows:
        logger.error("No run completed.")
        sys.exit(1)
    summary = (pd.DataFrame(rows).groupby(["dataset", "mode"])
               .agg(P=("precision", "mean"), R=("recall", "mean"), F1=("f1", "mean"),
                    actions=("num_actions", "mean"), restraint=("restraint", "mean"),
                    n=("seed", "count"))
               .round(4).reset_index())
    summary.to_csv(OUT_DIR / "summary.csv", index=False)
    logger.info("\n" + summary.to_string(index=False))
    logger.info(f"Outputs: {OUT_DIR}/summary.csv , {OUT_DIR}/per_seed_results.csv , "
                f"{OUT_DIR}/<dataset>/seed_<S>/signal_parity_llm_<mode>_decisions.json")


if __name__ == "__main__":
    main()
