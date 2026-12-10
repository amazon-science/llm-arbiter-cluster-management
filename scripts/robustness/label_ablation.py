"""
Robustness: label-causality ablation (paper supplement, Table "Label-causality ablation").

Re-runs the LLM arbiter with the semantic signal destroyed, to test whether the richness pattern
is causal. Datasets News + YooChoose; modes combined + semantics_only (stats_only never sees
labels); perturbations:
  SHUFFLE  permute cluster-label values across ids, and (News) shuffle member texts across rows
  GENERIC  every label -> "cluster <id>", and (News) every member text -> a neutral constant
=> 2 datasets x 2 modes x 2 perturbations x 15 seeds = 120 arbiter runs (~1,200 LLM calls).
The real-label reference F1 is read from the main experiment's results (not re-run).
YooChoose has no member-text column in the main experiment, so only its labels are perturbed.

Note: the original study seeded the shuffle from Python's per-process-randomized `hash()`, so its
exact permutations cannot be regenerated; this version uses a stable CRC32-derived seed.

  python scripts/robustness/label_ablation.py
Writes <RESULTS_ROOT>/robustness/ablation_labels/{per_seed_results.csv,summary.csv,<ds>/seed_*/...}
"""
import argparse
import json
import logging
import math
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: E402
from lifecycle import config as cf  # noqa: E402
from lifecycle import io  # noqa: E402
from lifecycle.arbiter import run as run_llm_arbiter  # noqa: E402
from lifecycle.evaluation import evaluate_restraint  # noqa: E402
from lifecycle.llm_client import arbiter_client  # noqa: E402

logger = logging.getLogger("label_ablation")

MODES = ["combined", "semantics_only"]
PERTURBATIONS = ["shuffle", "generic"]
GENERIC_TEXT = "user activity"  # neutral, semantically-void member-text constant
OUT_DIR = None  # set in main()


def load_seed(dataset: str, seed: int):
    sd = io.load_seed(dataset, seed)
    return (sd.sessions, sd.features, sd.kmeans, sd.cluster_labels, sd.gt, sd.gt_full,
            sd.create_pop_mask, cf.MEMBER_TEXT_COLUMN[dataset])


# ------------------------------------------------------------------------------------------
# Perturbations (return NEW copies; never mutate the loaded objects/files)
# ------------------------------------------------------------------------------------------
def perturb_labels(cluster_labels: dict, perturbation: str, rng: np.random.Generator) -> dict:
    if cluster_labels is None:
        return None
    ids = list(cluster_labels.keys())
    if perturbation == "shuffle":
        vals = [cluster_labels[i] for i in ids]
        perm = rng.permutation(len(vals))
        return {ids[i]: vals[perm[i]] for i in range(len(ids))}
    if perturbation == "generic":
        return {i: f"cluster {i}" for i in ids}
    raise ValueError(perturbation)


def perturb_sessions(sessions: pd.DataFrame, member_text_column: str | None,
                     perturbation: str, rng: np.random.Generator) -> pd.DataFrame:
    """Return a copy of `sessions` with the member-text column perturbed. No-op (copy) when the
    dataset has no member text column (YooChoose)."""
    if member_text_column is None or member_text_column not in sessions.columns:
        return sessions  # nothing to perturb; arbiter won't read a text column
    s = sessions.copy()
    if perturbation == "shuffle":
        # Shuffle text values across ALL rows -> breaks text<->cluster (and text<->window) link.
        vals = s[member_text_column].to_numpy()
        perm = rng.permutation(len(vals))
        s[member_text_column] = vals[perm]
    elif perturbation == "generic":
        s[member_text_column] = GENERIC_TEXT
    else:
        raise ValueError(perturbation)
    return s


def condition_rng(seed: int, dataset: str, mode: str, perturbation: str) -> np.random.Generator:
    """Deterministic but distinct per (seed, dataset, mode, perturbation)."""
    key = f"{dataset}|{mode}|{perturbation}|{seed}"
    return np.random.default_rng(zlib.crc32(key.encode()))


# ------------------------------------------------------------------------------------------
# One condition run
# ------------------------------------------------------------------------------------------
def run_condition(dataset, seed, mode, perturbation, loaded, client_factory):
    (sessions, features, kmeans, cluster_labels, gt_actionable, gt_full,
     create_pop_mask, member_text_column) = loaded
    rng = condition_rng(seed, dataset, mode, perturbation)

    pert_labels = perturb_labels(cluster_labels, perturbation, rng)
    pert_sessions = perturb_sessions(sessions, member_text_column, perturbation, rng)

    result = run_llm_arbiter(
        pert_sessions, features, kmeans, gt_actionable, mode=mode,
        llm_client=client_factory(), cluster_labels=pert_labels,
        member_text_column=member_text_column, create_pop_mask=create_pop_mask,
    )
    d = result["decisions"]
    restraint = evaluate_restraint(result["decision_log"], gt_full)

    # Persist decision log (only place we write per-seed artifacts).
    seed_dir = OUT_DIR / dataset / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    with open(seed_dir / f"{mode}_{perturbation}_decisions.json", "w") as f:
        json.dump(result["decision_log"], f, indent=2)

    return {
        "dataset": dataset, "seed": seed, "mode": mode, "perturbation": perturbation,
        "precision": d["precision"], "recall": d["recall"], "f1": d["f1"],
        "tp": d["tp"], "fp": d["fp"], "fn": d["fn"],
        "num_actions": len(result["decision_log"]),
        "restraint": restraint["restraint"],
        "n_controls_touched": restraint["n_controls_touched"],
    }


# ------------------------------------------------------------------------------------------
# Aggregation
# ------------------------------------------------------------------------------------------
def ci95_halfwidth(vals) -> float:
    v = np.asarray(vals, dtype=float)
    n = len(v)
    if n < 2:
        return 0.0
    return float(1.96 * v.std(ddof=1) / math.sqrt(n))


def read_reference_f1(dataset: str, mode: str) -> float | None:
    """Real-label F1 for llm_<mode> from the main experiment's results (read-only)."""
    csv = io.results_dir(dataset) / "experiment_results.csv"
    if not csv.exists():
        return None
    df = pd.read_csv(csv)
    method = f"llm_{mode}"
    sub = df[df["method"] == method]
    if len(sub) == 0:
        return None
    return round(float(sub["f1"].mean()), 4)


# ------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------
def main():
    global OUT_DIR
    parser = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--datasets", nargs="+", default=["news", "yoochoose"])
    parser.add_argument("--modes", nargs="+", default=MODES)
    parser.add_argument("--perturbations", nargs="+", default=PERTURBATIONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=cf.SEEDS)
    parser.add_argument("--backend", choices=["bedrock", "anthropic"], default=cf.ARBITER_BACKEND)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    _bootstrap.apply_roots(args)
    OUT_DIR = io.results_dir() / "robustness" / "ablation_labels"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Credentials precheck: one tiny call; stop immediately on failure ---
    try:
        probe = arbiter_client(args.backend, args.model)
        probe.invoke_json('Respond with ONLY this JSON array: [{"cluster_id": 0, "action": "NO_ACTION", "reasoning": "smoke"}]')
    except Exception as e:  # noqa: BLE001
        logger.error(f"LLM precheck failed ({type(e).__name__}: {e}). Check credentials/model access.")
        sys.exit(2)
    client_factory = lambda: arbiter_client(args.backend, args.model)  # noqa: E731  fresh call counter per run

    total = (len(args.datasets) * len(args.modes) * len(args.perturbations) * len(args.seeds))
    logger.info(f"Label-ablation | datasets={args.datasets} modes={args.modes} "
                f"perturbations={args.perturbations} seeds={len(args.seeds)} | total runs={total}")

    rows = []
    done = 0
    for dataset in args.datasets:
        for seed in args.seeds:
            loaded = load_seed(dataset, seed)
            for mode in args.modes:
                for perturbation in args.perturbations:
                    t0 = time.time()
                    try:
                        row = run_condition(dataset, seed, mode, perturbation, loaded, client_factory)
                        row["elapsed_sec"] = round(time.time() - t0, 1)
                        rows.append(row)
                        logger.info(
                            f"[{done+1}/{total}] {dataset:9s} seed={seed:<5d} {mode:15s} "
                            f"{perturbation:7s} | P={row['precision']:.2f} R={row['recall']:.2f} "
                            f"F1={row['f1']:.3f} actions={row['num_actions']} "
                            f"restraint={row['restraint']} | {row['elapsed_sec']}s"
                        )
                    except Exception as e:  # noqa: BLE001
                        logger.error(f"[{done+1}/{total}] {dataset} seed={seed} {mode} "
                                     f"{perturbation} FAILED: {e}")
                        traceback.print_exc()   # failed runs are omitted, never scored as 0
                    done += 1
                    # Write raw per-run CSV incrementally so partial progress survives.
                    pd.DataFrame(rows).to_csv(OUT_DIR / "per_seed_results.csv", index=False)

    df = pd.DataFrame(rows)

    # --- Aggregate per (dataset, mode, perturbation) ---
    summary_rows = []
    for dataset in args.datasets:
        for mode in args.modes:
            ref_f1 = read_reference_f1(dataset, mode)
            # Reference row (real labels, from the main experiment — NOT re-run).
            summary_rows.append({
                "dataset": dataset, "mode": mode, "perturbation": "real_labels(reference)",
                "f1_mean": ref_f1, "f1_ci": None,
                "precision": None, "recall": None, "actions": None, "restraint": None,
            })
            for perturbation in args.perturbations:
                sub = df[(df["dataset"] == dataset) & (df["mode"] == mode)
                         & (df["perturbation"] == perturbation)]
                if len(sub) == 0:
                    continue
                restr_vals = sub["restraint"].dropna()
                summary_rows.append({
                    "dataset": dataset, "mode": mode, "perturbation": perturbation,
                    "f1_mean": round(float(sub["f1"].mean()), 4),
                    "f1_ci": round(ci95_halfwidth(sub["f1"]), 4),
                    "precision": round(float(sub["precision"].mean()), 4),
                    "recall": round(float(sub["recall"].mean()), 4),
                    "actions": round(float(sub["num_actions"].mean()), 2),
                    "restraint": (round(float(restr_vals.mean()), 4) if len(restr_vals) else None),
                })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "summary.csv", index=False)

    logger.info("\n" + "=" * 78)
    logger.info("LABEL-ABLATION SUMMARY (real-label reference vs shuffle vs generic)")
    logger.info("=" * 78)
    logger.info("\n" + summary.to_string(index=False))
    logger.info(f"\nOutputs: {OUT_DIR}/summary.csv , {OUT_DIR}/per_seed_results.csv , "
                f"{OUT_DIR}/<dataset>/seed_<S>/<mode>_<perturbation>_decisions.json")


if __name__ == "__main__":
    main()
