"""
Run lifecycle methods on (dataset, seed) pairs and score them with the strict scorer.

Every (dataset, seed, method) run writes three files under <RESULTS_ROOT>/<dataset>/seed_<s>/:
  <method>_decisions.json   the structural decision log (incl. the LLM's per-decision reasoning)
  <method>_quality.csv      descriptive per-window silhouette/DBI
  <method>_metrics.json     the result row (checkpoint; lets an interrupted sweep resume)
and <RESULTS_ROOT>/<dataset>/experiment_results.csv collects all rows.
"""
from __future__ import annotations

import json
import logging
import math
import time
import traceback

import pandas as pd

from . import config as cf
from . import io
from .arbiter import run as run_llm_arbiter
from .baselines import full_retrain, monic_refit, no_evolution, smart_triggers, statistical_triggers
from .evaluation import evaluate_restraint
from .llm_client import arbiter_client

logger = logging.getLogger(__name__)

RESULT_COLUMNS = ["seed", "method", "precision", "recall", "f1", "tp", "fp", "fn",
                  "intervention_efficiency", "actions_per_detection", "restraint",
                  "n_controls_touched", "num_actions", "avg_silhouette", "avg_dbi", "elapsed_sec",
                  "llm_calls", "llm_input_tokens", "llm_output_tokens"]


def run_method(method: str, dataset: str, sd: io.SeedData, backend: str = cf.ARBITER_BACKEND,
               model_id: str | None = None, trace_path: str | None = None,
               cluster_labels: dict | None = None, member_text_column="__default__",
               llm_client=None) -> dict:
    """Run one method on one loaded seed. `cluster_labels` / `member_text_column` overrides exist
    for the label-ablation robustness study; leave them unset to reproduce the paper."""
    labels = sd.cluster_labels if cluster_labels is None else cluster_labels
    common = dict(cluster_labels=labels)
    if method == "no_evolution":
        return no_evolution.run(sd.sessions, sd.features, sd.kmeans, sd.gt, **common)
    if method == "full_retrain":
        return full_retrain.run(sd.sessions, sd.features, sd.kmeans, sd.gt, **common)
    if method == "statistical_triggers":
        return statistical_triggers.run(sd.sessions, sd.features, sd.kmeans, sd.gt, **common,
                                        create_pop_mask=sd.create_pop_mask)
    if method == "smart_triggers":
        return smart_triggers.run(sd.sessions, sd.features, sd.kmeans, sd.gt, **common,
                                  create_pop_mask=sd.create_pop_mask)
    if method == "monic_refit":
        return monic_refit.run(sd.sessions, sd.features, sd.kmeans, sd.gt, **common,
                               create_pop_mask=sd.create_pop_mask,
                               match_tau=cf.MONIC_TAU[dataset])
    if method in cf.LLM_METHODS:
        text_col = (cf.MEMBER_TEXT_COLUMN[dataset] if member_text_column == "__default__"
                    else member_text_column)
        client = llm_client or arbiter_client(backend, model_id)
        return run_llm_arbiter(sd.sessions, sd.features, sd.kmeans, sd.gt,
                               mode=method.replace("llm_", ""), llm_client=client,
                               cluster_labels=labels, member_text_column=text_col,
                               create_pop_mask=sd.create_pop_mask, trace_path=trace_path)
    raise ValueError(f"Unknown method: {method}")


def result_row(seed: int, method: str, result: dict, gt_full: pd.DataFrame, elapsed: float) -> dict:
    d = result["decisions"]
    restraint = evaluate_restraint(result["decision_log"], gt_full)
    q = result["quality"]
    row = {
        "seed": seed, "method": method,
        "precision": d["precision"], "recall": d["recall"], "f1": d["f1"],
        "tp": d["tp"], "fp": d["fp"], "fn": d["fn"],
        "intervention_efficiency": d.get("intervention_efficiency", 0.0),
        "actions_per_detection": d.get("actions_per_detection", math.inf),
        "restraint": restraint["restraint"],
        "n_controls_touched": restraint["n_controls_touched"],
        "num_actions": len(result["decision_log"]),
        "avg_silhouette": float(q["silhouette"].mean()) if len(q) else 0.0,
        "avg_dbi": float(q["dbi"].mean()) if len(q) and "dbi" in q else None,
        "elapsed_sec": round(elapsed, 1),
    }
    if "llm_stats" in result:
        row["llm_calls"] = result["llm_stats"]["calls"]
        row["llm_input_tokens"] = result["llm_stats"]["input_tokens"]
        row["llm_output_tokens"] = result["llm_stats"]["output_tokens"]
    return row


def run_grid(dataset: str, seeds: list[int], methods: list[str], backend: str = cf.ARBITER_BACKEND,
             model_id: str | None = None, resume: bool = True, trace: bool = False) -> pd.DataFrame:
    out_root = io.results_dir(dataset)
    total = len(seeds) * len(methods)
    logger.info(f"[{dataset}] seeds={seeds} methods={methods} runs={total}")
    failures = []
    for seed in seeds:
        sd = None
        seed_dir = out_root / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        for method in methods:
            ckpt = seed_dir / f"{method}_metrics.json"
            if resume and ckpt.exists():
                logger.info(f"  seed={seed} {method:22s} | cached")
                continue
            if sd is None:
                sd = io.load_seed(dataset, seed)
            t0 = time.time()
            trace_path = str(seed_dir / f"{method}_trace.jsonl") if (trace and method in cf.LLM_METHODS) else None
            if trace_path:
                open(trace_path, "w").close()
            try:
                result = run_method(method, dataset, sd, backend=backend, model_id=model_id,
                                    trace_path=trace_path)
            except Exception as e:  # noqa: BLE001 — record and continue; never write a fake row
                logger.error(f"  seed={seed} {method:22s} | FAILED: {e}")
                traceback.print_exc()
                failures.append((seed, method, str(e)))
                continue
            row = result_row(seed, method, result, sd.gt_full, time.time() - t0)
            with open(seed_dir / f"{method}_decisions.json", "w") as f:
                json.dump(result["decision_log"], f, indent=2)
            result["quality"].to_csv(seed_dir / f"{method}_quality.csv", index=False)
            ckpt.write_text(json.dumps(row))
            logger.info(f"  seed={seed} {method:22s} | P={row['precision']:.2f} R={row['recall']:.2f} "
                        f"F1={row['f1']:.2f} actions={row['num_actions']} | {row['elapsed_sec']}s")

    df = collect(dataset)
    if failures:
        logger.error(f"[{dataset}] {len(failures)} run(s) FAILED and are absent from the results: "
                     f"{[(s, m) for s, m, _ in failures]}. Re-run the same command to retry them.")
    return df


def collect(dataset: str) -> pd.DataFrame:
    """Gather every <method>_metrics.json checkpoint into experiment_results.csv."""
    out_root = io.results_dir(dataset)
    rows = [json.loads(p.read_text()) for p in sorted(out_root.glob("seed_*/*_metrics.json"))]
    df = pd.DataFrame(rows, columns=RESULT_COLUMNS) if rows else pd.DataFrame(columns=RESULT_COLUMNS)
    if len(df):
        order = {m: i for i, m in enumerate(cf.ALL_METHODS)}
        df = df.sort_values(["seed", "method"], key=lambda s: s.map(order) if s.name == "method" else s)
    out_root.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_root / "experiment_results.csv", index=False)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return (df.groupby("method")
              .agg(n_seeds=("seed", "nunique"), P=("precision", "mean"), R=("recall", "mean"),
                   F1=("f1", "mean"), actions=("num_actions", "mean"),
                   restraint=("restraint", "mean"))
              .reindex([m for m in cf.ALL_METHODS if m in set(df["method"])]).round(3))
