"""
Paths and per-seed loading. Every script reads data through here so the on-disk layout is
defined once:

    <DATA_ROOT>/raw/<dataset>/...                       downloaded public sources
    <DATA_ROOT>/processed/<dataset>/...                 seed-independent prep artifacts
    <DATA_ROOT>/injected/<dataset>/seed_<s>/...         per-seed drifted features + ground truth
    <RESULTS_ROOT>/<dataset>/experiment_results.csv     per-seed x per-method metrics
    <RESULTS_ROOT>/<dataset>/seed_<s>/<method>_decisions.json
    <RESULTS_ROOT>/analysis/ , <RESULTS_ROOT>/robustness/<name>/
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as cf


def raw_dir(dataset: str, data_root: Path | None = None) -> Path:
    return (data_root or cf.DATA_ROOT) / "raw" / dataset


def processed_dir(dataset: str, data_root: Path | None = None) -> Path:
    return (data_root or cf.DATA_ROOT) / "processed" / dataset


def injected_dir(dataset: str, seed: int | None = None, data_root: Path | None = None) -> Path:
    d = (data_root or cf.DATA_ROOT) / "injected" / dataset
    return d if seed is None else d / f"seed_{seed}"


def results_dir(dataset: str | None = None, results_root: Path | None = None) -> Path:
    r = results_root or cf.RESULTS_ROOT
    return r if dataset is None else r / dataset


@dataclass
class SeedData:
    sessions: pd.DataFrame          # one row per session/article, with a `window` column
    features: np.ndarray            # rows aligned to `sessions`
    kmeans: object                  # initial model (.cluster_centers_, .n_clusters, .predict)
    cluster_labels: dict | None     # {cluster_id: label} shown to the semantic channel
    gt: pd.DataFrame                # actionable ground truth (no NO_ACTION rows)
    gt_full: pd.DataFrame           # incl. NO_ACTION controls (for the restraint metric)
    create_pop_mask: np.ndarray | None  # True for the injected emergent (CREATE) population


def load_initial_model(dataset: str, data_root: Path | None = None) -> dict:
    return joblib.load(processed_dir(dataset, data_root) / "initial_clusters.joblib")


def load_seed(dataset: str, seed: int, data_root: Path | None = None) -> SeedData:
    """Load everything one (dataset, seed) experiment needs."""
    dp = processed_dir(dataset, data_root)
    di = injected_dir(dataset, seed, data_root)
    art = load_initial_model(dataset, data_root)

    if dataset == "news":
        sessions = pd.read_parquet(di / "articles_injected.parquet")
    else:
        sessions = pd.read_parquet(dp / "sessions.parquet")
    features = np.load(di / "features_injected.npy")
    gt_full = pd.read_csv(di / "ground_truth.csv")
    gt = gt_full[gt_full["action"] != "NO_ACTION"]

    if dataset == "news":
        # News CREATE population = the held-out MONEY category (articles carry real labels).
        create_pop_mask = (sessions["category"] == "MONEY").values
    else:
        mp = di / "create_pop_mask.npy"
        create_pop_mask = np.load(mp) if mp.exists() else None

    return SeedData(sessions, features, art["kmeans"], art.get("cluster_labels"),
                    gt, gt_full, create_pop_mask)
