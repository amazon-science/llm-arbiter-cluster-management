"""
Step 2: inject the 7 ground-truth lifecycle events per seed (2 SPLIT, 2 MERGE, 2 RETIRE,
1 CREATE + NO_ACTION controls) -> <DATA_ROOT>/injected/<dataset>/seed_<s>/.

  python scripts/02_inject_drift.py --dataset all                 # all 15 paper seeds
  python scripts/02_inject_drift.py --dataset news --seeds 42 123

Deterministic given the seed and the processed data. No LLM calls.
"""
import argparse

import numpy as np
import pandas as pd

import _bootstrap
from lifecycle import config as cf
from lifecycle import io
from lifecycle.datasets import news_injection, vector_injection


def inject(dataset, seeds):
    if dataset == "news":
        config = news_injection.NewsDriftConfig()
        dp = io.processed_dir("news")
        df = pd.read_parquet(dp / "articles.parquet").reset_index(drop=True)
        embeddings = np.load(dp / "embeddings.npy")
        split_halves = io.load_initial_model("news").get("split_halves", {})
        for seed in seeds:
            result = news_injection.run_injection(seed, config, df, embeddings,
                                                  split_halves=split_halves)
            news_injection.save_injection(result, io.injected_dir("news", seed))
    else:
        for seed in seeds:
            result = vector_injection.run_injection(seed, io.processed_dir(dataset),
                                                    vector_injection.DriftConfig(seed=seed))
            vector_injection.save_injection(result, io.injected_dir(dataset, seed))


if __name__ == "__main__":
    ap = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--dataset", choices=[*cf.DATASETS, "all"], default="all")
    ap.add_argument("--seeds", nargs="+", type=int, default=cf.SEEDS)
    args = ap.parse_args()
    _bootstrap.apply_roots(args)
    for ds in (cf.DATASETS if args.dataset == "all" else [args.dataset]):
        inject(ds, args.seeds)
