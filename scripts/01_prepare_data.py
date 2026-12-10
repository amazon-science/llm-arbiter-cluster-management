"""
Step 1: raw data -> seed-independent processed artifacts (sessions/articles, MiniLM features,
initial cluster model) under <DATA_ROOT>/processed/<dataset>/, and print label richness.

  python scripts/01_prepare_data.py --dataset all
  python scripts/01_prepare_data.py --dataset mooc --refit               # re-fit initial K-means
  python scripts/01_prepare_data.py --dataset mooc --regenerate-labels   # re-ask the LLM for labels

By default the initial model is the paper's frozen one (frozen/), so no LLM call is made here.
Runtime: MiniLM embedding on CPU, roughly minutes per dataset (News ~140k texts is the largest).
"""
import argparse

import _bootstrap
from lifecycle import config as cf
from lifecycle import io
from lifecycle.datasets import mooc, news, richness, yoochoose


def main(dataset, refit, regenerate_labels, backend):
    raw, out = io.raw_dir(dataset), io.processed_dir(dataset)
    if dataset == "mooc":
        mooc.prepare(raw, out, refit=refit, regenerate_labels=regenerate_labels, backend=backend)
    elif dataset == "yoochoose":
        yoochoose.prepare(raw, out, refit=refit, regenerate_labels=regenerate_labels,
                          backend=backend)
    elif dataset == "news":
        if regenerate_labels:
            print("News labels are the real category names; --regenerate-labels is ignored.")
        news.prepare(raw, out, refit=refit)
    labels = list(io.load_initial_model(dataset)["cluster_labels"].values())
    r = richness.label_richness(labels)
    print(f"[{dataset}] label richness = {r:.3f} (paper: {cf.RICHNESS[dataset]}) "
          f"-> policy mode {'llm_stats_only' if r <= cf.RICHNESS_TAU else 'llm_combined'}")


if __name__ == "__main__":
    ap = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--dataset", choices=[*cf.DATASETS, "all"], default="all")
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--regenerate-labels", action="store_true")
    ap.add_argument("--backend", choices=["bedrock", "anthropic"], default=cf.ARBITER_BACKEND)
    args = ap.parse_args()
    _bootstrap.apply_roots(args)
    for ds in (cf.DATASETS if args.dataset == "all" else [args.dataset]):
        main(ds, args.refit, args.regenerate_labels, args.backend)
