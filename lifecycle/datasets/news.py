"""
Data preparation for the News-Category (HuffPost) dataset — the rich-label public benchmark.

- Each article = headline + ". " + short_description (text) + category (label) + date.
- Cluster FEATURES = MiniLM embedding of that text (L2-normalized), 384d. Unlike MOOC/YooChoose
  there is no behavioral numeric block, so we use pure normalized embeddings.
- Cluster identity = the REAL category label (per the design in news_injection.NewsDriftConfig),
  so the semantic channel (category name) is genuinely informative.
- Initial "kmeans" = a KMeans object whose centroids are per-category mean embeddings over the
  filtered corpus (for the two within-category SPLIT parents: the mean of their k=2 sub-half A).
  A real KMeans is fitted, then its cluster_centers_ are overwritten, so downstream code
  (.predict / .cluster_centers_ / .n_clusters) works unchanged.

Per-seed injection (which articles land in which window) is done by news_injection.py; this
module only produces the shared, seed-independent artifacts.

Input: News_Category_Dataset_v3.json (JSON-lines; keys category, headline, short_description,
date, link, authors). Source: Misra (2022), News Category Dataset, Kaggle
`rmisra/news-category-dataset`, CC BY 4.0.
"""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

from .. import config as cf
from .news_injection import NewsDriftConfig, category_k2_halves

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = cf.EMBEDDING_MODEL
# NUM_WINDOWS is derived from NewsDriftConfig().num_windows so prep and injection cannot drift
# apart — mismatches leave empty tail windows and silently corrupt the run.
NUM_WINDOWS = NewsDriftConfig().num_windows
MIN_TEXT_LEN = 10         # drop near-empty articles
RAW_FILENAME = "News_Category_Dataset_v3.json"


def load_raw(input_path: Path) -> pd.DataFrame:
    """Load the JSON-lines News-Category dump into a DataFrame."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"News-Category JSON not found at {input_path}. Download it with "
            f"scripts/00_download_data.py (Kaggle rmisra/news-category-dataset)."
        )
    df = pd.read_json(input_path, lines=True)
    df["date"] = pd.to_datetime(df["date"])
    df["headline"] = df["headline"].fillna("").astype(str)
    df["short_description"] = df["short_description"].fillna("").astype(str)
    df["text"] = (df["headline"].str.strip() + ". " + df["short_description"].str.strip()).str.strip()
    df = df[df["text"].str.len() >= MIN_TEXT_LEN].reset_index(drop=True)
    logger.info(f"Raw loaded | articles={len(df):,} | categories={df['category'].nunique()} "
                f"| dates {df['date'].min().date()}..{df['date'].max().date()}")
    return df


def report_category_volumes(df: pd.DataFrame, config: NewsDriftConfig) -> pd.DataFrame:
    """Validate that every category the event design references exists with enough volume."""
    counts = df["category"].value_counts()
    logger.info("Category volumes for the event design:")
    rows = []
    for role, cats in config.role_to_categories().items():
        for cat in cats:
            n = int(counts.get(cat, 0))
            status = "OK" if n >= config.min_category_volume else "⚠️ LOW/MISSING"
            logger.info(f"  [{role:8s}] {cat:22s} n={n:>7,}  {status}")
            rows.append({"role": role, "category": cat, "n": n, "status": status})
    missing = [r for r in rows if r["status"] != "OK"]
    if missing:
        logger.warning(f"{len(missing)} categories are LOW/MISSING — edit NewsDriftConfig "
                       f"category choices before running the experiment. Available top-40:")
        logger.warning("  " + ", ".join(f"{c}({n})" for c, n in counts.head(40).items()))
    return pd.DataFrame(rows)


def assign_temporal_windows(df: pd.DataFrame, num_windows: int = NUM_WINDOWS) -> pd.DataFrame:
    """Bucket articles into equal-width temporal windows by real date (native drift axis)."""
    min_t, max_t = df["date"].min(), df["date"].max()
    span = (max_t - min_t) / num_windows
    df["window"] = ((df["date"] - min_t) / span).astype(int).clip(upper=num_windows - 1)
    return df


def embed_texts(texts: list[str], model_name: str = EMBEDDING_MODEL) -> np.ndarray:
    """MiniLM embeddings, L2-normalized (so cohesion/similarity math is well-scaled)."""
    model = SentenceTransformer(model_name, revision=cf.embedding_revision(model_name))
    logger.info(f"Embedding {len(texts):,} article texts | model={model_name}")
    emb = model.encode(texts, show_progress_bar=True, batch_size=256, normalize_embeddings=True)
    return emb.astype(np.float32)


def build_initial_model(df: pd.DataFrame, embeddings: np.ndarray, config: NewsDriftConfig,
                        split_halves: dict | None = None) -> tuple[KMeans, dict, dict, dict]:
    """Build a category-anchored KMeans: centroids = per-(grouped)-category mean embedding over
    ALL rows of `df` (every window, not only the earliest), except split parents, which are
    anchored on sub-half A. Returns (kmeans, cluster_labels{idx:name}, category_to_cluster{cat:idx}).

    Split-parent sub-categories are grouped under one initial centroid so the parent starts as a
    single cluster and can be split back into its two real sub-topics later.
    """
    cat_to_group = config.category_to_group()          # {raw category -> display group name}
    init_cats = config.initial_cluster_labels()        # ordered list of group display names
    group_to_idx = {name: i for i, name in enumerate(init_cats)}
    split_cats = set(config.split_categories())        # within-category split parents

    # Compute each split-parent's k=2 sub-halves ONCE here and PERSIST them (returned + saved), unless frozen halves are supplied.
    # sklearn KMeans is NOT deterministic across processes (BLAS float-summation order), so the
    # injection MUST reuse these exact halves rather than recompute — otherwise the anchor half
    # and the ramped half disagree and the split is corrupted. subA = the anchored/original half.
    # `split_halves` may be passed in (the frozen halves from the paper, frozen/news_split_halves.json).
    if split_halves is None:
        split_halves = {}
        for cat in split_cats:
            subA, subB = category_k2_halves(cat, df, embeddings)
            split_halves[cat] = {"subA": subA.tolist(), "subB": subB.tolist()}

    centroids = []
    for name in init_cats:
        if name in split_cats:
            # Within-category SPLIT parent: anchor the centroid on sub-half A (its dominant
            # "original" behavior) so cohesion degrades when sub-half B ramps in later.
            subA = np.array(split_halves[name]["subA"], dtype=int)
            centroids.append(embeddings[subA].mean(axis=0) if len(subA) else embeddings.mean(axis=0))
        else:
            raw_cats = [c for c, g in cat_to_group.items() if g == name]
            mask_all = df["category"].isin(raw_cats).values
            centroids.append(embeddings[mask_all].mean(axis=0) if mask_all.sum() else
                             embeddings.mean(axis=0))
    centroids = np.vstack(centroids).astype(np.float64)
    K = len(init_cats)

    # Fit a real KMeans (to populate sklearn internal fitted-state), then overwrite centers so
    # cluster identity is anchored to real categories. .predict/.cluster_centers_/.n_clusters work.
    km = KMeans(n_clusters=K, random_state=42, n_init=1)
    km.fit(embeddings[:max(K * 2, 1000)])
    km.cluster_centers_ = centroids
    km.n_features_in_ = centroids.shape[1]

    cluster_labels = {i: name for i, name in enumerate(init_cats)}
    category_to_cluster = {c: group_to_idx[g] for c, g in cat_to_group.items()
                           if g in group_to_idx}
    logger.info(f"Initial model | K={K} clusters (category-anchored)")
    for i, name in cluster_labels.items():
        logger.info(f"  C{i}: \"{name}\"")
    return km, cluster_labels, category_to_cluster, split_halves


def load_frozen_split_halves(n_articles: int) -> dict | None:
    """The paper's persisted k=2 sub-halves, if they index a table of the same size."""
    doc = json.loads((cf.FROZEN_DIR / "news_split_halves.json").read_text())
    if doc["n_articles_after_filter"] != n_articles:
        logger.warning(f"Frozen split halves index {doc['n_articles_after_filter']:,} articles but "
                       f"the filtered table has {n_articles:,} (different dataset version?). "
                       f"Recomputing the halves instead; results may differ from the paper.")
        return None
    return doc["split_halves"]


def prepare(raw_dir: Path, out_dir: Path, refit: bool = False) -> None:
    """Raw JSON -> articles.parquet, embeddings.npy, initial_clusters.joblib in `out_dir`.

    By default the within-category SPLIT sub-halves are the frozen ones used for the paper;
    `refit=True` recomputes them with k=2 K-means (not bit-stable across BLAS builds).
    """
    config = NewsDriftConfig()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw(raw_dir / RAW_FILENAME)
    report_category_volumes(df, config)

    # Keep only categories referenced by the event design; drop everything else.
    keep_cats = set(config.all_categories())
    df = df[df["category"].isin(keep_cats)].reset_index(drop=True)
    logger.info(f"Filtered to {len(df):,} articles across {df['category'].nunique()} design categories")

    df = assign_temporal_windows(df)
    embeddings = embed_texts(df["text"].tolist())

    halves = None if refit else load_frozen_split_halves(len(df))
    km, cluster_labels, category_to_cluster, split_halves = build_initial_model(
        df, embeddings, config, split_halves=halves)

    save_cols = ["category", "text", "headline", "date", "window"]
    df[save_cols].to_parquet(out_dir / "articles.parquet", index=False)
    np.save(out_dir / "embeddings.npy", embeddings)
    joblib.dump(
        {"kmeans": km, "cluster_labels": cluster_labels,
         "category_to_cluster": category_to_cluster,
         "split_halves": split_halves},   # injection reuses these (KMeans not cross-process stable)
        out_dir / "initial_clusters.joblib",
    )
    logger.info(f"Saved prep artifacts to {out_dir} "
                f"({len(df):,} articles, {NUM_WINDOWS} windows, K={km.n_clusters})")
