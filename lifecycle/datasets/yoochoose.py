"""
Data preparation for Yoochoose (RecSys Challenge 2015) — e-commerce click sessions.

Converts raw click data into the same format as MOOC:
1. Sessions (already defined by session_id in raw data)
2. Journey strings (item click sequences)
3. Composite feature vectors (embedding + numerical)
4. Temporal windows for incremental evaluation

Format: session_id, timestamp, item_id, category
"""

import logging
from pathlib import Path

import joblib

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .. import config as cf
from . import initial_model

logger = logging.getLogger(__name__)

DATASET = "yoochoose"
MIN_SESSION_LENGTH = 3
FORCED_K = 10
TARGET_SESSIONS = 35000  # Sample to similar scale as MOOC (33,591)
NUM_WINDOWS = cf.NUM_WINDOWS
EMBEDDING_MODEL = cf.EMBEDDING_MODEL

def load_raw_data(raw_dir: Path) -> pd.DataFrame:
    """Load Yoochoose clicks data."""
    df = pd.read_csv(
        (raw_dir) / "yoochoose-clicks.dat",
        header=None,
        names=["session_id", "timestamp", "item_id", "category"],
        parse_dates=["timestamp"],
    )
    logger.info(f"Raw data loaded | clicks={len(df):,} | sessions={df['session_id'].nunique():,} | items={df['item_id'].nunique():,}")
    return df


def build_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate clicks into session-level records."""
    # Session-level aggregation
    sessions = df.groupby("session_id").agg(
        start_time=("timestamp", "min"),
        end_time=("timestamp", "max"),
        items=("item_id", list),
        categories=("category", list),
        num_actions=("item_id", "size"),
        unique_actions=("item_id", "nunique"),
        unique_categories=("category", "nunique"),
    ).reset_index()

    sessions["duration"] = (sessions["end_time"] - sessions["start_time"]).dt.total_seconds()

    # Filter short sessions
    sessions = sessions[sessions["num_actions"] >= MIN_SESSION_LENGTH].reset_index(drop=True)
    logger.info(f"Sessions built | total={len(sessions):,} | min_length={MIN_SESSION_LENGTH}")

    # Sample to target size (stratified by time to preserve temporal distribution)
    if len(sessions) > TARGET_SESSIONS:
        sessions = sessions.sort_values("start_time").reset_index(drop=True)
        # Take evenly spaced samples across time
        step = len(sessions) / TARGET_SESSIONS
        indices = [int(i * step) for i in range(TARGET_SESSIONS)]
        sessions = sessions.iloc[indices].reset_index(drop=True)
        logger.info(f"Sampled to {len(sessions):,} sessions (target={TARGET_SESSIONS:,})")

    return sessions


def create_journey_strings(sessions: pd.DataFrame) -> pd.DataFrame:
    """Convert item sequences to journey strings for embedding."""
    # Use category + item patterns for richer semantics
    sessions["journey_string"] = sessions.apply(
        lambda row: " then ".join(
            f"Category_{c}_Item_{i}" for c, i in zip(row["categories"][:15], row["items"][:15])
        ),
        axis=1,
    )
    sessions["journey_display"] = sessions["items"].apply(
        lambda items: " -> ".join(str(i) for i in items[:10])
    )
    return sessions


def assign_temporal_windows(sessions: pd.DataFrame, num_windows: int = NUM_WINDOWS) -> pd.DataFrame:
    """Divide sessions into temporal windows based on start_time."""
    min_t = sessions["start_time"].min()
    max_t = sessions["start_time"].max()
    window_size = (max_t - min_t) / num_windows

    sessions["window"] = ((sessions["start_time"] - min_t) / window_size).astype(int).clip(upper=num_windows - 1)

    for w in range(num_windows):
        count = (sessions["window"] == w).sum()
        logger.info(f"  Window {w:2d}: {count:,} sessions")

    return sessions


def generate_embeddings(sessions: pd.DataFrame, model_name: str = EMBEDDING_MODEL) -> np.ndarray:
    """Generate sentence embeddings for journey strings."""
    model = SentenceTransformer(model_name, revision=cf.embedding_revision(model_name))
    logger.info(f"Generating embeddings | model={model_name} | sessions={len(sessions):,}")
    embeddings = model.encode(sessions["journey_string"].tolist(), show_progress_bar=True, batch_size=256)
    logger.info(f"Embeddings generated | shape={embeddings.shape}")
    return embeddings


def build_composite_features(sessions: pd.DataFrame, embeddings: np.ndarray) -> np.ndarray:
    """Combine embeddings with numerical features (matching MOOC weighting)."""
    numerical_cols = ["num_actions", "unique_actions", "duration"]
    scaler = StandardScaler()
    numerical_scaled = scaler.fit_transform(sessions[numerical_cols].values)

    composite = np.hstack([
        embeddings * 0.8,
        numerical_scaled * 0.2,
    ])
    logger.info(f"Composite features | shape={composite.shape}")
    return composite


def build_initial_clusters(sessions: pd.DataFrame, features: np.ndarray) -> tuple:
    """Cluster window 0 data with forced K."""
    window_0_mask = sessions["window"] == 0
    w0_features = features[window_0_mask]

    kmeans = KMeans(n_clusters=FORCED_K, random_state=42, n_init=10)
    labels = kmeans.fit_predict(w0_features)

    sil = silhouette_score(w0_features, labels)
    logger.info(f"Initial clustering | k={FORCED_K} | silhouette={sil:.4f} | sessions={w0_features.shape[0]}")
    return kmeans, labels


def generate_cluster_labels(sessions: pd.DataFrame, kmeans, initial_labels,
                            backend: str = cf.ARBITER_BACKEND) -> dict:
    """Generate short behavioral descriptions for each cluster using LLM."""
    from ..llm_client import label_client

    window_0_mask = sessions["window"] == 0
    w0_sessions = sessions[window_0_mask].reset_index(drop=True)
    w0_sessions["cluster"] = initial_labels

    client = label_client(backend)
    cluster_labels = {}

    for c in range(kmeans.n_clusters):
        cluster_data = w0_sessions[w0_sessions["cluster"] == c]
        samples = cluster_data["journey_display"].head(10).tolist()
        avg_actions = cluster_data["num_actions"].mean()
        avg_unique = cluster_data["unique_actions"].mean()
        avg_duration = cluster_data["duration"].mean()
        avg_categories = cluster_data["unique_categories"].mean()

        prompt = (
            "You are analyzing e-commerce shopping session patterns. "
            "Below are example click sequences (item IDs) from one behavioral cluster.\n\n"
            f"Cluster stats: avg {avg_actions:.0f} clicks, {avg_unique:.0f} unique items, "
            f"{avg_categories:.0f} categories, {avg_duration:.0f}s duration\n\n"
            f"Sample sessions:\n" + "\n".join(f"- {s}" for s in samples) + "\n\n"
            "Give a short description (max 8 words) of this shopping behavior. "
            "Return ONLY the description, nothing else."
        )
        response = client.invoke(prompt)
        label = response.strip().strip('"').strip("'")
        cluster_labels[c] = label
        logger.info(f"  Cluster {c}: \"{label}\"")

    return cluster_labels


def prepare(raw_dir: Path, out_dir: Path, refit: bool = False, regenerate_labels: bool = False,
            backend: str = cf.ARBITER_BACKEND) -> None:
    """Raw data -> sessions.parquet, features.npy, initial_clusters.joblib in `out_dir`.

    By default the initial model (centroids + labels) is taken from frozen/ so every run starts
    from the paper's exact initial state. `refit=True` re-fits K-means on window 0 (reproduces the
    frozen centroids to float precision on our hardware); `regenerate_labels=True` re-asks the LLM
    for labels (will NOT reproduce the paper's labels exactly).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_raw_data(raw_dir)
    sessions = build_sessions(df)
    sessions = create_journey_strings(sessions)
    sessions = assign_temporal_windows(sessions)
    embeddings = generate_embeddings(sessions)
    features = build_composite_features(sessions, embeddings)

    kmeans, cluster_labels = initial_model.resolve(
        DATASET, features, sessions, refit=refit, regenerate_labels=regenerate_labels,
        fit_fn=build_initial_clusters,
        label_fn=lambda km, lab: generate_cluster_labels(sessions, km, lab, backend=backend))

    save_cols = ["session_id", "start_time", "end_time", "num_actions",
                 "unique_actions", "duration", "window", "journey_string", "journey_display"]
    sessions[save_cols].to_parquet(out_dir / "sessions.parquet", index=False)
    np.save(out_dir / "embeddings.npy", embeddings)
    np.save(out_dir / "features.npy", features)
    joblib.dump({"kmeans": kmeans, "initial_labels": kmeans.predict(features[(sessions["window"] == 0).values]),
                 "cluster_labels": cluster_labels}, out_dir / "initial_clusters.joblib")
    logger.info(f"Saved to {out_dir}: {len(sessions):,} sessions, {NUM_WINDOWS} windows, "
                f"K={kmeans.n_clusters}")
