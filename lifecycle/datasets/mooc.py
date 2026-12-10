"""
Data preparation for LLM-guided cluster lifecycle research.

Converts raw MOOC action data into:
1. User sessions (sequences of target actions)
2. Session journey strings (for embedding)
3. Composite feature vectors (embedding + numerical)
4. Temporal windows for incremental evaluation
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

DATASET = "mooc"
SESSION_GAP_SEC = 1800  # 30 min inactivity → new session
MIN_SESSION_LENGTH = 3  # Minimum actions per session
FORCED_K = 10  # Enough clusters for multiple events while keeping each statistically robust
NUM_WINDOWS = cf.NUM_WINDOWS
EMBEDDING_MODEL = cf.EMBEDDING_MODEL

def load_raw_data(raw_dir: Path) -> pd.DataFrame:
    """Load and merge raw MOOC data files."""
    actions = pd.read_csv((raw_dir / "act-mooc") / "mooc_actions.tsv", sep="\t")
    features = pd.read_csv((raw_dir / "act-mooc") / "mooc_action_features.tsv", sep="\t")
    labels = pd.read_csv((raw_dir / "act-mooc") / "mooc_action_labels.tsv", sep="\t")

    df = actions.merge(features, on="ACTIONID").merge(labels, on="ACTIONID")
    logger.info(f"Raw data loaded | actions={len(df):,} | users={df['USERID'].nunique()} | targets={df['TARGETID'].nunique()}")
    return df


def build_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Split user action sequences into sessions based on inactivity gap."""
    df = df.sort_values(["USERID", "TIMESTAMP"]).reset_index(drop=True)

    # Compute time gap between consecutive actions per user
    df["time_gap"] = df.groupby("USERID")["TIMESTAMP"].diff().fillna(0)
    df["new_session"] = (df["time_gap"] > SESSION_GAP_SEC).astype(int)
    df["session_id"] = df.groupby("USERID")["new_session"].cumsum()
    df["session_key"] = df["USERID"].astype(str) + "_" + df["session_id"].astype(str)

    # Build session-level aggregations
    sessions = df.groupby("session_key").agg(
        user_id=("USERID", "first"),
        start_time=("TIMESTAMP", "min"),
        end_time=("TIMESTAMP", "max"),
        actions=("TARGETID", list),
        num_actions=("TARGETID", "size"),
        unique_actions=("TARGETID", "nunique"),
        duration=("TIMESTAMP", lambda x: x.max() - x.min()),
        has_dropout=("LABEL", "max"),
    ).reset_index()

    # Filter short sessions
    sessions = sessions[sessions["num_actions"] >= MIN_SESSION_LENGTH].reset_index(drop=True)
    logger.info(f"Sessions built | total={len(sessions):,} | min_length={MIN_SESSION_LENGTH} | users={sessions['user_id'].nunique()}")
    return sessions


def create_journey_strings(sessions: pd.DataFrame) -> pd.DataFrame:
    """Convert action sequences to journey strings for embedding."""
    # Create readable target labels (Target_0, Target_1, etc.)
    # Target IDs are anonymized in the public data, so they are used as-is.
    sessions["journey_string"] = sessions["actions"].apply(
        lambda acts: " then ".join(f"Activity_{a}" for a in acts)
    )
    sessions["journey_display"] = sessions["actions"].apply(
        lambda acts: " -> ".join(f"A{a}" for a in acts)
    )
    return sessions


def assign_temporal_windows(sessions: pd.DataFrame, num_windows: int = NUM_WINDOWS) -> pd.DataFrame:
    """Divide sessions into temporal windows based on start_time."""
    min_t, max_t = sessions["start_time"].min(), sessions["start_time"].max()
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
    """Combine embeddings (weight 0.8) with standardized numerical features (weight 0.2)."""
    numerical_cols = ["num_actions", "unique_actions", "duration"]
    scaler = StandardScaler()
    numerical_scaled = scaler.fit_transform(sessions[numerical_cols].values)

    # Fixed weights: embeddings 0.8, numerical 0.2
    composite = np.hstack([
        embeddings * 0.8,
        numerical_scaled * 0.2,
    ])
    logger.info(f"Composite features | shape={composite.shape}")
    return composite


def build_initial_clusters(sessions: pd.DataFrame, features: np.ndarray) -> tuple:
    """Cluster window 0 data with forced K for realistic scale."""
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
        # Sample up to 10 representative journeys
        samples = cluster_data["journey_display"].head(10).tolist()
        avg_actions = cluster_data["num_actions"].mean()
        avg_unique = cluster_data["unique_actions"].mean()
        avg_duration = cluster_data["duration"].mean()

        prompt = (
            "You are analyzing user session patterns on a learning platform. "
            "Below are example session action sequences from one behavioral cluster.\n\n"
            f"Cluster stats: avg {avg_actions:.0f} actions, {avg_unique:.0f} unique activities, "
            f"{avg_duration:.0f}s duration\n\n"
            f"Sample sessions:\n" + "\n".join(f"- {s}" for s in samples) + "\n\n"
            "Give a short description (max 8 words) of what these users are doing. "
            "Return ONLY the description, nothing else."
        )
        response = client.invoke(prompt)
        label = response.strip().strip('"').strip("'")
        cluster_labels[c] = label
        logger.info(f"  Cluster {c}: \"{label}\"")

    logger.info(f"Cluster labels generated | calls={client.stats['calls']}")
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

    sessions.to_parquet(out_dir / "sessions.parquet", index=False)
    np.save(out_dir / "embeddings.npy", embeddings)
    np.save(out_dir / "features.npy", features)
    joblib.dump({"kmeans": kmeans, "initial_labels": kmeans.predict(features[(sessions["window"] == 0).values]),
                 "cluster_labels": cluster_labels}, out_dir / "initial_clusters.joblib")
    logger.info(f"Saved to {out_dir}: {len(sessions):,} sessions, {NUM_WINDOWS} windows, "
                f"K={kmeans.n_clusters}")
