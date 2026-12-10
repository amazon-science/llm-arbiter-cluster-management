"""
Label richness (the keystone dataset statistic read by the channel policy):

    richness = 1 - mean pairwise cosine similarity of the initial cluster-label embeddings

using the same MiniLM sentence encoder as the features. Higher = labels are more distinct, so
the semantic channel carries more information.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from .. import config as cf


def label_richness(labels: list[str], model_name: str = cf.EMBEDDING_MODEL) -> float:
    emb = SentenceTransformer(model_name, revision=cf.embedding_revision(model_name)).encode(
        list(labels), normalize_embeddings=True)
    sim = cosine_similarity(emb)
    off_diag = sim[np.triu_indices(len(labels), k=1)]
    return float(1.0 - off_diag.mean())
