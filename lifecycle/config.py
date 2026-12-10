"""
Single source of truth for every fixed setting of the experiment.

Nothing here is tuned per run. The only dataset-keyed quantities are (a) the data layout,
(b) the MONIC survival threshold (a property of each dataset's feature space, calibrated once;
see `MONIC_TAU`), and (c) the label richness that the a-priori channel policy reads.
"""
from __future__ import annotations

import os
from pathlib import Path

# ── Layout ───────────────────────────────────────────────────────────────────────────────────
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = PACKAGE_ROOT / "prompts"
FROZEN_DIR = PACKAGE_ROOT / "frozen"
EXPECTED_DIR = PACKAGE_ROOT / "expected_results"

# Data and results can live anywhere (they are large). Override with env vars or CLI flags.
DATA_ROOT = Path(os.environ.get("LIFECYCLE_DATA_ROOT", PACKAGE_ROOT / "data")).resolve()
RESULTS_ROOT = Path(os.environ.get("LIFECYCLE_RESULTS_ROOT", PACKAGE_ROOT / "results")).resolve()

DATASETS = ("mooc", "news", "yoochoose")

# ── Protocol ─────────────────────────────────────────────────────────────────────────────────
SEEDS = [42, 123, 456, 789, 1024, 2048, 3000, 4096, 5555, 7777, 8191, 9001, 11111, 13337, 24601]
NUM_WINDOWS = 12
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# Pinned Hugging Face revision of sentence-transformers/all-MiniLM-L6-v2 (the revision current when
# the paper's runs were made; it has the same weight, tokenizer and config files as c9745ed1). The
# first run downloads it, so step 01 needs network access once.
EMBEDDING_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def embedding_revision(model_name: str) -> str | None:
    """The pinned revision for the default encoder; None (latest) for any other model name."""
    return EMBEDDING_MODEL_REVISION if model_name == EMBEDDING_MODEL else None

BASELINE_METHODS = ["no_evolution", "full_retrain", "statistical_triggers", "smart_triggers",
                    "monic_refit"]
LLM_METHODS = ["llm_stats_only", "llm_semantics_only", "llm_combined"]
ALL_METHODS = BASELINE_METHODS + LLM_METHODS

# ── Arbiter LLM ──────────────────────────────────────────────────────────────────────────────
# The paper's arbiter is Claude Opus 4.8, called through Amazon Bedrock's Converse API with no
# inferenceConfig (Opus 4.x rejects `temperature`), one call per window.
ARBITER_BACKEND = "bedrock"                         # "bedrock" | "anthropic"
ARBITER_MODEL_BEDROCK = "us.anthropic.claude-opus-4-8"
ARBITER_MODEL_ANTHROPIC = "claude-opus-4-8"
BEDROCK_REGION = os.environ.get("AWS_REGION", "us-east-1")
LLM_READ_TIMEOUT_SEC = 600
JSON_PARSE_RETRIES = 2

# Cluster-label generation (data prep, MOOC + YooChoose only). The paper's labels were generated
# once with Claude Sonnet 4 at temperature 0.1 and are frozen in frozen/<dataset>_initial_model.json.
# Regenerating them is optional and will not reproduce the paper's labels exactly.
LABEL_MODEL_BEDROCK = "us.anthropic.claude-sonnet-4-20250514-v1:0"
LABEL_MODEL_ANTHROPIC = "claude-sonnet-4-20250514"
LABEL_TEMPERATURE = 0.1
LABEL_MAX_TOKENS = 4096

# ── Arbiter operational constants (outside the decision layer) ───────────────────────────────
ARBITER_WARMUP_WINDOWS = 2        # windows 0..1 only accumulate history; no arbiter call
ORPHAN_STD_MULTIPLIER = 1.5       # residual surfacing: dist-to-nearest-centroid > mean + k*std
MEMBER_TEXT_SAMPLE_N = 6          # representative member texts per cluster (semantic channel)
ORPHAN_TEXT_SAMPLE_N = 6          # representative residual texts
CREATE_ORPHAN_PERCENTILE = 85     # CREATE execution: take window points beyond this distance pctile

# ── Evaluation ───────────────────────────────────────────────────────────────────────────────
WINDOW_TOLERANCE = 2              # a decision matches GT within +/- this many windows
CREATE_MIN_PURITY = 0.5           # strict CREATE: majority of the new cluster is the emergent pop.

# ── Baseline calibrations ────────────────────────────────────────────────────────────────────
# MONIC survival threshold (centroid cosine). Calibrated per dataset from the gap between stable
# cross-window self-similarity and distinct-cluster similarity in that dataset's feature space.
MONIC_TAU = {"news": 0.80, "mooc": 0.86, "yoochoose": 0.97}

# ── Per-dataset facts used by the channel policy and the figures ─────────────────────────────
# Label richness = 1 - mean pairwise cosine of the initial cluster-label embeddings (MiniLM).
# These are the values the paper reports and the channel policy uses; they are fixed here, not
# read back from step 01. `scripts/01_prepare_data.py` recomputes and logs richness for comparison:
# YooChoose and MOOC reproduce, News recomputes to 0.681 (0.695 was measured on an earlier draft of
# the News label set; the policy picks the same mode either way, see README).
RICHNESS = {"yoochoose": 0.17, "mooc": 0.50, "news": 0.695}
RICHNESS_TAU = 0.6                # policy: stats_only if richness <= tau, else combined


def policy_mode(dataset: str) -> str:
    """The a-priori richness-conditioned channel policy (fixed before seeing any results)."""
    return "llm_stats_only" if RICHNESS[dataset] <= RICHNESS_TAU else "llm_combined"


# Which column (if any) supplies representative member texts to the semantic channel.
MEMBER_TEXT_COLUMN = {"mooc": None, "yoochoose": None, "news": "text"}
