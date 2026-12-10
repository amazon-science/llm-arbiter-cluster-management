# Experiment configuration

All values below are fixed for every run. There is no per-dataset tuning of the
arbiter or its prompt; the only quantity keyed to the dataset is the channel chosen
by the a-priori richness policy, and the baseline calibrations noted at the end.

## Datasets and per-dataset settings

| Dataset | Semantic label richness | Clusters K | Role in the study |
|---------|-------------------------|-----------|-------------------|
| YooChoose | 0.17 | 10 | low-richness anchor (labels near-meaningless) |
| MOOC | 0.50 | 10 | medium richness |
| News-Category | 0.695 | 15 | high richness |

Richness is the keystone metric: 1 minus the mean pairwise cosine similarity of the
category-label embeddings (higher means labels are more distinct). Recomputed on the final
15-cluster News label set it is 0.681 (0.695 was measured on an earlier draft of the label
set); the selected channel is the same either way.

## Common protocol

- **Windows per run:** 12.
- **Seeds:** 15, namely 42, 123, 456, 789, 1024, 2048, 3000, 4096, 5555, 7777, 8191,
  9001, 11111, 13337, 24601.
- **Embeddings:** all-MiniLM-L6-v2 sentence embeddings.

## Injected events (ground truth)

Each seed injects 7 events: 2 SPLIT, 2 MERGE, 2 RETIRE, 1 CREATE. Clusters that
receive no event are NO_ACTION controls (used by the restraint metric). On the vector
datasets a SPLIT is injected by fragmenting a cluster into two separable sub-groups; a
MERGE by making two clusters progressively indistinguishable; a RETIRE by draining a
cluster's members to zero; a CREATE by ramping in a new coherent group as residual
mass. On News the SPLIT is a within-category semantic split (a category divides along
its own two-way internal axis), which is visible to the semantic channel but not to
the purely statistical one.

## Richness-conditioned channel policy

A single rule fixes the reported channel a priori from the dataset's label richness:

- use **stats-only** when richness is at most 0.6,
- use **combined** otherwise.

The boundary 0.6 is a practical default; any value strictly between 0.50 and 0.681
selects the same channels for these three datasets.

## Operational constants (outside the decision layer)

The decision layer is threshold-free. Two benign operational constants shape what the
arbiter sees and how an approved action is executed, not which action is chosen:

- residual surfacing uses a scale-free cut of mean plus 1.5 standard deviations of
  distance-to-nearest-centroid,
- CREATE execution selects orphans by a distance percentile.

## Baselines and their calibrations

- **No-Evolution** and **Full-Retrain**: no thresholds.
- **Statistical Triggers:** split Z-score threshold 2.0; merge cosine-similarity
  threshold 0.92; CREATE orphan-fraction 0.10.
- **Smart Triggers (tuned):** SPLIT when the cohesion Z-score is at least 2.0 and the
  3-window trend is worsening (the k=2 split-improvement ratio is not part of this
  rule); a hard split guard blocks a SPLIT when the k=2 ratio exceeds 0.85; at most 3 actions
  per window. These thresholds are calibrated on MOOC and deliberately not re-tuned
  per dataset, to test transfer.
- **MONIC (refit-and-track steelman):** re-clusters each window and aligns to the
  previous window by centroid cosine; a cluster with no match above a survival
  threshold is retired, and new unmatched clusters are created. The survival
  threshold is calibrated per dataset: 0.80 for News, 0.86 for MOOC, 0.97 for
  YooChoose. That MONIC needs a per-dataset threshold while the arbiter uses one
  prompt is itself part of the transfer argument.

All of these values live in `lifecycle/config.py` (MONIC thresholds in `MONIC_TAU`) and in the
baseline modules under `lifecycle/baselines/`.
