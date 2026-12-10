# Cluster-report schema

Each window, the arbiter is shown one report describing the entire current cluster
population. The report is threshold-free (it carries no decision cutoffs), lists
every active cluster (no pre-filtering), and imposes no cap on how many actions may
be taken. The three channel variants differ only in which of the fields below are
present.

## 1. Window header

- Number of active clusters this window.
- Number of sessions that arrived this window.

## 2. Population-spread summary

Scale-setting context so "high" or "low" is judged relative to this window's
population, not an absolute threshold:

- Cohesion Z-score across clusters: minimum, median, maximum.
- Members per cluster: minimum, median, maximum.
- Nearest-neighbor cluster similarity: minimum, median, maximum.

## 3. Residual-sessions section (the CREATE candidate)

- Count of sessions beyond a scale-free residual cut (mean plus 1.5 standard
  deviations of distance-to-nearest-centroid), and that count as a fraction of the
  window.
- Residual group internal spread, and its ratio to the average within-cluster
  spread (a lower ratio means the residuals form one tight group rather than
  scattered noise).
- Representative residual session texts (News only).

## 4. Per active cluster

For every active cluster, in the same fixed order:

- Cluster id and its behavioral label.
- Members this window.
- Cohesion history (the last few windows).
- Cohesion Z-score, relative to the cluster's own history.
- Nearest other cluster and the cosine similarity to it.
- Split-improvement ratio: the mean cohesion of a k=2 sub-clustering divided by the
  parent cohesion (a lower value indicates more internal sub-structure).
- Distance-to-centroid, mean and standard deviation.
- Representative member session texts (News only).

## Channel variants

- **stats-only**: the numeric fields only (sections 1, 2, 3 without texts, and the numeric
  per-cluster fields). No labels or member texts.
- **semantics-only**: sections 1 and 3, and per cluster its label and members this window,
  plus member and residual texts where the dataset has them. Section 2 and the per-cluster
  health statistics (cohesion history, Z-score, nearest cluster, split ratio,
  distance-to-centroid) are not shown.
- **combined**: both the numeric and the semantic fields.

Member and residual texts are available only on News, where each item is a news article
(its headline followed by its short description). On MOOC and YooChoose the semantic channel is the cluster labels alone, so the
"Representative ... texts" lines are absent there in every mode.

The channel used on a dataset is fixed a priori by the richness policy (see
`experiment_config.md`); there is no per-dataset tuning of the report or the prompt.
