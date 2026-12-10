# Strict scorer definition

Every method is scored by one identical, strict scorer against the injected ground
truth. This document specifies the rules precisely; the implementation is
`lifecycle/evaluation.py` (`evaluate_decisions`, `evaluate_restraint`).

## Ground truth

Each seed injects 7 events across the base clustering (see `experiment_config.md`):
2 SPLIT, 2 MERGE, 2 RETIRE, 1 CREATE, each with an intended target cluster (or pair)
and an event window. The clusters that receive no event are ground-truth NO_ACTION
controls and are used by the restraint metric.

## When a decision counts as a true positive

A method's decision is a true positive only if all of the following hold:

- **Same action type** as an injected event (a SPLIT decision can only match a SPLIT
  event, and so on).
- **Same target cluster**, with one refinement for MERGE below.
- **Within a window tolerance of plus or minus two windows** of the event window.
  The tolerance reflects that injected drift accrues over several windows; the
  window-tolerance sensitivity analysis re-scores every method at plus or minus one
  and plus or minus three (`results/aggregate/window_tolerance_sensitivity.csv`).

Two actions carry extra strictness:

- **MERGE is direction-agnostic but requires the correct pair.** A MERGE is credited
  only if the decision names both clusters of the intended merged pair; naming the
  shrinking cluster while pointing at the wrong sibling does not count.
- **CREATE requires purity.** A CREATE is credited only if at least 0.5 (a majority)
  of the newly-created cluster's membership is the intended injected population. This
  prevents crediting a CREATE that merely fired near the right window while scooping
  an incoherent orphan mass.

Any decision that is not a true positive under these rules is a false positive.
An injected event with no matching decision is a false negative.

## Metrics

- **Precision** = true positives / (true positives + false positives).
- **Recall** = true positives / (true positives + false negatives). Recall is bounded
  by 7 events per seed, so a single miss costs roughly 0.14.
- **F1** = harmonic mean of precision and recall.
- **Actions** = total structural actions taken (the intervention-economy signal).
- **Restraint** = the fraction of ground-truth NO_ACTION control clusters left
  untouched across all windows, where "touched" means the cluster was the subject of
  a SPLIT, MERGE, or RETIRE, or was named as the target of a MERGE. Restraint is
  meaningful only read alongside recall, since a method that never acts scores 1.0
  trivially (hence the No-Evolution control).

## Reporting

All metrics are computed per seed and reported as the mean over 15 seeds with a 95
percent bootstrap confidence interval. Focal method-versus-baseline comparisons use a
paired (per-seed) Wilcoxon signed-rank test
(`results/aggregate/significance.csv`).
