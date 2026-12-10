# LLM-Guided Cluster Lifecycle Management

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

**License:** this project is released under the Creative Commons Attribution-NonCommercial 4.0
International License (CC BY-NC 4.0). You may use, share and adapt it for non-commercial
purposes, with attribution. See [LICENSE](LICENSE) and the [License](#license) section below.

This code is being released solely for academic and scientific reproducibility purposes, in support of the methods and findings described in the associated publication. Pull requests are not being accepted in order to maintain the code exactly as it was used in the paper.

Replication package for the paper *LLM-Guided Cluster Lifecycle Management: Deciding When and How
to Evolve Behavioral Clusters*.

Behavioral clusters drift. Segments split, merge, fade out, or new ones emerge, and the usual fixes
either re-fit everything (and lose cluster identity) or fire on hand-tuned thresholds. This work
uses a large language model as an *arbiter*: each time window it reads a threshold-free report of
the whole cluster population (health statistics, labels and representative members) and decides,
per cluster, whether to SPLIT, MERGE, RETIRE, CREATE or take NO_ACTION. The decisions are then
executed deterministically, so cluster identities stay stable between changes.

This repository holds the code, prompts, frozen inputs and instructions behind the public-dataset
results in the paper: the main results table, the focal significance tests, the per-action
breakdowns, the richness spectrum, the supplementary figures and window-tolerance analysis, and the
robustness studies (label-causality ablation, same-numeric-feature learned arbiter, oracle-tuned
trigger upper bounds, signal parity). Data preparation, drift injection and the five baselines
reproduce exactly with no LLM calls. The arbiter's decisions from the paper's main experiment
ship in `expected_results/decision_logs/` (all 135 runs, with the LLM's reasoning for each
decision), so the paper's LLM tables can be regenerated exactly without any LLM calls (see
[Quick start](#quick-start)). New LLM runs cost about 1,350 calls for the main grid, about 1,200
for the label ablation and about 600 for signal parity. A hosted model can change individual
decisions, so new runs are compared by mean and confidence interval, not exactly (see
[below](#what-to-expect-from-the-llm-runs)). The paper's per-seed metrics, aggregate tables and
robustness summaries are also in `expected_results/`, and `scripts/07_compare_to_paper.py`
compares your results against them.

The three datasets are public: **MOOC** (SNAP), **News-Category** (Misra 2022) and **YooChoose**
(RecSys 2015). No raw data is redistributed here. `scripts/00_download_data.py` downloads MOOC
and News. For YooChoose you obtain the original `yoochoose-data.7z` from the RecSys Challenge 2015
release (or a mirror) and pass it with `--yoochoose-archive`. The script then verifies the MD5
checksums of all three.

> Running this with an AI coding agent? Point it at [`AGENT_RUNBOOK.md`](AGENT_RUNBOOK.md). It is
> a step-by-step procedure with explicit checks and stop conditions.

## What the experiment does

Each dataset is a stream of sessions (or articles) split into 12 time windows. An initial K-means
model is fit on window 0. For each of 15 seeds we inject 7 ground-truth lifecycle events
(2 SPLIT, 2 MERGE, 2 RETIRE, 1 CREATE). Clusters with no event are NO_ACTION controls. Each
method then processes the windows in order and decides when and how to change the cluster
structure:

| Method | Kind | What it does |
|---|---|---|
| `no_evolution` | control | assign to nearest centroid, never change structure |
| `full_retrain` | control | re-fit K-means on all data each window (no decisions) |
| `statistical_triggers` | baseline | fixed thresholds on cohesion Z, centroid similarity, orphan fraction |
| `smart_triggers` | baseline | hand-tuned (on MOOC) multi-signal triggers, not re-tuned per dataset |
| `monic_refit` | baseline | MONIC-style refit-and-track (survival threshold calibrated per dataset) |
| `llm_stats_only` | LLM arbiter | the report shows statistical health signals only |
| `llm_semantics_only` | LLM arbiter | the report shows cluster labels (and, on News only, representative member texts), member counts and the residual section, but no per-cluster health statistics |
| `llm_combined` | LLM arbiter | both channels |

The LLM arbiter (Claude Opus 4.8, no sampling parameters, one call per window after a two-window
warm-up) reads a threshold-free report of the **whole** cluster population each window and returns
a JSON decision per cluster. Approved actions are executed deterministically. Decisions are scored
by a strict scorer (`docs/scorer_spec.md`): same action, same target within ±2 windows,
direction-agnostic MERGE that must name both clusters, and CREATE credited only if most of the new
cluster is the injected emergent population. **Restraint** is the fraction of control clusters
never touched. The reported LLM mode is fixed in advance by a richness policy: stats-only if label
richness ≤ 0.6, combined otherwise.

## Layout

```
lifecycle/                  the library
  config.py                 every fixed setting: seeds, model ids, constants, MONIC tau, richness
  io.py                     on-disk layout + per-seed loading
  cluster_state.py          ClusterRegistry: assignment, cohesion, split/merge/retire/create
  arbiter.py                the LLM arbiter: report builder + decision execution
  llm_client.py             Bedrock Converse / Anthropic API client
  evaluation.py             strict scorer, restraint metric, descriptive quality
  runner.py                 run + score (dataset, seed, method); resumable checkpoints
  baselines/                no_evolution, full_retrain, statistical_triggers, smart_triggers, monic_refit
  datasets/                 mooc / yoochoose / news preparation, vector + news drift injection,
                            frozen initial model, label richness
prompts/                    the three arbiter prompt templates exactly as the runs used them
                            (the paper appendix shows a condensed version)
frozen/                     paper inputs that are not exactly re-derivable (see below) + raw-data MD5s
docs/                       scorer spec, report schema, experiment configuration
expected_results/           the paper's per-seed metrics, aggregate tables, robustness
                            summaries and LLM decision logs (decision_logs/), for comparison
scripts/                    00..07 pipeline steps, robustness/, utilities
tests/                      scorer unit tests
```

## Quick start

```bash
pip install -r requirements.txt                 # Python 3.12

python scripts/00_download_data.py --yoochoose-archive /path/to/yoochoose-data.7z
python scripts/01_prepare_data.py --dataset all          # ~15-20 min CPU, no LLM
python scripts/02_inject_drift.py --dataset all          # 15 seeds, ~4 GB on disk, no LLM
python scripts/03_run_experiment.py --dataset all --skip-llm   # baselines (~15-45 min per dataset, no LLM)
python scripts/07_compare_to_paper.py                    # baselines should be EXACT

# LLM arbiter, EITHER (a) the paper's own decisions, no LLM calls: installs the shipped logs and
# checks that each one re-scores to the paper's per-seed metrics against your step-02 ground truth
python scripts/load_paper_decision_logs.py --dataset all
# OR (b) new runs: 1,350 Claude Opus 4.8 calls for the full grid. Resumable; re-run to continue.
export AWS_PROFILE=<profile with Bedrock access to us.anthropic.claude-opus-4-8>   # or:
#   --backend anthropic   with ANTHROPIC_API_KEY set
python scripts/03_run_experiment.py --dataset all

python scripts/04_analyze.py              # tables -> results/analysis/
python scripts/05_window_tolerance.py     # supplementary tolerance table
python scripts/06_make_figures.py         # figures -> results/figures/
python scripts/07_compare_to_paper.py     # your numbers vs the paper's
```

Data and results default to `./data` and `./results`. Override them with `--data-root` /
`--results-root` on any script, or with the `LIFECYCLE_DATA_ROOT` / `LIFECYCLE_RESULTS_ROOT`
environment variables.

Step 01 uses the sentence encoder `all-MiniLM-L6-v2` at a pinned revision (`lifecycle/config.py`).
The first run downloads it from the Hugging Face Hub, so step 01 needs network access once.

Robustness studies (supplement), each after the main experiment:

```bash
python scripts/robustness/oracle_triggers.py               # offline
python scripts/robustness/oracle_smart_triggers.py         # offline, parallel
python scripts/robustness/oracle_smart_triggers_heldout.py # offline, parallel
python scripts/robustness/same_feature_arbiter.py          # offline
python scripts/robustness/label_ablation.py                # LLM: 120 runs, ~1,200 calls
python scripts/robustness/signal_parity.py                 # LLM: 60 runs, ~600 calls
```

The paper's values for these studies are in `expected_results/robustness/`. Re-run
`07_compare_to_paper.py` afterwards to compare them.

## Frozen inputs

Three inputs are frozen in `frozen/` so a replication starts from exactly the paper's state:

* `mooc_initial_model.json`, `yoochoose_initial_model.json`: the window-0 K-means centroids and
  the cluster labels. The labels were generated once by an LLM (Claude Sonnet 4, temperature 0.1)
  from ten window-0 member journeys per cluster, so they cannot be regenerated exactly. On our
  hardware a K-means re-fit reproduces the centroids to about 1e-16 (`--refit` checks this).
  `--regenerate-labels` re-asks the LLM, which will give different wording.
* `news_split_halves.json`: the k=2 sub-halves of the two News categories used for the
  within-category SPLIT events. These are persisted because K-means partitions are not bit-stable
  across processes and BLAS builds. News cluster labels are the real category names.

## Verification we ran before release

Starting from the checksum-verified raw files, with the pinned `requirements.txt`, Python 3.12
and x86-64 Linux:

* `00`→`02` (download, prepare, inject) reproduce, bit for bit, every input behind the paper:
  the initial models and, for all 3 datasets × 15 seeds, the injected features, ground truth,
  CREATE masks and News article tables. Without the frozen model, a K-means re-fit (`--refit`)
  reproduces the centroids to ≤ 5e-16.
* All five deterministic baselines reproduce the paper's per-seed metrics exactly
  (`07_compare_to_paper.py` status `EXACT`).
* With a stub LLM, the arbiter sends byte-identical prompts on every window and executes
  decisions identically to the code that produced the paper, for all 3 datasets × 3 modes.
* On the paper's decision logs (`expected_results/decision_logs/`, installed with
  `load_paper_decision_logs.py`), every log re-scores to the paper's per-seed metrics, and
  `04_analyze.py` and `05_window_tolerance.py` regenerate the main table, the focal significance
  tests, the per-action table, the cost table and the window-tolerance table exactly.

## What to expect from the LLM runs

The LLM is a hosted model, so per-seed decisions can shift if the provider changes the model.
Opus 4.8 without sampling parameters is near-deterministic but not bit-deterministic. A re-run of
News seed 42 `llm_combined` with this package reproduced the paper's metrics for that seed
exactly (P 0.50, R 0.14, F1 0.222, 2 actions, restraint 1.0), while one of its two decisions
(an out-of-window MERGE, a false positive either way) landed two windows earlier. That run used
about 9.6k input and 1.3k output tokens per call and took about 22 s per call. Judge an LLM
replication by:

1. **Means within the paper's 95% CI.** `07_compare_to_paper.py` reports `WITHIN_CI`/`DIFFERS`.
2. **The conclusions.** The policy-selected mode has the highest F1 on all three datasets, with
   the focal paired tests significant (MOOC `llm_stats_only` > `smart_triggers`, News
   `llm_combined` > `monic_refit`, YooChoose `llm_stats_only` > `smart_triggers`). The gain is
   mostly precision. The policy mode uses few actions and has high restraint.

Paper means (F1, 15 seeds), from `expected_results/`:

| | YooChoose | MOOC | News |
|---|---|---|---|
| `statistical_triggers` | 0.051 | 0.058 | 0.086 |
| `smart_triggers` | 0.223 | 0.272 | 0.000 |
| `monic_refit` | 0.095 | 0.077 | 0.116 |
| `llm_stats_only` | **0.336** π | **0.348** π | 0.000 |
| `llm_semantics_only` | 0.083 | 0.278 | 0.155 |
| `llm_combined` | 0.176 | 0.286 | **0.228** π |

π = the mode the richness policy selects.

## Known differences and caveats

* **News label richness.** Recomputing richness on the final 15-cluster News label set gives
  0.681. The paper reports 0.695, which was measured on an earlier draft of the label set. The
  policy picks the same mode either way (both are above 0.6), and any threshold strictly
  between 0.50 and 0.681 selects the same modes. MOOC (0.495) and YooChoose (0.17) reproduce.
* **Non-focal Wilcoxon p-values.** Current SciPy computes the exact distribution for these
  15-seed, all-positive comparisons (p = 1/2¹⁵ ≈ 3.1e-5), where the paper's run used the normal
  approximation (≈ 3e-4). The three focal p-values reported in the paper reproduce exactly.
* **Label-ablation shuffles.** The original study seeded its shuffle from Python's
  per-process-randomized `hash()`, so its exact permutations cannot be regenerated. This version
  uses a stable seed. Expect the shuffled condition to match the paper in direction, not per seed.
* **Cost.** The paper reports cost in arbiter calls because token usage was not captured.
  This package records tokens whenever the backend returns them.
* **Anthropic API backend.** Provided for convenience. The paper's runs used the same model via
  Amazon Bedrock, and parity between the two endpoints has not been measured.

The paper's wording differs from the code on four details. The code is kept exactly as it
produced the paper, so these items describe what ran:

* **Semantic channel.** The paper describes the semantic channel as labels plus representative
  member texts. Only News has member texts (the article text). MOOC and YooChoose sessions have
  none, so there the semantic channel is the cluster labels alone. Semantics-only mode also still
  shows each cluster's member count and the residual section (count, share and spread of the
  sessions no cluster fits well). It hides the per-cluster health statistics and the population
  spread line. See `docs/report_schema.md`.
* **Smart-Triggers SPLIT rule.** The paper lists a k=2 split ratio below 0.80 as part of the
  SPLIT rule. The code does not apply that test: SPLIT fires on cohesion Z ≥ 2.0 with a worsening
  3-window trend, and the only ratio check is the execution guard, which blocks a split whose k=2
  ratio exceeds 0.85. See `docs/experiment_config.md`.
* **Prompt text.** The appendix prompt is a condensed rendering. `prompts/` holds the exact
  templates the arbiter sent.
* **News initial model.** The paper says the base clustering is fit once at window 0. For News,
  where the clusters are the news categories, each initial centroid is the mean embedding of its
  category over all windows. The two split parents are anchored on one of their frozen sub-halves
  instead. MOOC and YooChoose are fit on window 0 as described.

## Citation

If you use this code, please cite the accompanying paper, *LLM-Guided Cluster Lifecycle
Management: Deciding When and How to Evolve Behavioral Clusters*. The preprint link and BibTeX
entry will be added here when the paper is posted.

## Contributing

Pull requests are not being accepted, so that the code stays exactly as it was used in the paper.
You can still report problems through GitHub issues. See [CONTRIBUTING](CONTRIBUTING.md) and
[CODE_OF_CONDUCT](CODE_OF_CONDUCT.md).

## Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## License

This project is licensed under the CC-BY-NC-4.0 License: Creative Commons
Attribution-NonCommercial 4.0 International. See [LICENSE](LICENSE) or
https://creativecommons.org/licenses/by-nc/4.0/.

The datasets keep their own terms: News-Category is CC BY 4.0 (cite Misra 2022). YooChoose is
CC BY-NC-ND 4.0 (non-commercial research use). For MOOC, see the SNAP dataset page.
