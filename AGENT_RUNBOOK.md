# Agent runbook: replicate the public-dataset experiments

This runbook is for an AI coding agent (or a person) reproducing the paper's results end to end.
Follow the steps in order. Each step lists a command, how long it takes, what success looks like,
and when to stop and ask the operator. All commands run from this directory (the package root).

The words MUST, MUST NOT, SHOULD and MAY are used as in RFC 2119.

## Rules for the whole run

- You MUST NOT edit anything under `lifecycle/`, `prompts/`, `frozen/` or `expected_results/`.
  Those files define the experiment. If a step fails, report it; do not "fix" the method.
- You MUST NOT change seeds, thresholds, model ids or prompts to make numbers match.
- You MUST get the operator's approval before the first LLM step (step 6). It costs real money
  (about 1,350 calls to Claude Opus 4.8 for the main grid, about 1,200 more for the label
  ablation and about 600 for signal parity).
- You SHOULD run long steps in the background, logging to a file, and check the log rather than
  holding a terminal open. Every LLM step is resumable: re-running the same command skips work
  that already finished.
- When a step's check fails, stop, show the operator the failing output, and wait.

## Step 0: environment

```bash
python --version            # MUST be 3.12.x
pip install -r requirements.txt
python tests/test_evaluation.py
```

Check: the last line is `ALL TESTS PASSED`.
Disk: about 8 GB free for `data/` (raw ~2 GB, processed ~0.5 GB, injected ~4 GB; override with
`--data-root`). CPU only. No GPU is needed.

## Step 1: data (no LLM)

```bash
python scripts/00_download_data.py --yoochoose-archive <path/to/yoochoose-data.7z>
```

MOOC comes from SNAP and News from Kaggle via `kagglehub` (anonymous access works; if it fails,
ask the operator to download `News_Category_Dataset_v3.json` from Kaggle
`rmisra/news-category-dataset` into `data/raw/news/`). YooChoose cannot be downloaded
automatically: ask the operator for `yoochoose-data.7z` (RecSys Challenge 2015 release), or for
`yoochoose-clicks.dat` itself, placed in `data/raw/yoochoose/`.

Check: every file prints `OK` and the script ends with
`All raw files match the paper's inputs.` A `MISMATCH` means a different dataset version.
Report it to the operator. Results may still be informative but will not match exactly.

## Step 2: prepare (no LLM, ~15-20 min)

```bash
python scripts/01_prepare_data.py --dataset all > logs_prepare.txt 2>&1
```

Do NOT pass `--refit` or `--regenerate-labels`. Those flags are for sensitivity checks, not for
replication.

Check: the log contains three lines like

```
[mooc] label richness = 0.495 (paper: 0.5) -> policy mode llm_stats_only
[yoochoose] label richness = 0.170 (paper: 0.17) -> policy mode llm_stats_only
[news] label richness = 0.681 (paper: 0.695) -> policy mode llm_combined
```

News 0.681 vs 0.695 is a known, documented difference (README, "Known differences"). It does
not change the selected mode.

## Step 3: inject drift (no LLM, a few minutes)

```bash
python scripts/02_inject_drift.py --dataset all > logs_inject.txt 2>&1
```

Check: `data/injected/<dataset>/seed_<s>/ground_truth.csv` exists for all 3 datasets × 15 seeds
(45 files), and each lists 7 non-NO_ACTION events.

## Step 4: offline wiring check (no LLM, ~1 min)

```bash
python scripts/smoke_test_offline.py --dataset news --seed 42
```

Check: ends with `SMOKE TEST PASSED` and reports `calls: 10` for each of the three modes.

## Step 5: baselines (no LLM, ~15-45 min per dataset; News is slowest)

```bash
python scripts/03_run_experiment.py --dataset all --skip-llm > logs_baselines.txt 2>&1
python scripts/07_compare_to_paper.py
```

Check: every baseline row shows `status EXACT` and `seeds_identical 15`. These methods are
deterministic, so any `MISMATCH` means the data, library versions or platform differ. Stop
and report: the output of `scripts/00_download_data.py --verify-only`, `pip freeze`, and the
mismatching rows. To run the three datasets in parallel, start one process per dataset with
`--dataset mooc`, `--dataset news` and `--dataset yoochoose`.

## Step 6: LLM arbiter (costs money; get approval first)

If the operator does not approve LLM calls, or asks to check the paper's own decisions, use the
shipped decision logs instead (no LLM calls, ~1 min) and go to step 7:

```bash
python scripts/load_paper_decision_logs.py --dataset all
```

Check: the last line is `installed and verified 135 of 135 paper decision logs`. Any other line
means a log did not re-score to the paper's metrics against your ground truth. Stop and report it.
With these logs, every row in step 7 SHOULD be `EXACT`. One exception is allowed: with some SciPy
versions the significance table shows `DIFFERS` because of its five non-focal p-values (see the
README, "Known differences and caveats"). In that case check that the three focal rows
(`flag_focal_pair` True) match, and report the rest as the known SciPy difference.

Otherwise, ask the operator for (a) approval for about 1,350 Claude Opus 4.8 calls, and (b) which
backend to use:

- Amazon Bedrock (the paper's configuration): the operator provides AWS credentials with access to
  `us.anthropic.claude-opus-4-8` in `us-east-1`, for example `export AWS_PROFILE=...`.
- Anthropic API: `export ANTHROPIC_API_KEY=...` and add `--backend anthropic` to the commands.

First a single run, to validate credentials (10 calls):

```bash
python scripts/03_run_experiment.py --dataset news --seeds 42 --methods llm_combined --trace
```

Check: the log line for `llm_combined` shows `actions=` with a small number (paper: 2-3 on News)
and `results/news/seed_42/llm_combined_trace.jsonl` has 10 lines. If you see authentication or
`AccessDenied` errors, stop and ask the operator. Do not retry in a loop.

Then the full grid, one dataset at a time (each ~45 LLM runs × 10 calls; usually 1-3 h per
dataset, depending on rate limits):

```bash
python scripts/03_run_experiment.py --dataset mooc      > logs_llm_mooc.txt 2>&1
python scripts/03_run_experiment.py --dataset yoochoose > logs_llm_yoochoose.txt 2>&1
python scripts/03_run_experiment.py --dataset news      > logs_llm_news.txt 2>&1
```

If a run ends with `run(s) FAILED`, re-run the same command. Only the missing runs are retried.
Failed runs are never written as zeros.

## Step 7: tables, figures, comparison (no LLM, ~2 min)

```bash
python scripts/04_analyze.py
python scripts/05_window_tolerance.py
python scripts/06_make_figures.py
python scripts/07_compare_to_paper.py
```

Outputs: `results/analysis/main_table.md` (paper's main table), `significance.csv` (rows with
`flag_focal_pair=True` are the paper's focal tests), `per_action_summary.csv`,
`window_tolerance_sensitivity.csv`, `comparison_to_paper.csv`, and `results/figures/*.png`.

How to judge the LLM rows (they come from a hosted model, so EXACT is not required):

1. In `comparison_to_paper.csv`, LLM rows SHOULD be `EXACT` or `WITHIN_CI`.
2. `policy_summary.md`: the policy-selected mode SHOULD rank first by F1 on all three datasets.
3. The focal significance rows SHOULD have `bootstrap_ci_lo_95 > 0` and Wilcoxon `p < 0.01`.

Report any row that fails these checks as a finding. Do not tune anything to make it pass.

## Step 8 (optional): robustness studies

Offline (no LLM; they use all CPU cores, roughly 0.5-3 h each):

```bash
python scripts/robustness/oracle_triggers.py
python scripts/robustness/oracle_smart_triggers.py          # needs step 5's results (parity check)
python scripts/robustness/oracle_smart_triggers_heldout.py
python scripts/robustness/same_feature_arbiter.py
```

The two oracle-smart scripts begin with a parity assertion against your step-5 `smart_triggers`
logs and abort if the replica diverges. That is a correctness guard. Report it; do not bypass it.

LLM (needs approval; about 1,200 and 600 calls):

```bash
python scripts/robustness/label_ablation.py
python scripts/robustness/signal_parity.py
```

Expected values are in `expected_results/robustness/` (the paper's supplement tables: label
ablation, same-numeric-feature arbiter, trigger upper bounds, signal parity). Re-run
`python scripts/07_compare_to_paper.py`. Its second table compares each study you have run. The
offline studies SHOULD be `EXACT`. The LLM studies depend on the hosted model, so compare them by
direction. The label-ablation shuffle also uses a different, stable random seed than the
original.

## Final report to the operator

Summarize:
1. Data checksums: all OK, or which files differed.
2. Baselines: the number of EXACT rows out of 15 (5 baselines × 3 datasets).
3. LLM: the main table (`main_table.md`), the status of each LLM row, the policy ranks, and the
   three focal significance results.
4. Any step that failed or was skipped, and why.
5. Total LLM calls made (sum of `llm_calls` in the `experiment_results.csv` files).
