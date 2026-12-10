"""
Step 3: run the 8 methods (5 baselines + 3 LLM arbiter channels) x 15 seeds per dataset and
score them with the strict scorer -> <RESULTS_ROOT>/<dataset>/experiment_results.csv.

  python scripts/03_run_experiment.py --dataset all --skip-llm        # baselines only, no LLM
  python scripts/03_run_experiment.py --dataset all                   # everything (paper)
  python scripts/03_run_experiment.py --dataset news --methods llm_combined --seeds 42
  python scripts/03_run_experiment.py --dataset mooc --backend anthropic

Resumable: finished (seed, method) runs are cached as <method>_metrics.json and skipped on a
re-run (pass --no-resume to recompute). LLM cost: one arbiter call per window after the 2-window
warm-up = 10 calls per (seed, LLM method); the full paper grid is 3 datasets x 15 seeds x 3 modes
x 10 = 1,350 calls to Claude Opus 4.8. `--trace` additionally saves each window's report and the
full model response (including NO_ACTION reasoning) as <method>_trace.jsonl.
"""
import argparse

import _bootstrap
from lifecycle import config as cf
from lifecycle import runner


if __name__ == "__main__":
    ap = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--dataset", choices=[*cf.DATASETS, "all"], default="all")
    ap.add_argument("--seeds", nargs="+", type=int, default=cf.SEEDS)
    ap.add_argument("--methods", nargs="+", default=cf.ALL_METHODS, choices=cf.ALL_METHODS)
    ap.add_argument("--skip-llm", action="store_true", help="run only the 5 baselines")
    ap.add_argument("--backend", choices=["bedrock", "anthropic"], default=cf.ARBITER_BACKEND)
    ap.add_argument("--model", default=None,
                    help="override the arbiter model id (default: Claude Opus 4.8 for the backend)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--trace", action="store_true")
    args = ap.parse_args()
    _bootstrap.apply_roots(args)

    methods = [m for m in args.methods if not (args.skip_llm and m in cf.LLM_METHODS)]
    for ds in (cf.DATASETS if args.dataset == "all" else [args.dataset]):
        df = runner.run_grid(ds, args.seeds, methods, backend=args.backend, model_id=args.model,
                             resume=not args.no_resume, trace=args.trace)
        print(f"\n== {ds}: mean over seeds (all cached runs) ==")
        print(runner.summarize(df).to_string())
