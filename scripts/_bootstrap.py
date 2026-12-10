"""Shared script setup: make `lifecycle` importable and configure logging."""
import logging
import sys
import warnings
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
# K-means on exactly-K points (used to rebuild a model from frozen centroids) and sklearn
# version pickling notices are expected and harmless.
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


def add_root_args(parser):
    """--data-root / --results-root overrides shared by every script."""
    from lifecycle import config as cf
    parser.add_argument("--data-root", type=Path, default=cf.DATA_ROOT,
                        help=f"default: {cf.DATA_ROOT} (env LIFECYCLE_DATA_ROOT)")
    parser.add_argument("--results-root", type=Path, default=cf.RESULTS_ROOT,
                        help=f"default: {cf.RESULTS_ROOT} (env LIFECYCLE_RESULTS_ROOT)")
    return parser


def apply_roots(args):
    """Point lifecycle.config at the chosen roots so every module sees the same layout."""
    import os
    from lifecycle import config as cf
    cf.DATA_ROOT = Path(args.data_root).resolve()
    cf.RESULTS_ROOT = Path(args.results_root).resolve()
    # Also export them, so worker processes started with the "spawn" method see the same roots.
    os.environ["LIFECYCLE_DATA_ROOT"] = str(cf.DATA_ROOT)
    os.environ["LIFECYCLE_RESULTS_ROOT"] = str(cf.RESULTS_ROOT)
