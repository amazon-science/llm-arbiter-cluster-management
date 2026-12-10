"""
Unit tests for the evaluation/scoring logic — guards against regressions in the two bugs we
hand-found (direction-fragile MERGE match; over-credited CREATE) plus restraint + as-of-window
quality. Run: python tests/test_evaluation.py  (plain asserts; pytest also works).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lifecycle.cluster_state import ClusterRegistry  # noqa: E402
from lifecycle.evaluation import (CREATE_MIN_PURITY, compute_per_window_metrics,  # noqa: E402
                                  evaluate_decisions, evaluate_restraint)


def _gt(rows):
    return pd.DataFrame(rows)


def test_merge_direction_agnostic_and_strict():
    # GT: MERGE of the pair {absorbed=11, survivor=9} at window 4.
    gt = _gt([{"scenario": "m", "action": "MERGE", "target_cluster": 11, "action_window": 4, "merge_with": 9}])
    # (a) reported as target=survivor(9), merge_with=absorbed(11) → should MATCH (direction-agnostic)
    d = [{"window": 4, "action": "MERGE", "target_cluster": 9, "merge_with": 11}]
    assert evaluate_decisions(d, gt)["tp"] == 1, "direction-agnostic MERGE match failed"
    # (b) reported the other direction → also matches
    d = [{"window": 3, "action": "MERGE", "target_cluster": 11, "merge_with": 9}]
    assert evaluate_decisions(d, gt)["tp"] == 1, "within-window MERGE match failed"
    # (c) merged a GT cluster with the WRONG partner (11 with 5) → only 1 overlap → NOT credited
    d = [{"window": 4, "action": "MERGE", "target_cluster": 11, "merge_with": 5}]
    assert evaluate_decisions(d, gt)["tp"] == 0, "strict MERGE should reject wrong-partner merge"
    # (d) out of window → no match
    d = [{"window": 8, "action": "MERGE", "target_cluster": 9, "merge_with": 11}]
    assert evaluate_decisions(d, gt)["tp"] == 0, "out-of-window MERGE should not match"


def test_strict_create():
    gt = _gt([{"scenario": "c", "action": "CREATE", "target_cluster": -1, "action_window": 10, "merge_with": None}])
    # majority-population created cluster → TP
    d = [{"window": 10, "action": "CREATE", "target_cluster": 15, "create_pop_frac": 0.8}]
    assert evaluate_decisions(d, gt)["tp"] == 1, "high-purity CREATE should match"
    # low-purity (incoherent orphan grab) → NOT credited even within window
    d = [{"window": 10, "action": "CREATE", "target_cluster": 15, "create_pop_frac": 0.05}]
    assert evaluate_decisions(d, gt)["tp"] == 0, "low-purity CREATE should be rejected"
    assert evaluate_decisions(d, gt)["fp"] == 1, "low-purity CREATE should be a false positive"
    # frac exactly at threshold → TP
    d = [{"window": 10, "action": "CREATE", "target_cluster": 15, "create_pop_frac": CREATE_MIN_PURITY}]
    assert evaluate_decisions(d, gt)["tp"] == 1, "at-threshold CREATE should match"
    # frac None (no provenance supplied) → window-only fallback → TP
    d = [{"window": 10, "action": "CREATE", "target_cluster": 15, "create_pop_frac": None}]
    assert evaluate_decisions(d, gt)["tp"] == 1, "None-purity CREATE should fall back to window-only"


def test_restraint():
    gt = _gt([
        {"scenario": "no_change_A", "action": "NO_ACTION", "target_cluster": 0, "action_window": -1, "merge_with": None},
        {"scenario": "no_change_B", "action": "NO_ACTION", "target_cluster": 1, "action_window": -1, "merge_with": None},
        {"scenario": "m", "action": "MERGE", "target_cluster": 5, "action_window": 3, "merge_with": 6},
    ])
    assert evaluate_restraint([], gt)["restraint"] == 1.0, "no actions → perfect restraint"
    # touch one control (SPLIT C0) → restraint 0.5 (1 of 2 controls disturbed)
    d = [{"action": "SPLIT", "target_cluster": 0, "merge_with": None}]
    assert evaluate_restraint(d, gt)["restraint"] == 0.5
    # naming a control as merge_with also counts as touching it
    d = [{"action": "MERGE", "target_cluster": 9, "merge_with": 1}]
    assert evaluate_restraint(d, gt)["restraint"] == 0.5


def test_asof_window_no_leakage():
    # 3 windows; a cluster created at window 2 must NOT be used to score windows 0-1.
    import numpy as np
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(0)
    feats = np.vstack([rng.normal(0, 0.1, (30, 4)) + [5, 0, 0, 0],
                       rng.normal(0, 0.1, (30, 4)) + [0, 5, 0, 0]])
    km = KMeans(2, random_state=42, n_init=3).fit(feats)
    sessions = pd.DataFrame({"window": [0] * 20 + [1] * 20 + [2] * 20})
    feats = feats[:60]
    reg = ClusterRegistry(km, initial_window=0)
    # create a 3rd cluster at window 2 only
    reg.create_cluster(np.array([0, 0, 5, 0.0]), window=2)
    q = compute_per_window_metrics(sessions, feats, reg)
    # windows 0 and 1 must see only the 2 initial clusters, window 2 sees 3
    by_w = {r["window"]: r["n_active_clusters"] for _, r in q.iterrows()}
    assert by_w.get(0) == 2 and by_w.get(1) == 2, f"as-of-window leak: {by_w}"
    assert by_w.get(2) == 3, f"created cluster should appear at its window: {by_w}"


if __name__ == "__main__":
    for fn in [test_merge_direction_agnostic_and_strict, test_strict_create, test_restraint, test_asof_window_no_leakage]:
        fn(); print(f"PASS {fn.__name__}")
    print("ALL TESTS PASSED")
