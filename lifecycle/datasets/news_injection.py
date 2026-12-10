"""
Drift injection for the News-Category (HuffPost) benchmark.

CONTRAST WITH MOOC/YooChoose: those inject drift by PERTURBING FEATURE VECTORS (shoving
embeddings around in space). Here every article carries a REAL category label and a REAL
MiniLM embedding, so we inject drift purely by CURATING LABEL COMPOSITION — i.e. which
articles (by category) appear in which temporal window, and in what volume. The embedding
geometry is never touched; the lifecycle signal (cohesion drift, centroid similarity, member
counts, split-improvement ratio) emerges from real, semantically-grounded topic structure.

Every SPLIT/MERGE/RETIRE/CREATE event is thus anchored in a real, human-meaningful category,
and the underlying separability/similarity is authentic.

Two layers of drift:
  (A) Real temporal drift — controls are sampled from their real per-window article pool, so
      their vocabulary/prevalence genuinely shifts over 2012-2022. These are the benign
      NO_ACTION discrimination cases the arbiter must NOT over-react to.
  (B) Controlled lifecycle events — composition curation for the manipulated categories:
      SPLIT  = a category cluster (centroid anchored on one of its two k=2 sub-halves) sees its
               OTHER sub-half ramp in → the cluster comes to conflate two real sub-behaviors.
      MERGE  = a real near-duplicate pair kept separate at init; the absorbed category's volume
               ramps to ~0 while its near-identical sibling persists → shrink + high-similarity.
      RETIRE = a category's volume ramps to 0 (topic dies out) → cluster empties.
      CREATE = a distinctive category held out until mid-stream, then introduced with growing
               volume → coherent orphan mass far from all existing centroids.

Ground-truth schema matches vector_injection.py exactly (scenario,
target_cluster, action, action_window, merge_with, details) so evaluation.py is reused as-is.
target_cluster is the INITIAL cluster index (from the group ordering below), matching the ids
the ClusterRegistry assigns.

"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)



@dataclass
class NewsDriftConfig:
    """Event design over the News-Category corpus. All categories are REAL HuffPost categories
    chosen for adequate volume (>= min_category_volume).

    Initial clusters (K=15) = 7 controls + 2 within-category split parents + 2 merge targets +
    2 merge-absorbed + 2 retire categories; the held-out MONEY category is introduced mid-stream
    as the CREATE event. 7 events per seed (2 SPLIT, 2 MERGE, 2 RETIRE, 1 CREATE), staggered
    across 12 windows so they do not collide on the same cluster/window.

    Two properties of the corpus make News deliberately hard and are reported as such:
      - SPLIT is a within-category SEMANTIC split: the geometric k=2 split ratio stays ~0.98
        on normalized embeddings, so it is invisible to the statistical channel.
      - CREATE has a weak geometric signal: the most distinct held-out category (MONEY) sits at
        mean distance-to-nearest-centroid ~0.76 vs ~0.59 in-model.
    """
    seed: int = 42
    num_windows: int = 12
    per_window_base: int = 250        # nominal articles/cluster/window (keeps clusters comparable)
    split_duration: int = 3           # windows over which a split's second sub-behavior ramps in
    min_category_volume: int = 2000   # warn threshold in data_prep volume report

    # Controls — present every window, sampled from real per-window pool (natural drift → NO_ACTION).
    controls: list = field(default_factory=lambda: [
        "POLITICS", "SPORTS", "FOOD & DRINK", "CRIME",
        "TRAVEL", "STYLE & BEAUTY", "BUSINESS",
    ])

    # SPLIT — WITHIN-CATEGORY. Each entry (category, start_window): the category is ONE initial
    # cluster whose centroid is anchored on its k=2 sub-half A (its dominant "original" behavior);
    # from start_window its OTHER sub-half B ramps in, so the cluster genuinely conflates two
    # sub-behaviors. Chosen categories have interpretable internal splits (WELLNESS = mental vs
    # physical health; ENTERTAINMENT = industry vs celebrity), verified by inspecting the k=2 halves.
    # This is a SEMANTIC split by design: the geometric k=2 split-ratio stays ~0.98 on normalized
    # news embeddings (so stats-only can't see it), but the member texts visibly shift one→two
    # themes (so semantics/combined can) — the fusion demonstration. GT SPLIT @ start+split_duration-1.
    split_parents: list = field(default_factory=lambda: [
        ("WELLNESS", 2),                                        # GT split @ W4 (mental vs physical)
        ("ENTERTAINMENT", 6),                                   # GT split @ W8 (industry vs celebrity)
    ])

    # MERGE: (absorbed_category, target_category, start_window) — real near-duplicate pairs.
    # absorbed volume ramps to 0 (its lost mass flows into the survivor); GT MERGE @ start+1. Staggered.
    merge_pairs: list = field(default_factory=lambda: [
        ("WORLDPOST", "THE WORLDPOST", 3),                      # GT merge @ W4
        ("PARENTS", "PARENTING", 8),                            # GT merge @ W9
    ])

    # RETIRE: (category, start_window) — volume ramps to 0 over 2 windows. GT RETIRE @ start+2. Staggered.
    retires: list = field(default_factory=lambda: [
        ("DIVORCE", 5),                                         # GT retire @ W7
        ("WEDDINGS", 9),                                        # GT retire @ W11 (in-range)
    ])

    # CREATE: (held_out_category, start_window). MONEY = the most-distinct held-out category
    # (mean dist-to-nearest-centroid 0.757 vs in-model 0.59); introduced mid-stream. Honest hard
    # case — weak geometric orphan signal on news. GT CREATE @ start+1.
    create: tuple | None = ("MONEY", 9)

    # ---- Derived structure (single source of truth for data_prep + injection + eval) ----
    def initial_cluster_labels(self) -> list[str]:
        """Ordered display names of the K initial clusters (index == cluster id)."""
        names = list(self.controls)
        names += [c for (c, _) in self.split_parents]        # within-category split parents
        names += [t for (_, t, _) in self.merge_pairs]       # merge target
        names += [a for (a, _, _) in self.merge_pairs]       # merge absorbed
        names += [c for (c, _) in self.retires]
        return names

    def group_index(self, name: str) -> int:
        return self.initial_cluster_labels().index(name)

    def split_categories(self) -> list[str]:
        """Categories that are within-category split parents (centroid anchored on their sub-half A)."""
        return [c for (c, _) in self.split_parents]

    def category_to_group(self) -> dict:
        """Map each RAW category → its initial cluster display name (excludes the held-out
        CREATE category, which is not an initial cluster)."""
        m = {c: c for c in self.controls}
        for cat, _ in self.split_parents:
            m[cat] = cat                  # a split parent is its own cluster (the whole category)
        for absorbed, target, _ in self.merge_pairs:
            m[absorbed] = absorbed        # absorbed is its OWN cluster at init
            m[target] = target
        for cat, _ in self.retires:
            m[cat] = cat
        return m

    def all_categories(self) -> list[str]:
        """Every raw category referenced by the design (incl. the CREATE hold-out if present)."""
        cats = set(self.category_to_group().keys())
        if self.create is not None:
            cats.add(self.create[0])
        return sorted(cats)

    def role_to_categories(self) -> dict:
        """For the data_prep volume-sanity report (omits event roles that are not used)."""
        roles = {"control": list(self.controls)}
        if self.split_parents:
            roles["split"] = [c for (c, _) in self.split_parents]
        roles["merge"] = [c for pair in self.merge_pairs for c in (pair[0], pair[1])]
        roles["retire"] = [c for (c, _) in self.retires]
        if self.create is not None:
            roles["create"] = [self.create[0]]
        return roles


# ---------- per-event volume schedules (articles to include for a category in window w) ----------
def _ramp_in(w: int, start: int, duration: int, base: int) -> int:
    """0 before start, linear ramp to `base` over `duration` windows, then `base`."""
    if w < start:
        return 0
    frac = min(1.0, (w - start + 1) / duration)
    return int(round(base * frac))


def _ramp_out(w: int, start: int, duration: int, base: int) -> int:
    """`base` before start, linear ramp to 0 over `duration` windows."""
    if w < start:
        return base
    frac = max(0.0, 1.0 - (w - start + 1) / duration)
    return int(round(base * frac))


def _sample_indices(pool_idx: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw up to n indices without replacement from pool_idx."""
    if n <= 0 or len(pool_idx) == 0:
        return np.empty(0, dtype=int)
    take = min(n, len(pool_idx))
    return rng.choice(pool_idx, size=take, replace=False)


def category_k2_halves(cat: str, df: pd.DataFrame, embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split ONE category's articles into its two dominant sub-behaviors via k=2 on their real
    embeddings. Returns (subA_idx, subB_idx) as df-index arrays.

    CANONICALIZED so data_prep (which anchors the cluster centroid on subA) and injection (which
    ramps subB in) — running in SEPARATE processes — always agree on which half is A vs B. KMeans
    with a fixed seed gives the same PARTITION across processes, but the label NUMBERS (0 vs 1) can
    flip due to BLAS parallelism; keying A/B on the k-means label would then silently mismatch the
    anchor and the ramped half per-category. We instead define subA = the half whose centroid has
    the smaller L2 norm (a deterministic function of the partition), removing the flip risk."""
    from sklearn.cluster import KMeans
    idx = df.index[df["category"] == cat].values
    if len(idx) < 4:
        return idx, np.empty(0, dtype=int)
    km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(embeddings[idx])
    labels, centers = km.labels_, km.cluster_centers_
    a, b = (0, 1) if np.linalg.norm(centers[0]) <= np.linalg.norm(centers[1]) else (1, 0)
    return idx[labels == a], idx[labels == b]


def run_injection(seed: int, config: NewsDriftConfig, df: pd.DataFrame,
                  embeddings: np.ndarray, split_halves: dict | None = None) -> dict:
    """Build the per-seed injected article table + matching features + ground truth.

    df must have columns: category, window (real), text. Its index aligns to `embeddings` rows.
    `split_halves`: {category: {"subA":[idx...], "subB":[idx...]}} computed ONCE in data_prep and
    persisted (KMeans is not deterministic across processes, so we must reuse the exact halves the
    initial centroid was anchored on). Required if config.split_parents is non-empty.
    Returns dict with injected sessions table, features, and ground_truths (list of dicts).
    """
    split_halves = split_halves or {}
    rng = np.random.default_rng(seed)
    B = config.per_window_base
    W = config.num_windows

    # Pre-index the real article pools by category (and by real window for controls).
    by_cat = {c: df.index[df["category"] == c].values for c in df["category"].unique()}

    def cat_window_pool(cat: str, w: int, need: int) -> np.ndarray:
        """Real articles of `cat` in real window `w`; fall back to the FULL category pool when the
        real-window pool has fewer than `need` articles. Without the size check, categories whose
        real articles are date-concentrated (e.g. WEDDINGS, mostly early months) get near-empty
        pools in later windows and are silently UNDER-injected — which corrupted RETIRE timing."""
        idx = df.index[(df["category"] == cat) & (df["window"] == w)].values
        return idx if len(idx) >= need else by_cat.get(cat, np.empty(0, dtype=int))

    records = []   # (orig_index, assigned_window)

    def add(cat: str, w: int, n: int, natural_window: bool):
        pool = cat_window_pool(cat, w, n) if natural_window else by_cat.get(cat, np.empty(0, dtype=int))
        chosen = _sample_indices(pool, n, rng)
        for oi in chosen:
            records.append((int(oi), w))

    def add_pool(pool_idx: np.ndarray, w: int, n: int):
        for oi in _sample_indices(pool_idx, n, rng):
            records.append((int(oi), w))

    ground_truths = []

    # 1) CONTROLS — natural per-window sampling (real drift), constant volume, NO_ACTION.
    for cat in config.controls:
        for w in range(W):
            add(cat, w, B, natural_window=True)
        ground_truths.append({
            "scenario": f"no_change_{cat}", "target_cluster": config.group_index(cat),
            "action": "NO_ACTION", "action_window": -1, "merge_with": None,
            "details": f"{cat} present all windows at natural composition (control)",
        })

    # 2) SPLIT — WITHIN-CATEGORY. The category's k=2 sub-half A (centroid anchor) is present at
    # base throughout; its sub-half B ramps in from start_window, so the single cluster comes to
    # conflate two genuine sub-behaviors. Both halves are the SAME category, so both assign to the
    # category's cluster (guaranteed co-assignment — the reason cross-category splits fail on news).
    for cat, start in config.split_parents:
        if cat not in split_halves:
            raise ValueError(f"split_halves missing for '{cat}' — pass the persisted halves from "
                             f"initial_clusters.joblib (do NOT recompute k=2; it isn't cross-process stable).")
        subA = np.array(split_halves[cat]["subA"], dtype=int)
        subB = np.array(split_halves[cat]["subB"], dtype=int)
        for w in range(W):
            add_pool(subA, w, B)                                       # dominant sub-behavior, always
            add_pool(subB, w, _ramp_in(w, start, config.split_duration, B))  # second sub-behavior emerges
        gt_w = start + config.split_duration - 1
        ground_truths.append({
            "scenario": f"gradual_split_{cat}", "target_cluster": config.group_index(cat),
            "action": "SPLIT", "action_window": gt_w, "merge_with": None,
            "details": f"{cat}: within-category sub-behavior B (k=2 half, n={len(subB)}) ramps in over "
                       f"W{start}-{gt_w} while sub-behavior A (n={len(subA)}) persists → cluster conflates two",
        })

    # 3) MERGE — ABSORPTION with member conservation, over a REAL near-duplicate pair.
    #    The absorbed category ramps to 0 while the survivor GROWS by the conservation gap, so the
    #    signal is a visible absorption (survivor swells as sibling dies), NOT an isolated death.
    #    We deliberately do NOT try to force the absorbed cluster's live centroid to "converge"
    #    toward the survivor: under hard nearest-centroid assignment, survivor-like articles are
    #    simply reassigned to the survivor, so a label-space convergence signal cannot form (and
    #    attempting it starves the absorbed cluster of its representative members). Instead the
    #    discriminator is what a real deployment offers: the pair is a genuine HuffPost
    #    near-duplicate (centroid sim 0.94 / 0.98) with NEAR-IDENTICAL LABELS. This is by design a
    #    SEMANTIC discrimination — a stats-only arbiter sees "shrinking + moderate live-sim" and may
    #    mistake it for RETIRE, while a semantics/combined arbiter reads the near-identical names
    #    ("WORLDPOST" vs "THE WORLDPOST") and correctly calls MERGE. RETIRE (isolated categories,
    #    sim ~0.3, dissimilar labels) stays unambiguous. The merge-vs-retire contrast is thus a
    #    direct test of the fusion thesis, not an artifact to engineer away.
    merge_dur = 3
    for absorbed, target, start in config.merge_pairs:
        for w in range(W):
            absorbed_n = _ramp_out(w, start, merge_dur, B)
            absorbed_gap = (B - absorbed_n) if w >= start else 0   # survivor absorbs the lost mass
            add(target, w, B + absorbed_gap, natural_window=True)
            add(absorbed, w, absorbed_n, natural_window=True)
        ground_truths.append({
            "scenario": f"sudden_merge_{absorbed}", "target_cluster": config.group_index(absorbed),
            "action": "MERGE", "action_window": start + 1, "merge_with": config.group_index(target),
            "details": f"{absorbed} absorbed into near-duplicate {target} from W{start} "
                       f"(survivor grows by conservation gap; members conserved)",
        })

    # 4) RETIRE — volume ramps to 0 over 2 windows (topic dies out).
    for cat, start in config.retires:
        for w in range(W):
            add(cat, w, _ramp_out(w, start, 2, B), natural_window=True)
        ground_truths.append({
            "scenario": f"cluster_death_{cat}", "target_cluster": config.group_index(cat),
            "action": "RETIRE", "action_window": start + 2, "merge_with": None,
            "details": f"{cat} volume ramps to 0 from W{start}",
        })

    # 5) CREATE — the held-out category is introduced with growing volume.
    if config.create is not None:
        ccat, cstart = config.create
        for w in range(W):
            if w < cstart:
                continue
            frac = min(1.0, 0.3 + 0.175 * (w - cstart))     # 0.3 → 1.0
            add(ccat, w, int(round(B * frac)), natural_window=False)
        ground_truths.append({
            "scenario": f"new_pattern_{ccat}", "target_cluster": -1,
            "action": "CREATE", "action_window": cstart + 1, "merge_with": None,
            "details": f"held-out '{ccat}' introduced from W{cstart} (0.3→1.0 base), distinctive topic",
        })

    # Materialize injected table + aligned features.
    orig_idx = np.array([r[0] for r in records], dtype=int)
    assigned_w = np.array([r[1] for r in records], dtype=int)
    sub = df.loc[orig_idx, ["category", "text"]].reset_index(drop=True)
    sub["window"] = assigned_w
    sub["orig_idx"] = orig_idx        # keep provenance so verification can map rows to split sub-halves
    features = embeddings[orig_idx]

    logger.info(f"  seed={seed} | injected rows={len(sub):,} | windows={W} | "
                f"events={sum(1 for g in ground_truths if g['action'] != 'NO_ACTION')}")
    return {"sessions": sub, "features": features, "ground_truths": ground_truths}


def save_injection(result: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    result["sessions"].to_parquet(out_dir / "articles_injected.parquet", index=False)
    np.save(out_dir / "features_injected.npy", result["features"])
    pd.DataFrame(result["ground_truths"]).to_csv(out_dir / "ground_truth.csv", index=False)
    logger.info(f"  Saved injection artifacts to {out_dir}")
