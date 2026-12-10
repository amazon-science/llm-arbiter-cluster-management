"""
LLM Arbiter — the method. An LLM reads a whole-population cluster report each window and decides,
in place and without thresholds, whether each cluster needs SPLIT / MERGE / RETIRE / CREATE or
NO_ACTION. Approved actions are then executed deterministically on the ClusterRegistry.

Variants controlled by `mode`. Each has its own prompt template in prompts/ and differs in which
signal channel the report shows:
- "combined":       statistical health signals + semantic context (labels; member texts where the
                    dataset has them)
- "stats_only":     statistical signals only (no labels, no member texts)
- "semantics_only": labels (+ member texts where the dataset has them). It still sees each
                    cluster's member count and the residual section (count, share, spread ratio);
                    only the per-cluster health statistics are hidden.
Member texts exist only on News (config.MEMBER_TEXT_COLUMN); on MOOC and YooChoose the semantic
channel is the cluster labels alone.
"""

import json
import logging

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from . import config as cf
from .cluster_state import ClusterRegistry
from .evaluation import compute_per_window_metrics, evaluate_decisions

logger = logging.getLogger(__name__)

MODES = ("combined", "stats_only", "semantics_only")

# Orphan surfacing: how many std-devs above the mean distance-to-nearest-centroid a session must
# sit to count as a residual (candidate CREATE). Scale-free (see _build_orphan_analysis) so one
# value works across datasets regardless of the distance scale.
ORPHAN_STD_MULTIPLIER = cf.ORPHAN_STD_MULTIPLIER

# How many representative member texts to sample per cluster / residual group when a text column
# is provided to run(). Lets the LLM see the SEMANTIC MAKEUP of current members — the essential
# channel for detecting SPLIT (two intents in one cluster) and CREATE (a new coherent topic) on
# datasets where the geometric signal is weak (e.g. normalized-embedding news).
MEMBER_TEXT_SAMPLE_N = cf.MEMBER_TEXT_SAMPLE_N
ORPHAN_TEXT_SAMPLE_N = cf.ORPHAN_TEXT_SAMPLE_N


def _load_prompt(mode: str) -> str:
    """Load the prompt template for a mode (prompts/arbiter_<mode>.txt)."""
    return (cf.PROMPTS_DIR / f"arbiter_{mode}.txt").read_text()


def _sample_texts(texts, mask: np.ndarray, k: int) -> list[str]:
    """Pick up to k representative texts from `texts` where `mask` is True. Deterministic
    (fixed rng seed) so the same window/cluster surfaces the same sample across methods and
    re-runs — makes debugging traces reproducible. Returns [] if texts is None or empty."""
    if texts is None:
        return []
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        return []
    take = min(k, len(idxs))
    picked = np.random.default_rng(42).choice(idxs, size=take, replace=False)
    out = []
    for i in picked:
        try:
            t = str(texts[int(i)])
        except (IndexError, KeyError, TypeError):
            continue
        t = t.strip().replace("\n", " ")
        if len(t) > 160:
            t = t[:157] + "..."
        if t:
            out.append(t)
    return out


def _dist_summary(vals) -> str:
    v = np.asarray(vals, dtype=float)
    if len(v) == 0:
        return "n/a"
    return f"min={v.min():.2f} median={np.median(v):.2f} max={v.max():.2f}"


def _build_orphan_analysis(registry: ClusterRegistry, features: np.ndarray,
                           member_texts=None) -> str:
    """Build the residual/unexplained-mass section (candidate CREATE). Returns text only.

    NO significance gate and NO hardcoded CREATE nudge — we surface the residual group and let
    the LLM judge whether it is a coherent new behavior. `member_texts` (per-window sequence
    aligned to `features` rows), when provided, adds a sample of representative residual texts —
    the semantic channel needed to tell a real emerging topic from scattered outliers."""
    lines = []
    active = registry.active_clusters
    centroids = registry.centroids

    if len(centroids) == 0 or len(features) == 0:
        return ""

    dists_to_nearest = np.linalg.norm(
        features[:, None, :] - centroids[None, :, :], axis=2
    ).min(axis=1)
    # Residual set = points far from EVERY centroid, defined self-relatively as mean + k*std of
    # the distance-to-nearest-centroid distribution. Scale-free (works whether distances live
    # near 0 for un-normalized Euclidean or near ~0.9 for normalized cosine-distance). This only
    # decides what is SHOWN as candidate-new-pattern; the LLM decides whether it warrants CREATE.
    avg_dist = dists_to_nearest.mean()
    std_dist = dists_to_nearest.std()
    orphan_mask = dists_to_nearest > (avg_dist + ORPHAN_STD_MULTIPLIER * std_dist)
    n_orphans = int(orphan_mask.sum())
    orphan_pct = n_orphans / len(features) * 100

    lines.append("### Residual sessions — poorly explained by ANY current cluster (candidate new behavior)")
    lines.append(f"- Count beyond mean+{ORPHAN_STD_MULTIPLIER}*std of distance-to-nearest-centroid: "
                 f"{n_orphans} ({orphan_pct:.1f}% of this window)")

    if n_orphans >= 5:
        orphan_features = features[orphan_mask]
        orphan_centroid = orphan_features.mean(axis=0)
        orphan_cohesion = np.linalg.norm(orphan_features - orphan_centroid, axis=1).mean()
        avg_cluster_cohesion = np.mean([
            c.current_cohesion for c in active.values() if c.current_cohesion is not None
        ]) if active else 1.0
        cohesion_ratio = orphan_cohesion / avg_cluster_cohesion if avg_cluster_cohesion > 0 else 999
        lines.append(f"- Residual group internal spread: {orphan_cohesion:.3f} "
                     f"(vs avg cluster spread {avg_cluster_cohesion:.3f}; ratio {cohesion_ratio:.2f} — "
                     f"lower ratio = residuals form one tight group rather than scattered noise)")
        orphan_samples = _sample_texts(member_texts, orphan_mask, ORPHAN_TEXT_SAMPLE_N)
        if orphan_samples:
            lines.append("- Representative residual texts (do they tell ONE coherent NEW story, or are they unrelated?):")
            for s in orphan_samples:
                lines.append(f"    · {s}")
    else:
        lines.append("- Too few residual sessions to form a new cluster.")
    lines.append("")
    return "\n".join(lines)


def _build_cluster_report(registry: ClusterRegistry, features: np.ndarray,
                          assignments: np.ndarray, mode: str, member_texts=None) -> str:
    """Build the per-window report the arbiter reasons over.

    Design (2026-08-11): shows EVERY active cluster — no pre-filter gate. The old design only
    surfaced clusters that tripped hardcoded thresholds (Z>1.8, members<5, sim>0.88), which meant
    those thresholds — not the LLM — pre-decided what was actionable. Showing all clusters plus a
    population summary lets the LLM calibrate each signal RELATIVE to the current spread and its
    own history, which is the threshold-free premise of the method (and removes the confound that
    "the LLM only chose among threshold-flagged candidates").

    Mode controls the CHANNEL, with structural parity so ablations differ only by channel:
      - stats_only:     numeric signals only (no labels, no member texts)
      - semantics_only: labels + member texts (when given). Per-cluster health statistics are
                        hidden, but member counts and the residual section are still shown.
      - combined:       both
    `member_texts`: per-window sequence aligned to `features` rows; used only when the mode
    includes the semantic channel.
    """
    from sklearn.cluster import KMeans as KM2

    show_stats = mode in ("combined", "stats_only")
    show_sem = mode in ("combined", "semantics_only")

    active = registry.active_clusters
    active_ids = registry.active_ids
    live_centroids = registry.live_centroids
    sim_matrix = cosine_similarity(live_centroids) if len(live_centroids) >= 2 else np.array([[1.0]])

    def nearest(idx):
        s = sim_matrix[idx].copy()
        s[idx] = -1
        j = int(s.argmax())
        return active_ids[j], float(s[j])

    lines = [
        f"## Window state: {len(active_ids)} active clusters, {len(features)} sessions arrived this window.",
        "Every active cluster is listed below (this is NOT a pre-filtered subset). Most clusters in "
        "most windows should be NO_ACTION. Judge each cluster RELATIVE to the others here and to its "
        "own history — 'high'/'low'/'shrinking' mean so only compared with this population.\n",
    ]

    # Population summary so the LLM can calibrate relatively (only fields the mode can see).
    if show_stats and active_ids:
        zs = [active[c].cohesion_z_score for c in active_ids]
        sizes = [active[c].member_count for c in active_ids]
        nns = [nearest(i)[1] for i in range(len(active_ids))] if len(active_ids) >= 2 else [0.0]
        lines.append(f"- Population spread — cohesion Z: {_dist_summary(zs)}; members: "
                     f"{_dist_summary(sizes)}; nearest-neighbor similarity: {_dist_summary(nns)}\n")

    # Residual / candidate-new-behavior section (always shown; semantic texts only if this mode sees them).
    lines.append(_build_orphan_analysis(registry, features, member_texts if show_sem else None))

    for idx, cid in enumerate(active_ids):
        info = active[cid]
        member_mask = assignments == cid
        member_features = features[member_mask]

        header = f"### Cluster {cid}"
        if show_sem:
            header += f": \"{info.label}\""
        lines.append(header)
        lines.append(f"- Members this window: {info.member_count}")

        if show_stats:
            lines.append(f"- Cohesion history (last 5): {[f'{c:.3f}' for c in info.cohesion_history[-5:]]}")
            lines.append(f"- Cohesion Z-score: {info.cohesion_z_score:.2f}")
            if len(active_ids) >= 2:
                nid, nsim = nearest(idx)
                nlabel = f" \"{active[nid].label}\"" if show_sem else ""
                lines.append(f"- Nearest cluster: C{nid}{nlabel} (similarity: {nsim:.3f})")
            if len(member_features) >= 6:
                parent_cohesion = np.linalg.norm(member_features - info.centroid, axis=1).mean()
                if parent_cohesion > 0:
                    km2 = KM2(n_clusters=2, random_state=42, n_init=3)
                    sub_labels = km2.fit_predict(member_features)
                    sub0 = member_features[sub_labels == 0]
                    sub1 = member_features[sub_labels == 1]
                    sub0_coh = np.linalg.norm(sub0 - km2.cluster_centers_[0], axis=1).mean() if len(sub0) > 0 else 0
                    sub1_coh = np.linalg.norm(sub1 - km2.cluster_centers_[1], axis=1).mean() if len(sub1) > 0 else 0
                    split_ratio = ((sub0_coh + sub1_coh) / 2) / parent_cohesion
                    lines.append(f"- Split improvement ratio: {split_ratio:.3f} "
                                 f"(mean sub-cluster cohesion / parent cohesion; lower = more sub-structure)")
            if len(member_features) > 1:
                internal_dists = np.linalg.norm(member_features - info.centroid, axis=1)
                lines.append(f"- Distance to centroid: mean={internal_dists.mean():.3f}, "
                             f"std={internal_dists.std():.3f}")

        if show_sem:
            samples = _sample_texts(member_texts, member_mask, MEMBER_TEXT_SAMPLE_N)
            if samples:
                lines.append("- Representative member texts (do they still tell ONE consistent story?):")
                for s in samples:
                    lines.append(f"    · {s}")

        lines.append("")

    return "\n".join(lines)


def _parse_llm_decisions(response: list[dict] | None) -> list[dict]:
    """Parse LLM response into standardized decision list."""
    if response is None:
        return []

    decisions = []
    for item in response:
        action = item.get("action", "NO_ACTION")
        if action == "NO_ACTION":
            continue
        decisions.append({
            "cluster_id": item.get("cluster_id"),
            "action": action,
            "merge_with": item.get("merge_with"),
            "reasoning": item.get("reasoning", ""),
        })
    return decisions


def run(sessions: pd.DataFrame, features: np.ndarray, kmeans_model,
        ground_truths: pd.DataFrame, mode: str = "combined",
        llm_client=None, cluster_labels: dict | None = None,
        member_text_column: str | None = None,
        create_pop_mask: np.ndarray | None = None,
        trace_path: str | None = None) -> dict:
    """
    Run LLM arbiter method.

    Args:
        mode: "combined" (full method), "stats_only" (ablation), "semantics_only" (ablation)
        llm_client: an `llm_client.LLMClient` (required)
        cluster_labels: dict mapping cluster_id to behavioral description
        member_text_column: optional column name in `sessions` whose per-row string is a
            human-readable representation of that session (e.g. "text" for news headlines,
            "journey_display" for MOOC action sequences). When provided, the `combined` and
            `semantics_only` reports include a small sample of representative member texts per
            cluster + per residual group — the semantic channel needed for SPLIT/CREATE
            detection on datasets where the geometric signal is weak. The paper passes "text"
            for News and None for MOOC/YooChoose (see config.MEMBER_TEXT_COLUMN).
        create_pop_mask: optional bool array aligned to `features` rows marking the intended
            emergent (CREATE) population. When provided, each CREATE records the fraction of the
            new cluster's members drawn from that population (for STRICT CREATE evaluation).
        trace_path: optional JSONL path; when set, every window's report and the FULL LLM
            response (including NO_ACTION reasoning) are appended there. Off by default.
    """
    if llm_client is None:
        raise ValueError("llm_client is required (see lifecycle.llm_client.arbiter_client)")
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")

    registry = ClusterRegistry(kmeans_model, initial_window=0, cluster_labels=cluster_labels)
    prompt_template = _load_prompt(mode)

    # Whether to surface member text samples (see run() docstring for rationale).
    have_member_texts = (member_text_column is not None
                         and member_text_column in sessions.columns)

    for w in range(int(sessions["window"].max()) + 1):
        w_mask = (sessions["window"] == w).values
        w_features = features[w_mask]
        if len(w_features) == 0:
            continue

        # Per-window text slice aligned to `w_features` rows (same w_mask selection).
        w_member_texts = (sessions.loc[w_mask, member_text_column].tolist()
                          if have_member_texts else None)

        # 1. Assign sessions to nearest centroid
        assignments = registry.assign_sessions(w_features)

        # 2. Update cluster stats
        registry.update_stats(w_features, assignments, w)

        # 3. Skip the warm-up windows (not enough history)
        if w < cf.ARBITER_WARMUP_WINDOWS:
            continue

        # 4. Build report (single builder; mode controls which channel is shown, with structural
        # parity so ablations differ only by channel). member_texts is used only when the mode
        # includes the semantic channel (stats_only ignores it internally → fair ablation).
        report = _build_cluster_report(registry, w_features, assignments, mode,
                                       member_texts=w_member_texts)

        # 5. Query LLM
        prompt = prompt_template.replace("{cluster_report}", report)
        llm_decisions = llm_client.invoke_json(prompt)
        parsed = _parse_llm_decisions(llm_decisions)

        # Optional diagnostic trace: the report the arbiter saw and its FULL response incl.
        # NO_ACTION reasoning, per window. Does not change behavior.
        if trace_path:
            with open(trace_path, "a") as _tf:
                _tf.write(json.dumps({
                    "mode": mode, "window": w,
                    "report": report,
                    "llm_response": llm_decisions,
                }) + "\n")

        # 6. Execute decisions. NO cap on actions/window — an arbitrary cap is itself a
        # data-dependent threshold (more clusters can mean more legitimate simultaneous events),
        # and the whole premise is that the LLM decides how many actions are warranted. We only
        # keep a stable EXECUTION ORDER (CREATE/RETIRE/MERGE before SPLIT) so that, e.g., a MERGE
        # and a SPLIT proposed on overlapping ids resolve deterministically.
        action_priority = {"CREATE": 0, "RETIRE": 1, "MERGE": 2, "SPLIT": 3}
        parsed_sorted = sorted(parsed, key=lambda d: action_priority.get(d["action"], 9))

        w_global_idx = np.where(w_mask)[0]   # map window-local rows → global session/feature indices
        for dec in parsed_sorted:
            cid = dec["cluster_id"]
            action = dec["action"]
            why = dec.get("reasoning") or None   # the LLM's own rationale, for the audit log

            # CREATE doesn't reference an existing cluster — handle first
            if action == "CREATE":
                centroids = registry.centroids
                dists = np.linalg.norm(w_features[:, None, :] - centroids[None, :, :], axis=2).min(axis=1)
                orphan_mask = dists > np.percentile(dists, cf.CREATE_ORPHAN_PERCENTILE)
                if orphan_mask.sum() >= 3:
                    new_centroid = w_features[orphan_mask].mean(axis=0)
                    # Purity of the created cluster vs the intended emergent population (STRICT CREATE).
                    frac = (float(create_pop_mask[w_global_idx[orphan_mask]].mean())
                            if create_pop_mask is not None else None)
                    registry.create_cluster(new_centroid, w, reasoning=why, create_pop_frac=frac)
                continue

            if cid not in registry.active_clusters:
                continue

            if action == "SPLIT":
                registry.split_cluster(cid, w_features, assignments, w, reasoning=why)
            elif action == "MERGE":
                merge_with = dec.get("merge_with")
                if merge_with is not None and merge_with in registry.active_clusters:
                    registry.merge_clusters(merge_with, cid, w_features, assignments, w, reasoning=why)
            elif action == "RETIRE":
                registry.retire_cluster(cid, w, reasoning=why)

    # Compute metrics
    quality = compute_per_window_metrics(sessions, features, registry)
    decision_metrics = evaluate_decisions(registry.get_decisions_summary(), ground_truths)

    return {
        "method": f"llm_arbiter_{mode}",
        "quality": quality,
        "decisions": decision_metrics,
        "decision_log": registry.get_decisions_summary(),
        "llm_stats": llm_client.stats,
        "registry": registry,
    }
