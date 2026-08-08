"""Stages 10-11, 27-30: cohesion scoring, separation scoring, and
marginal-information-gain diversity selection up to `max_examples` (spec
§25-30). This is the stage responsible for NOT just returning "the 200
highest-relevance-score rows" (spec §28's explicit worked example of why
that fails) -- it trades off relevance against how much new information
each pick adds to what's already selected, with a soft per-cluster budget
cap so one dominant subtopic can't eat the whole output.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fallback_curator.config import SelectionCfg
from fallback_curator.pipeline.clustering import ClusterInfo


def compute_cohesion_scores(df: pd.DataFrame, cluster_infos: list[ClusterInfo]) -> pd.Series:
    """Cohesion (spec §25): blend of semantic-prototype agreement, overall
    lexical+semantic relevance, cluster-level relevance, and verifier
    confidence where available.

    "Cluster relevance" here means the cluster's mean QUERY-relevance (do
    this utterance's neighbors also look on-topic), not
    `ClusterInfo.cohesion` (geometric tightness of the cluster, independent
    of the query). Those are not the same thing: a singleton HDBSCAN noise
    point is trivially "cohesive" (cohesion=1.0, nothing to disagree with)
    regardless of topic, so using geometric cohesion here systematically
    inflated singletons and let off-topic ones (e.g. a Quora-meta question
    in a "stock investing" query) outscore real members of a large,
    genuinely on-topic cluster. See docs/JOURNEY.md.
    """
    semantic = df["positive_sim"].to_numpy() if "positive_sim" in df else df["relevance_score"].to_numpy()
    relevance = df["relevance_score"].to_numpy() if "relevance_score" in df else df["cheap_score"].to_numpy()
    raw_relevance = 0.6 * semantic + 0.4 * relevance
    cluster_mean_relevance = (
        pd.Series(raw_relevance, index=df.index).groupby(df["cluster_id"]).transform("mean").to_numpy()
    )

    base = 0.55 * semantic + 0.25 * relevance + 0.20 * cluster_mean_relevance
    if "verification_confidence" in df:
        v = df["verification_confidence"].to_numpy(dtype=np.float32)
        has_v = ~np.isnan(v)
        blended = np.where(has_v, 0.6 * base + 0.4 * np.nan_to_num(v), base)
        base = blended
    return pd.Series(np.clip(base, 0.0, 1.0), index=df.index)


def select_curated_set(
    df: pd.DataFrame,
    embeddings: np.ndarray | None,
    cluster_infos: list[ClusterInfo],
    cfg: SelectionCfg,
    max_examples: int,
) -> pd.DataFrame:
    if len(df) == 0 or max_examples <= 0:
        out = df.iloc[0:0].copy()
        for c in ("selection_rank", "separation_score", "selection_utility", "acceptance_reason"):
            out[c] = []
        return out

    # Hard quality gate BEFORE clustering-aware selection even starts: a
    # cluster that only survived on a shared generic word has no business
    # getting a guaranteed coverage slot just because it exists (see
    # SelectionCfg.min_cohesion_floor docstring).
    cohesion_ok = (df["cohesion_score"] >= cfg.min_cohesion_floor).to_numpy()

    # Second, narrower gate: a candidate with almost no lexical/phrase/
    # keyword corroboration is "semantic-only" -- only trust it if the
    # semantic score itself is genuinely strong, not merely "ambient"
    # similarity (see SelectionCfg.min_lexical_corroboration docstring).
    # Deliberately excludes `lexical_score` itself (BM25/TF-IDF, min-max
    # NORMALIZED WITHIN THIS CANDIDATE POOL) from the corroboration signal:
    # that normalization stretches even a weak incidental match into a
    # nontrivial-looking score, and BM25/TF-IDF incidental matches are
    # exactly the noise this gate exists to catch -- using it to corroborate
    # itself would be circular. `phrase_score`/`keyword_coverage` are real,
    # bounded hit fractions (not pool-relative), so they're trustworthy.
    if {"phrase_score", "keyword_coverage", "semantic_score"}.issubset(df.columns):
        lexical_corroboration = df["phrase_score"].to_numpy() + df["keyword_coverage"].to_numpy()
        semantic_only_ok = (
            (lexical_corroboration > cfg.min_lexical_corroboration)
            | (df["semantic_score"].to_numpy() >= cfg.semantic_only_confidence_bar)
        )
    else:
        semantic_only_ok = np.ones(len(df), dtype=bool)

    floor_mask = (cohesion_ok & semantic_only_ok).copy()
    if floor_mask.sum() == 0:
        floor_mask = cohesion_ok.copy()  # relax the corroboration gate first
    if floor_mask.sum() == 0:
        floor_mask[:] = True  # fail open entirely: below floor beats zero results
    df = df.iloc[floor_mask].reset_index(drop=True)
    if embeddings is not None and embeddings.shape[0] == len(floor_mask):
        embeddings = embeddings[floor_mask]

    n = len(df)
    max_examples = min(max_examples, n)
    has_emb = (
        embeddings is not None and embeddings.ndim == 2
        and embeddings.shape[0] == n and embeddings.shape[1] > 0
    )
    cohesion = df["cohesion_score"].to_numpy(dtype=np.float32)
    cluster_ids = df["cluster_id"].to_numpy()

    members_by_cluster: dict = {}
    for pos, cid in enumerate(cluster_ids):
        members_by_cluster.setdefault(cid, []).append(pos)
    for members in members_by_cluster.values():
        members.sort(key=lambda p: -cohesion[p])

    # Cluster visiting order for the coverage phase must be driven by how
    # RELEVANT that cluster's members are to the query (mean cohesion_score,
    # a per-utterance signal), not by the cluster's internal geometric
    # tightness (ClusterInfo.cohesion) -- a singleton HDBSCAN noise point is
    # trivially "cohesive" (cohesion=1.0, one point can't disagree with
    # itself) regardless of whether it's on-topic. Using internal tightness
    # here let off-topic singletons (e.g. a Quora-meta question) outrank a
    # large, genuinely on-topic cluster for an early coverage slot -- see
    # docs/JOURNEY.md, "cluster-priority must use query relevance".
    per_cluster_cap = max(1, int(np.ceil(cfg.per_cluster_cap_fraction * max_examples)))
    cluster_mean_relevance = {
        cid: float(np.mean(cohesion[members])) for cid, members in members_by_cluster.items()
    }
    cluster_priority = sorted(
        members_by_cluster.keys(),
        key=lambda cid: -(cluster_mean_relevance[cid] * np.log1p(len(members_by_cluster[cid]))),
    )

    # Dense integer cluster index per position, so the Phase-2 per-cluster
    # cap check can be a numpy fancy-index instead of a Python dict lookup
    # inside the hot loop (see perf note below).
    unique_clusters, cluster_idx_encoded = np.unique(cluster_ids, return_inverse=True)
    cluster_taken_arr = np.zeros(len(unique_clusters), dtype=np.int64)

    selected: list[int] = []
    selected_mask = np.zeros(n, dtype=bool)
    max_sim_to_selected = np.zeros(n, dtype=np.float32)
    meta: dict[int, dict] = {}

    def take(pos: int, reason: str) -> None:
        sep = float(1.0 - max_sim_to_selected[pos]) if has_emb else 1.0
        meta[pos] = {
            "separation_score": sep,
            "utility": float(cfg.cohesion_weight * cohesion[pos] + cfg.diversity_weight * sep),
            "reason": reason,
        }
        selected.append(pos)
        selected_mask[pos] = True
        cluster_taken_arr[cluster_idx_encoded[pos]] += 1
        if has_emb:
            sims = embeddings @ embeddings[pos]
            np.maximum(max_sim_to_selected, sims, out=max_sim_to_selected)

    # Phase 1 (spec §29 steps 1-4): guarantee at least one representative
    # per cluster, highest-cohesion member first, in cluster-priority order.
    for cid in cluster_priority:
        if len(selected) >= max_examples:
            break
        for pos in members_by_cluster[cid]:
            if not selected_mask[pos]:
                take(pos, "cluster coverage: highest-cohesion representative of a distinct subtopic")
                break

    # Phase 2 (spec §29 step 6, §30): greedy marginal-information-gain fill.
    # Vectorized: with max_examples up to ~1000 and candidate pools in the
    # thousands, a pure-Python "scan every remaining candidate" inner loop
    # (the original implementation) is O(n * max_examples) Python-level
    # iterations -- measured as a real contributor to wall-clock in the
    # Task 9 experiment sweep. Recomputing utility as one array expression
    # and using np.argmax to pick the winner keeps behavior identical
    # (argmax breaks ties by first occurrence, same as the original
    # `if utility > best_utility` strict-greater-than scan) while doing the
    # O(n) work in numpy instead of the Python interpreter.
    while len(selected) < max_examples:
        sim = max_sim_to_selected if has_emb else np.zeros(n, dtype=np.float32)
        utility = cfg.cohesion_weight * cohesion + cfg.diversity_weight * (1.0 - sim)
        under_cap = cluster_taken_arr[cluster_idx_encoded] < per_cluster_cap
        not_redundant = sim < cfg.redundancy_threshold
        eligible = (~selected_mask) & under_cap & not_redundant

        if eligible.any():
            best_pos = int(np.argmax(np.where(eligible, utility, -np.inf)))
            take(best_pos, "marginal information gain: strong relevance, adds new information vs. already-selected")
            continue

        # Every remaining candidate is either over its cluster's cap or
        # redundant. Relax the cluster cap (not the redundancy gate -- that
        # one stays hard) so budget doesn't go unused just because one
        # subtopic dominates the corpus.
        relaxed_eligible = (~selected_mask) & not_redundant
        if not relaxed_eligible.any():
            break
        best_pos = int(np.argmax(np.where(relaxed_eligible, utility, -np.inf)))
        take(best_pos, "marginal fill (cluster cap relaxed): remaining budget, no other cluster had eligible candidates")

    out = df.iloc[selected].copy()
    out["selection_rank"] = range(1, len(out) + 1)
    out["separation_score"] = [meta[p]["separation_score"] for p in selected]
    out["selection_utility"] = [meta[p]["utility"] for p in selected]
    out["acceptance_reason"] = [meta[p]["reason"] for p in selected]
    out["final_score"] = (
        cfg.cohesion_weight * out["cohesion_score"] + cfg.diversity_weight * out["separation_score"]
    )
    return out.reset_index(drop=True)
