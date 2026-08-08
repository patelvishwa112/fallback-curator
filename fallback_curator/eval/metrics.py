"""IR + diversity metrics for grading a curation run against held-out
ground truth (spec §55). Plain functions over lists/sets/arrays, no DB/
DataFrame coupling, so each is unit-testable in isolation.
"""
from __future__ import annotations

import math

import numpy as np


def precision_at_k(returned: list[str], relevant: set[str], k: int) -> float:
    top = returned[:k]
    if not top:
        return 0.0
    return sum(1 for q in top if q in relevant) / len(top)


def recall_at_k(returned: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return float("nan")
    top = set(returned[:k])
    return len(top & relevant) / len(relevant)


def average_precision(returned: list[str], relevant: set[str]) -> float:
    """Standard AP = (1/|relevant|) * sum of precision@k at each rank a
    relevant item is found. Dividing by the full |relevant| (not just
    hits) is deliberate -- it penalizes missing relevant docs, not just
    ranking the found ones well."""
    if not relevant:
        return float("nan")
    hits, precisions = 0, []
    for i, q in enumerate(returned, start=1):
        if q in relevant:
            hits += 1
            precisions.append(hits / i)
    return sum(precisions) / len(relevant)


def f1(precision: float, recall: float) -> float:
    if math.isnan(precision) or math.isnan(recall):
        return float("nan")
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def distinct_cluster_count(cluster_ids: list) -> int:
    return len(set(cluster_ids))


def diversity_ratio(cluster_ids: list) -> float:
    """distinct clusters / n selected -- 1.0 means every selected item is
    its own subtopic, low values mean the set is dominated by one cluster
    (spec §28's "200 paraphrases of the same sentence" failure)."""
    if not cluster_ids:
        return float("nan")
    return len(set(cluster_ids)) / len(cluster_ids)


def mean_pairwise_similarity(embeddings: np.ndarray) -> float:
    """Redundancy proxy: mean cosine similarity across all pairs in the
    selected set (embeddings must already be unit-normalized). High values
    mean the selection is full of near-paraphrases."""
    n = embeddings.shape[0]
    if n < 2:
        return float("nan")
    sims = embeddings @ embeddings.T
    iu = np.triu_indices(n, k=1)
    return float(sims[iu].mean())


def near_duplicate_rate(embeddings: np.ndarray, threshold: float = 0.95) -> float:
    n = embeddings.shape[0]
    if n < 2:
        return 0.0
    sims = embeddings @ embeddings.T
    iu = np.triu_indices(n, k=1)
    pairs = sims[iu]
    return float((pairs >= threshold).mean())


def funnel_reduction_ratios(funnel: list) -> list[dict]:
    """`funnel` is a list of pipeline.FunnelStep (or dicts with stage/
    count). Returns each step's absolute count and reduction ratio vs. the
    previous step -- the "10,000,000 -> 250,000 (2.5%)" story spec §13/§50
    wants to be able to tell."""
    out = []
    prev = None
    for step in funnel:
        stage = step.stage if hasattr(step, "stage") else step["stage"]
        count = step.count if hasattr(step, "count") else step["count"]
        seconds = step.seconds if hasattr(step, "seconds") else step.get("seconds", 0.0)
        ratio = (count / prev) if prev else 1.0
        out.append({"stage": stage, "count": count, "seconds": seconds, "fraction_of_previous": ratio})
        prev = count
    return out
