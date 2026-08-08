"""Stage 8: deduplication (spec §22). Exact hash dedup first (cheap, exact),
then near-duplicate collapsing via embedding cosine similarity (falls back
to token-Jaccard when semantic is disabled, e.g. the lexical-only
baseline) so paraphrase clusters like "how do I close my account" / "how
can I close my account" don't each separately consume selection budget.

Runs AFTER semantic reduction, i.e. on a small candidate pool (hundreds to
a couple thousand rows), so an O(N^2) similarity matrix is cheap here even
though it would be infeasible on the full corpus.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from fallback_curator.config import DedupCfg


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def exact_dedup(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    df = df.copy()
    df["_hash"] = df["normalized_text"].map(lambda t: hashlib.sha1(t.encode()).hexdigest())
    sort_col = "relevance_score" if "relevance_score" in df else "cheap_score"
    df = df.sort_values(sort_col, ascending=False)
    before = len(df)
    df = df.drop_duplicates(subset="_hash", keep="first")
    n_removed = before - len(df)
    return df.drop(columns="_hash").reset_index(drop=True), n_removed


def _token_jaccard_matrix(texts: list[str]) -> np.ndarray:
    """Vectorized: binary term-presence matrix X (n x vocab), then
    intersection = X @ X.T (dot product of 0/1 rows counts shared terms)
    and union = |A| + |B| - intersection. A pure-Python nested loop over
    token-set pairs was the original implementation and is O(n^2) at the
    Python interpreter level -- fine for a few hundred rows, a real cost
    at the thousands-of-candidates pool sizes the `discovery` preset (or a
    larger corpus) can produce. This does the same O(n^2) pairwise work,
    but as sparse-matrix arithmetic in C instead of a Python loop."""
    n = len(texts)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)
    vec = CountVectorizer(token_pattern=r"(?u)\b\w+\b", binary=True, min_df=1)
    X = vec.fit_transform(texts)  # (n, vocab), 0/1
    intersection = (X @ X.T).toarray().astype(np.float32)
    sizes = np.asarray(X.sum(axis=1)).ravel().astype(np.float32)
    union = sizes[:, None] + sizes[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        mat = np.where(union > 0, intersection / union, 0.0).astype(np.float32)
    np.fill_diagonal(mat, 1.0)
    return mat


def near_dedup(
    df: pd.DataFrame, embeddings: np.ndarray | None, cfg: DedupCfg
) -> tuple[pd.DataFrame, dict, np.ndarray | None]:
    """Collapses near-duplicate rows into groups, keeping the
    highest-`relevance_score` representative per group. Adds
    `dedup_group_id` and `dedup_group_size` columns to the kept rows (both
    needed later for cluster-capacity accounting). Returns
    (deduped_df, stats, deduped_embeddings-aligned-to-deduped_df-or-None)."""
    n = len(df)
    if n <= 1:
        out = df.copy()
        out["dedup_group_id"] = range(len(out))
        out["dedup_group_size"] = 1
        return out, {"n_groups": len(out), "n_collapsed": 0, "method": "none"}, embeddings

    has_real_embeddings = embeddings is not None and embeddings.ndim == 2 and embeddings.shape == (n, embeddings.shape[1]) and embeddings.shape[1] > 0
    if has_real_embeddings:
        sim = embeddings @ embeddings.T
        threshold = cfg.near_dup_cosine_threshold
        method = "cosine"
    else:
        sim = _token_jaccard_matrix(df["normalized_text"].tolist())
        threshold = cfg.near_dup_token_jaccard_threshold
        method = "token_jaccard"

    uf = _UnionFind(n)
    ii, jj = np.where(np.triu(sim, k=1) >= threshold)
    for i, j in zip(ii.tolist(), jj.tolist()):
        uf.union(i, j)

    roots = np.array([uf.find(i) for i in range(n)])
    sort_col = "relevance_score" if "relevance_score" in df else "cheap_score"
    scores = df[sort_col].to_numpy()

    group_id_map: dict[int, int] = {}
    keep_positions = []
    group_sizes: dict[int, int] = {}
    for root in np.unique(roots):
        members = np.where(roots == root)[0]
        group_sizes[root] = len(members)
        best = members[np.argmax(scores[members])]
        keep_positions.append(best)
        group_id_map[root] = len(group_id_map)

    keep_positions = sorted(keep_positions, key=lambda p: -scores[p])
    out = df.iloc[keep_positions].copy()
    out["dedup_group_id"] = [group_id_map[roots[p]] for p in keep_positions]
    out["dedup_group_size"] = [group_sizes[roots[p]] for p in keep_positions]

    kept_embeddings = embeddings[keep_positions] if embeddings is not None and embeddings.shape[0] == n else None
    stats = {
        "n_groups": len(keep_positions), "n_collapsed": n - len(keep_positions), "method": method,
    }
    return out.reset_index(drop=True), stats, kept_embeddings
