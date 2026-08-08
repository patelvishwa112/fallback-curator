"""Stage 9: clustering for subtopic discovery + diversity control (spec
§23-24). Runs on the small, deduped candidate pool (typically hundreds to
a couple thousand rows) that survived lexical retrieval + semantic
reduction + dedup -- HDBSCAN on the full corpus would defeat the whole
"cheap-first" architecture, but at this scale it's fast.

HDBSCAN noise points (label -1, "doesn't have 5+ close neighbors") are
NOT dropped: each becomes its own singleton cluster. A rare, on-topic
phrasing that survived every earlier filter is exactly the kind of
diversity spec §26 wants selection to reward, not something to discard for
failing to have peers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from fallback_curator.config import ClusteringCfg


@dataclass
class ClusterInfo:
    cluster_id: int
    size: int
    representative_examples: list[str]
    dominant_keywords: list[str]
    cohesion: float
    is_noise_singleton: bool


def _cohesion(member_vecs: np.ndarray) -> float:
    if len(member_vecs) < 2:
        return 1.0
    c = member_vecs.mean(axis=0)
    norm = np.linalg.norm(c)
    if norm < 1e-9:
        return 0.0
    c = c / norm
    n = member_vecs / (np.linalg.norm(member_vecs, axis=1, keepdims=True) + 1e-9)
    return float((n @ c).mean())


def _dominant_keywords(texts: list[str], top_n: int = 6) -> list[str]:
    if not texts:
        return []
    try:
        vec = CountVectorizer(token_pattern=r"(?u)\b\w+\b", stop_words="english", max_features=2000)
        X = vec.fit_transform(texts)
        counts = np.asarray(X.sum(axis=0)).ravel()
        top_idx = np.argsort(-counts)[:top_n]
        terms = np.array(vec.get_feature_names_out())[top_idx]
        return [t for t in terms.tolist() if counts[np.where(np.array(vec.get_feature_names_out()) == t)[0][0]] > 0]
    except ValueError:
        return []


def cluster_candidates(
    df: pd.DataFrame, embeddings: np.ndarray, cfg: ClusteringCfg
) -> tuple[pd.DataFrame, list[ClusterInfo]]:
    out = df.copy()
    n = len(out)
    if n == 0:
        out["cluster_id"] = []
        return out, []
    no_embeddings = embeddings is None or embeddings.ndim < 2 or embeddings.shape[1] == 0
    if cfg.algorithm == "none" or no_embeddings or n < max(cfg.min_cluster_size, 3):
        out["cluster_id"] = list(range(n))  # every candidate its own cluster
        infos = [
            ClusterInfo(i, 1, [out.iloc[i]["utterance_text"]], [], 1.0, True) for i in range(n)
        ]
        return out, infos

    space = embeddings
    if cfg.use_umap and n >= cfg.umap_min_candidates:
        import umap

        n_neighbors = min(cfg.umap_n_neighbors, n - 1)
        reducer = umap.UMAP(
            n_neighbors=n_neighbors, n_components=min(cfg.umap_n_components, n - 2),
            min_dist=0.0, metric="cosine", random_state=42,
        )
        space = reducer.fit_transform(embeddings)

    import hdbscan

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=cfg.min_cluster_size, min_samples=cfg.min_samples, metric="euclidean",
    )
    labels = clusterer.fit_predict(space)

    # renumber noise points as unique singleton clusters
    next_id = int(labels.max()) + 1 if (labels >= 0).any() else 0
    final_labels = labels.copy()
    noise_singleton = np.zeros(n, dtype=bool)
    for i in np.where(labels == -1)[0]:
        final_labels[i] = next_id
        noise_singleton[i] = True
        next_id += 1
    out["cluster_id"] = final_labels

    infos = []
    for cid in np.unique(final_labels):
        member_mask = final_labels == cid
        member_idx = np.where(member_mask)[0]
        member_texts = out.iloc[member_idx]["utterance_text"].tolist()
        member_norm_texts = out.iloc[member_idx]["normalized_text"].tolist()
        member_emb = embeddings[member_idx] if embeddings.shape[0] == n else np.zeros((len(member_idx), 0))
        is_singleton = bool(noise_singleton[member_idx[0]]) if len(member_idx) == 1 else False

        if member_emb.shape[1] > 0 and len(member_idx) > 1:
            centroid = member_emb.mean(axis=0)
            sims = member_emb @ centroid / (np.linalg.norm(centroid) + 1e-9)
            rep_order = np.argsort(-sims)[:3]
        else:
            rep_order = list(range(min(3, len(member_idx))))
        reps = [member_texts[i] for i in rep_order]

        infos.append(
            ClusterInfo(
                cluster_id=int(cid),
                size=len(member_idx),
                representative_examples=reps,
                dominant_keywords=_dominant_keywords(member_norm_texts),
                cohesion=_cohesion(member_emb) if member_emb.shape[1] > 0 else 1.0,
                is_noise_singleton=is_singleton,
            )
        )
    infos.sort(key=lambda c: -c.size)
    return out, infos
