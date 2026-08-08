"""Stages 5-7: embed the CANDIDATE SET ONLY (never the full corpus, spec
§16-18), multi-prototype semantic retrieval (§19-20), contrastive negative
scoring (§46-47), hybrid lexical+semantic scoring (§21).

Talks to whichever embedding model your config points at through the
`EmbeddingProvider` abstraction (`fallback_curator.embeddings`) --
sentence-transformers or raw transformers, any model name, your own
kwargs. This module never imports a specific model.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fallback_curator.config import EmbeddingModelCfg, QueryProfile, SemanticCfg
from fallback_curator.embeddings import get_embedding_provider, is_provider_cached


def embed_texts(texts: list[str], cfg: EmbeddingModelCfg) -> tuple[np.ndarray, dict]:
    """Returns (embeddings, telemetry). `model_load_seconds` is only
    nonzero on the first call for a given config (the provider cache in
    `fallback_curator.embeddings` keeps the model resident across calls),
    so cost-model measurements aren't contaminated by one-time load cost."""
    if not texts:
        return np.zeros((0, 1), dtype=np.float32), {"n": 0, "seconds": 0.0, "model_load_seconds": 0.0}

    was_cached = is_provider_cached(cfg)
    t_load0 = time.time()
    provider = get_embedding_provider(cfg)
    model_load_seconds = 0.0 if was_cached else (time.time() - t_load0)

    t0 = time.time()
    vecs = provider.embed(texts)
    elapsed = time.time() - t0
    return vecs, {
        "n": len(texts),
        "seconds": elapsed,
        "model_load_seconds": model_load_seconds,
        "throughput_per_sec": len(texts) / elapsed if elapsed > 0 else 0.0,
        "model": cfg.model,
        "backend": cfg.backend,
    }


@dataclass
class Prototypes:
    names: list[str] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    embeddings: np.ndarray = field(default_factory=lambda: np.zeros((0, 1), dtype=np.float32))


def build_prototypes(
    profile: QueryProfile, embedding_cfg: EmbeddingModelCfg, kind: str = "positive"
) -> tuple[Prototypes, dict]:
    """`kind="positive"`: intent + description (+ topic fallback) + every
    synthetic/positive example, each its own prototype (spec §20: one
    embedding usually can't represent the full intent). `kind="negative"`:
    negative_examples only."""
    names, texts = [], []
    if kind == "positive":
        if profile.intent:
            names.append("intent"); texts.append(profile.intent)
        if profile.description:
            names.append("description"); texts.append(profile.description)
        if not names and profile.topic:
            names.append("topic"); texts.append(profile.topic)
        for i, s in enumerate(profile.synthetic_examples):
            names.append(f"synthetic_{i}"); texts.append(s)
        for i, s in enumerate(profile.positive_examples):
            names.append(f"positive_{i}"); texts.append(s)
    elif kind == "negative":
        for i, s in enumerate(profile.negative_examples):
            names.append(f"negative_{i}"); texts.append(s)
    else:
        raise ValueError(kind)

    embeddings, tel = embed_texts(texts, embedding_cfg)
    return Prototypes(names=names, texts=texts, embeddings=embeddings), tel


def score_against_prototypes(
    candidate_embeddings: np.ndarray,
    positive: Prototypes,
    negative: Prototypes,
    cfg: SemanticCfg,
) -> dict[str, np.ndarray]:
    n = candidate_embeddings.shape[0]
    if positive.embeddings.shape[0] == 0 or n == 0:
        z = np.zeros(n, dtype=np.float32)
        return {"semantic_score": z, "positive_sim": z, "negative_sim": z, "contrastive_score": z}

    sims = candidate_embeddings @ positive.embeddings.T  # (N, P) -- cosine, both sides unit-norm
    if cfg.prototype_aggregation == "max":
        pos_sim = sims.max(axis=1)
    else:
        k = min(cfg.prototype_topk, sims.shape[1])
        top = np.sort(sims, axis=1)[:, -k:]
        pos_sim = top.mean(axis=1)

    neg_sim = np.zeros(n, dtype=np.float32)
    if negative.embeddings.shape[0] > 0:
        neg_sims = candidate_embeddings @ negative.embeddings.T
        neg_sim = neg_sims.max(axis=1)

    contrastive = pos_sim - neg_sim
    if cfg.use_contrastive and negative.embeddings.shape[0] > 0:
        semantic_score = (1 - cfg.contrastive_weight) * pos_sim + cfg.contrastive_weight * contrastive
    else:
        semantic_score = pos_sim
    return {
        "semantic_score": semantic_score.astype(np.float32),
        "positive_sim": pos_sim.astype(np.float32),
        "negative_sim": neg_sim.astype(np.float32),
        "contrastive_score": contrastive.astype(np.float32),
    }


@dataclass
class SemanticResult:
    candidates: pd.DataFrame
    candidate_embeddings: np.ndarray
    telemetry: dict


def semantic_enrich(
    candidates: pd.DataFrame, profile: QueryProfile, cfg: SemanticCfg, embedding_cfg: EmbeddingModelCfg,
) -> SemanticResult:
    """Stage 5+6: embed exactly the rows in `candidates` (already reduced
    by the lexical stage), then score them against multi-prototype
    positive/negative embeddings. This is the ONLY place embeddings get
    generated for historical utterances in the whole pipeline."""
    if not cfg.enabled or len(candidates) == 0:
        out = candidates.copy()
        for col in ("semantic_score", "positive_sim", "negative_sim", "contrastive_score"):
            out[col] = 0.0
        return SemanticResult(out, np.zeros((len(candidates), 0)), {"skipped": True, "n_embedded": 0})

    texts = candidates["normalized_text"].tolist()
    cand_emb, embed_tel = embed_texts(texts, embedding_cfg)

    positive, pos_tel = build_prototypes(profile, embedding_cfg, kind="positive")
    negative, neg_tel = build_prototypes(profile, embedding_cfg, kind="negative")

    scores = score_against_prototypes(cand_emb, positive, negative, cfg)
    out = candidates.copy()
    for k, v in scores.items():
        out[k] = v

    telemetry = {
        "skipped": False,
        "n_embedded": len(texts),
        "embed_seconds": embed_tel["seconds"],
        "model_load_seconds": embed_tel.get("model_load_seconds", 0.0),
        "throughput_per_sec": embed_tel.get("throughput_per_sec"),
        "model": embed_tel.get("model"),
        "backend": embed_tel.get("backend"),
        "n_positive_prototypes": len(positive.texts),
        "n_negative_prototypes": len(negative.texts),
        "prototype_names": positive.names,
        "prototype_embed_seconds": pos_tel["seconds"] + neg_tel["seconds"],
    }
    return SemanticResult(out, cand_emb, telemetry)


def reduce_by_semantic(result: SemanticResult, cfg: SemanticCfg) -> SemanticResult:
    """Stage 6's own reduction, downstream of Stage 4's lexical reduction.

    The threshold is PERCENTILE-based (relative to this query's own
    candidate pool) by default, with `similarity_threshold` as a low
    absolute sanity backstop only -- not the primary gate. A fixed
    absolute cosine cutoff doesn't generalize across topics or models: the
    "ambient" similarity ceiling for genuinely relevant utterances varies
    a lot by topic and by embedding model. See docs/JOURNEY.md.
    """
    df = result.candidates
    if not cfg.enabled or len(df) == 0:
        return result
    scores = df["semantic_score"].to_numpy()
    if cfg.use_percentile_reduction:
        percentile_threshold = float(np.percentile(scores, cfg.semantic_top_percentile))
        threshold = min(cfg.similarity_threshold, percentile_threshold)
    else:
        threshold = cfg.similarity_threshold
    mask = scores >= threshold
    kept = df[mask].sort_values("semantic_score", ascending=False)
    if len(kept) > cfg.semantic_top_k:
        kept = kept.head(cfg.semantic_top_k)
    elif len(kept) == 0:
        kept = df.sort_values("semantic_score", ascending=False).head(cfg.semantic_top_k)
    kept_idx = kept.index
    kept_pos = [df.index.get_loc(i) for i in kept_idx]
    new_emb = result.candidate_embeddings[kept_pos] if result.candidate_embeddings.shape[0] else result.candidate_embeddings
    return SemanticResult(kept.reset_index(drop=True), new_emb, result.telemetry)
