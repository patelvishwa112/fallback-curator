"""Embedding provider protocol + factory. This is the ONLY place the rest
of the pipeline is allowed to know an embedding model exists -- every
other module just calls `provider.embed(texts) -> np.ndarray` (spec's
Stage 5-6: candidate-only embedding generation, whichever model that is).

Swapping models is a config change (`models.embedding.*` in your YAML),
never a code change -- see docs/MODELS.md.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from fallback_curator.config import EmbeddingModelCfg


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Anything with this shape works as an embedding provider -- write
    your own (e.g. to call a hosted embeddings API) without inheriting
    from anything, as long as `embed()` returns unit-normalized-if-you-
    asked-for-it float32 vectors in the same row order as the input."""

    def embed(self, texts: list[str]) -> np.ndarray: ...

    @property
    def dim(self) -> int: ...


_PROVIDER_CACHE: dict[str, EmbeddingProvider] = {}


def get_embedding_provider(cfg: EmbeddingModelCfg) -> EmbeddingProvider:
    """Factory + process-local cache keyed by config -- repeated calls
    with an identical config reuse the already-loaded model instead of
    reloading it (model load is the expensive, one-time part; this
    matters a lot for a long-running UI server or eval harness that
    calls this once per analyst query)."""
    key = cfg.model_dump_json()
    if key in _PROVIDER_CACHE:
        return _PROVIDER_CACHE[key]

    if cfg.backend == "sentence_transformers":
        from fallback_curator.embeddings.sentence_transformers_provider import (
            SentenceTransformersProvider,
        )

        provider: EmbeddingProvider = SentenceTransformersProvider(cfg)
    elif cfg.backend == "transformers":
        from fallback_curator.embeddings.transformers_provider import TransformersProvider

        provider = TransformersProvider(cfg)
    else:
        raise ValueError(f"Unknown embedding backend: {cfg.backend!r}")

    _PROVIDER_CACHE[key] = provider
    return provider


def is_provider_cached(cfg: EmbeddingModelCfg) -> bool:
    """Whether `get_embedding_provider(cfg)` would return an already-
    loaded instance -- used to separate one-time model-load cost from
    per-call encode cost in telemetry (see pipeline/semantic.py)."""
    return cfg.model_dump_json() in _PROVIDER_CACHE


def clear_provider_cache() -> None:
    """Mainly for tests -- forces the next get_embedding_provider() call
    to construct fresh instances instead of reusing cached ones."""
    _PROVIDER_CACHE.clear()


def resolve_device(requested: str | None) -> str:
    """cuda > mps > cpu, unless the user pinned one explicitly."""
    if requested:
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"
