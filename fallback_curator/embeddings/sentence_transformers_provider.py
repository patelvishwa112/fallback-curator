"""Embedding backend using the `sentence-transformers` library -- the
easiest path for the large majority of published embedding models (BGE,
GTE, E5, jina-embeddings, all-MiniLM, ...). Requires the `embeddings`
extra: `pip install fallback-curator[embeddings]`.
"""
from __future__ import annotations

import numpy as np

from fallback_curator.config import EmbeddingModelCfg
from fallback_curator.embeddings.base import resolve_device


class SentenceTransformersProvider:
    def __init__(self, cfg: EmbeddingModelCfg):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is required for "
                "models.embedding.backend='sentence_transformers'. "
                "Install with: pip install fallback-curator[embeddings]"
            ) from e

        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.model = SentenceTransformer(
            cfg.model,
            device=self.device,
            trust_remote_code=cfg.trust_remote_code,
            **cfg.model_kwargs,
        )
        if cfg.max_length:
            self.model.max_seq_length = cfg.max_length

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self.model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            normalize_embeddings=self.cfg.normalize,
            convert_to_numpy=True,
            **self.cfg.encode_kwargs,
        )
        return np.asarray(vecs, dtype=np.float32)

    @property
    def dim(self) -> int:
        # sentence-transformers>=5 renamed this method; support both since
        # we only pin >=3.0.
        if hasattr(self.model, "get_embedding_dimension"):
            return self.model.get_embedding_dimension()
        return self.model.get_sentence_embedding_dimension()
