"""Embedding backend using raw `transformers` (`AutoModel` + `AutoTokenizer`
+ manual pooling) -- for models with no sentence-transformers wrapper, or
when you want direct control over tokenization/pooling. Requires the
`embeddings` extra: `pip install fallback-curator[embeddings]`.
"""
from __future__ import annotations

import numpy as np

from fallback_curator.config import EmbeddingModelCfg
from fallback_curator.embeddings.base import resolve_device

_DEFAULT_MAX_LENGTH = 256


class TransformersProvider:
    def __init__(self, cfg: EmbeddingModelCfg):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "transformers + torch are required for "
                "models.embedding.backend='transformers'. "
                "Install with: pip install fallback-curator[embeddings]"
            ) from e

        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.model, trust_remote_code=cfg.trust_remote_code, **cfg.tokenizer_kwargs
        )
        self.model = AutoModel.from_pretrained(
            cfg.model, trust_remote_code=cfg.trust_remote_code, **cfg.model_kwargs
        ).to(self.device)
        self.model.eval()
        self._torch = torch

    def _pool(self, last_hidden_state, attention_mask):
        if self.cfg.pooling == "cls":
            return last_hidden_state[:, 0]
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).to(last_hidden_state.dtype)
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def embed(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        max_length = self.cfg.max_length or _DEFAULT_MAX_LENGTH
        all_vecs = []
        for start in range(0, len(texts), self.cfg.batch_size):
            batch = texts[start : start + self.cfg.batch_size]
            encoded = self.tokenizer(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                out = self.model(**encoded)
            pooled = self._pool(out.last_hidden_state, encoded["attention_mask"])
            if self.cfg.normalize:
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            all_vecs.append(pooled.cpu().numpy())
        return np.concatenate(all_vecs, axis=0).astype(np.float32)

    @property
    def dim(self) -> int:
        return self.model.config.hidden_size
