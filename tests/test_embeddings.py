import numpy as np
import pytest

from fallback_curator.config import EmbeddingModelCfg
from fallback_curator.embeddings.base import (
    clear_provider_cache,
    get_embedding_provider,
    is_provider_cached,
    resolve_device,
)


def test_resolve_device_prefers_explicit_request():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("cuda") == "cuda"


def test_unknown_backend_raises_clear_error():
    cfg = EmbeddingModelCfg.model_construct(backend="not_a_real_backend", model="x")
    with pytest.raises(ValueError, match="Unknown embedding backend"):
        get_embedding_provider(cfg)


def test_provider_cache_reuses_instance_for_identical_config(monkeypatch):
    clear_provider_cache()

    class FakeProvider:
        instances = 0

        def __init__(self, cfg):
            FakeProvider.instances += 1
            self.cfg = cfg

        def embed(self, texts):
            return np.zeros((len(texts), 4), dtype=np.float32)

        @property
        def dim(self):
            return 4

    # Swap the real sentence-transformers backend module for a fake one --
    # get_embedding_provider() itself is exercised unmodified, so the cache
    # logic (not just the mock) is what's actually under test.
    monkeypatch.setitem(
        __import__("sys").modules,
        "fallback_curator.embeddings.sentence_transformers_provider",
        type("_M", (), {"SentenceTransformersProvider": FakeProvider}),
    )

    cfg = EmbeddingModelCfg(backend="sentence_transformers", model="fake-model-for-testing")
    assert not is_provider_cached(cfg)
    p1 = get_embedding_provider(cfg)
    p2 = get_embedding_provider(cfg)
    assert p1 is p2
    assert FakeProvider.instances == 1
    assert is_provider_cached(cfg)
    clear_provider_cache()


def test_provider_cache_distinguishes_different_configs(monkeypatch):
    clear_provider_cache()

    class FakeProvider:
        def __init__(self, cfg):
            self.cfg = cfg

        def embed(self, texts):
            return np.zeros((len(texts), 4), dtype=np.float32)

        @property
        def dim(self):
            return 4

    monkeypatch.setitem(
        __import__("sys").modules,
        "fallback_curator.embeddings.sentence_transformers_provider",
        type("_M", (), {"SentenceTransformersProvider": FakeProvider}),
    )

    cfg_a = EmbeddingModelCfg(backend="sentence_transformers", model="model-a")
    cfg_b = EmbeddingModelCfg(backend="sentence_transformers", model="model-b")
    p_a = get_embedding_provider(cfg_a)
    p_b = get_embedding_provider(cfg_b)
    assert p_a is not p_b
    clear_provider_cache()


# --------------------------------------------------------------------------
# Real integration test with an actual (tiny) model -- skipped automatically
# if sentence-transformers isn't installed (pip install fallback-curator[embeddings]).
# --------------------------------------------------------------------------

sentence_transformers = pytest.importorskip("sentence_transformers", reason="pip install fallback-curator[embeddings]")


@pytest.mark.integration
def test_real_sentence_transformers_embedding_shape_and_normalization():
    clear_provider_cache()
    cfg = EmbeddingModelCfg(
        backend="sentence_transformers", model="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu", batch_size=8, normalize=True,
    )
    provider = get_embedding_provider(cfg)
    vecs = provider.embed(["close my account", "what is the weather today"])
    assert vecs.shape == (2, provider.dim)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)
    # near-duplicate phrasing should score higher than an unrelated sentence
    close_pair = float(vecs[0] @ provider.embed(["how do i close my savings account"])[0])
    unrelated_pair = float(vecs[0] @ vecs[1])
    assert close_pair > unrelated_pair
    clear_provider_cache()
