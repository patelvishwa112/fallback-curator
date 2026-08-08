import numpy as np
import pandas as pd

from fallback_curator.config import ClusteringCfg
from fallback_curator.pipeline.clustering import _cohesion, _dominant_keywords, cluster_candidates


def _unit_rows(vecs):
    v = np.array(vecs, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_cohesion_identical_vectors_is_one():
    v = _unit_rows([[1, 0], [1, 0], [1, 0]])
    assert abs(_cohesion(v) - 1.0) < 1e-6


def test_cohesion_single_vector_is_one():
    assert _cohesion(np.array([[1.0, 0.0]])) == 1.0


def test_cohesion_orthogonal_vectors_is_less_than_identical():
    # Cohesion is mean-cosine-to-CENTROID, not pairwise similarity -- two
    # orthogonal unit vectors' centroid sits at 45 degrees from both, so
    # cohesion is cos(45 deg) ~= 0.707, not ~0. It's still meaningfully
    # lower than identical vectors' 1.0, which is the property that matters
    # for cluster-quality comparisons.
    orthogonal = _cohesion(_unit_rows([[1, 0], [0, 1]]))
    identical = _cohesion(_unit_rows([[1, 0], [1, 0]]))
    assert orthogonal < identical
    assert abs(orthogonal - (2 ** 0.5 / 2)) < 1e-3


def test_cohesion_antipodal_vectors_is_near_zero():
    v = _unit_rows([[1, 0], [-1, 0]])
    assert _cohesion(v) < 0.05


def test_dominant_keywords_picks_frequent_content_words():
    texts = ["close my savings account", "close my checking account", "how do i close an account"]
    kws = _dominant_keywords(texts, top_n=3)
    assert "close" in kws
    assert "account" in kws


def test_dominant_keywords_empty_input():
    assert _dominant_keywords([]) == []


def test_cluster_candidates_small_pool_is_singleton_fallback():
    n = 3
    df = pd.DataFrame({
        "utterance_id": [f"q{i}" for i in range(n)],
        "utterance_text": [f"text {i}" for i in range(n)],
        "normalized_text": [f"text {i}" for i in range(n)],
    })
    emb = _unit_rows([[1, 0], [0, 1], [1, 1]])
    out, infos = cluster_candidates(df, emb, ClusteringCfg(min_cluster_size=5))
    assert len(infos) == n  # below min_cluster_size -> every row its own cluster
    assert set(out["cluster_id"]) == set(range(n))


def test_cluster_candidates_no_embeddings_fails_open_to_singletons():
    n = 5
    df = pd.DataFrame({
        "utterance_id": [f"q{i}" for i in range(n)],
        "utterance_text": [f"text {i}" for i in range(n)],
        "normalized_text": [f"text {i}" for i in range(n)],
    })
    zero_width = np.zeros((n, 0))
    out, infos = cluster_candidates(df, zero_width, ClusteringCfg(min_cluster_size=2))
    assert len(infos) == n
    assert len(out) == n


def test_cluster_candidates_empty_input():
    df = pd.DataFrame(columns=["utterance_id", "utterance_text", "normalized_text"])
    out, infos = cluster_candidates(df, np.zeros((0, 4)), ClusteringCfg())
    assert len(out) == 0
    assert infos == []
