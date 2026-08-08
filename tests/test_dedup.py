import numpy as np
import pandas as pd

from fallback_curator.config import DedupCfg
from fallback_curator.pipeline.dedup import _token_jaccard_matrix, exact_dedup, near_dedup


def _brute_force_jaccard(texts):
    token_sets = [set(t.split()) for t in texts]
    n = len(texts)
    mat = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = token_sets[i], token_sets[j]
            union = len(a | b)
            mat[i, j] = mat[j, i] = (len(a & b) / union) if union else 0.0
    return mat


def test_token_jaccard_matrix_matches_brute_force():
    texts = ["close my account", "close my savings account", "what is apr", "completely different text"]
    assert np.allclose(_token_jaccard_matrix(texts), _brute_force_jaccard(texts))


def test_token_jaccard_matrix_empty():
    assert _token_jaccard_matrix([]).shape == (0, 0)


def test_exact_dedup_keeps_highest_scoring_duplicate():
    df = pd.DataFrame({
        "normalized_text": ["close my account", "close my account", "open an account"],
        "utterance_id": ["a", "b", "c"],
        "relevance_score": [0.5, 0.9, 0.3],
    })
    out, n_removed = exact_dedup(df)
    assert n_removed == 1
    assert set(out["utterance_id"]) == {"b", "c"}


def test_near_dedup_collapses_similar_rows_keeping_best_score():
    df = pd.DataFrame({
        "utterance_id": ["a", "b", "c"],
        "utterance_text": ["x", "y", "z"],
        "normalized_text": ["how do i close my account", "how can i close my account", "completely unrelated text"],
        "relevance_score": [0.4, 0.9, 0.5],
    })
    out, stats, _emb = near_dedup(df, None, DedupCfg(near_dup_token_jaccard_threshold=0.5))
    assert stats["method"] == "token_jaccard"
    assert len(out) == 2  # a/b collapsed into one group
    assert "b" in set(out["utterance_id"])  # higher score kept
    assert "a" not in set(out["utterance_id"])


def test_near_dedup_single_row_noop():
    df = pd.DataFrame({"utterance_id": ["a"], "utterance_text": ["x"], "normalized_text": ["x"], "relevance_score": [0.5]})
    out, stats, _emb = near_dedup(df, None, DedupCfg())
    assert len(out) == 1
    assert stats["n_collapsed"] == 0
