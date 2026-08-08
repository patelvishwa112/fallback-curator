import pandas as pd

from fallback_curator.config import HybridCfg
from fallback_curator.pipeline.hybrid import hybrid_score


def test_hybrid_score_is_weighted_sum():
    df = pd.DataFrame({
        "lexical_score": [1.0, 0.0],
        "semantic_score": [0.0, 1.0],
        "phrase_score": [0.0, 0.0],
        "keyword_coverage": [0.0, 0.0],
    })
    cfg = HybridCfg(weight_lexical=0.3, weight_semantic=0.7, weight_phrase=0.0, weight_coverage=0.0)
    out = hybrid_score(df, cfg)
    assert abs(out.iloc[0]["relevance_score"] - 0.3) < 1e-9 or abs(out.iloc[1]["relevance_score"] - 0.3) < 1e-9


def test_hybrid_score_sorts_descending():
    df = pd.DataFrame({
        "lexical_score": [0.1, 0.9, 0.5],
        "semantic_score": [0.1, 0.9, 0.5],
        "phrase_score": [0.0, 0.0, 0.0],
        "keyword_coverage": [0.0, 0.0, 0.0],
    })
    out = hybrid_score(df, HybridCfg())
    assert list(out["relevance_score"]) == sorted(out["relevance_score"], reverse=True)


def test_hybrid_score_missing_semantic_defaults_to_zero_contribution():
    df = pd.DataFrame({
        "lexical_score": [0.5], "phrase_score": [0.0], "keyword_coverage": [0.0],
    })
    cfg = HybridCfg(weight_lexical=0.5, weight_semantic=0.5, weight_phrase=0.0, weight_coverage=0.0)
    out = hybrid_score(df, cfg)
    assert abs(out.iloc[0]["relevance_score"] - 0.25) < 1e-9
