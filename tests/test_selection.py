import numpy as np
import pandas as pd

from fallback_curator.config import SelectionCfg
from fallback_curator.pipeline.clustering import ClusterInfo
from fallback_curator.pipeline.selection import compute_cohesion_scores, select_curated_set


def _unit(vec):
    v = np.array(vec, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_select_curated_set_respects_max_examples():
    n = 20
    df = pd.DataFrame({
        "utterance_id": [f"q{i}" for i in range(n)],
        "utterance_text": [f"text {i}" for i in range(n)],
        "cluster_id": list(range(n)),  # every row its own cluster
        "cohesion_score": np.linspace(0.9, 0.5, n),
        "lexical_score": np.full(n, 0.5),
        "phrase_score": np.full(n, 0.5),
        "keyword_coverage": np.full(n, 0.5),
        "semantic_score": np.full(n, 0.5),
    })
    infos = [ClusterInfo(i, 1, [f"text {i}"], [], 1.0, True) for i in range(n)]
    out = select_curated_set(df, None, infos, SelectionCfg(min_cohesion_floor=0.0), max_examples=5)
    assert len(out) == 5


def test_select_curated_set_prefers_relevant_large_cluster_over_offtopic_singleton():
    # Regression test for docs/JOURNEY.md's cluster-priority finding: a trivially
    # "cohesive" (cohesion=1.0) off-topic singleton must not outrank a large,
    # genuinely relevant cluster.
    rows = []
    cohesion = []
    # cluster 0: 5 members, genuinely relevant (high cohesion_score)
    for i in range(5):
        rows.append({"utterance_id": f"good{i}", "utterance_text": f"good {i}", "cluster_id": 0})
        cohesion.append(0.75)
    # cluster 1: 1 off-topic singleton member, lower relevance
    rows.append({"utterance_id": "bad0", "utterance_text": "bad", "cluster_id": 1})
    cohesion.append(0.35)

    df = pd.DataFrame(rows)
    df["cohesion_score"] = cohesion
    for c in ("lexical_score", "phrase_score", "keyword_coverage", "semantic_score"):
        df[c] = 0.5

    infos = [
        ClusterInfo(0, 5, ["good 0"], [], cohesion=0.6, is_noise_singleton=False),
        ClusterInfo(1, 1, ["bad"], [], cohesion=1.0, is_noise_singleton=True),  # trivially "cohesive"
    ]
    out = select_curated_set(df, None, infos, SelectionCfg(min_cohesion_floor=0.0), max_examples=1)
    assert out.iloc[0]["utterance_id"] == "good0"


def test_min_cohesion_floor_excludes_low_relevance_candidates():
    df = pd.DataFrame({
        "utterance_id": ["a", "b"], "utterance_text": ["a", "b"], "cluster_id": [0, 1],
        "cohesion_score": [0.9, 0.1],
        "lexical_score": [0.5, 0.5], "phrase_score": [0.5, 0.5],
        "keyword_coverage": [0.5, 0.5], "semantic_score": [0.5, 0.5],
    })
    infos = [ClusterInfo(0, 1, ["a"], [], 1.0, True), ClusterInfo(1, 1, ["b"], [], 1.0, True)]
    out = select_curated_set(df, None, infos, SelectionCfg(min_cohesion_floor=0.5), max_examples=2)
    assert set(out["utterance_id"]) == {"a"}


def test_semantic_only_candidate_needs_high_confidence_bar():
    # Regression test for findings.md 0.6: a candidate with no lexical/
    # phrase/keyword corroboration and only middling semantic score must be
    # excluded even if cohesion clears the floor; one with a strong semantic
    # score clears the higher bar.
    df = pd.DataFrame({
        "utterance_id": ["weak_semantic_only", "strong_semantic_only", "lexically_corroborated"],
        "utterance_text": ["x", "y", "z"],
        "cluster_id": [0, 1, 2],
        "cohesion_score": [0.5, 0.5, 0.5],
        "lexical_score": [0.9, 0.9, 0.9],  # deliberately high but must be IGNORED by the gate
        "phrase_score": [0.0, 0.0, 0.3],
        "keyword_coverage": [0.0, 0.0, 0.0],
        "semantic_score": [0.5, 0.8, 0.5],
    })
    infos = [ClusterInfo(i, 1, ["x"], [], 1.0, True) for i in range(3)]
    cfg = SelectionCfg(min_cohesion_floor=0.4, min_lexical_corroboration=0.05, semantic_only_confidence_bar=0.65)
    out = select_curated_set(df, None, infos, cfg, max_examples=3)
    kept = set(out["utterance_id"])
    assert "weak_semantic_only" not in kept
    assert "strong_semantic_only" in kept
    assert "lexically_corroborated" in kept


def test_select_curated_set_empty_input():
    df = pd.DataFrame(columns=["utterance_id", "utterance_text", "cluster_id", "cohesion_score"])
    out = select_curated_set(df, None, [], SelectionCfg(), max_examples=10)
    assert len(out) == 0


def test_compute_cohesion_scores_in_unit_range():
    df = pd.DataFrame({
        "cluster_id": [0, 0, 1],
        "positive_sim": [0.9, 0.8, 0.1],
        "relevance_score": [0.9, 0.8, 0.1],
    })
    infos = [ClusterInfo(0, 2, [], [], 0.9, False), ClusterInfo(1, 1, [], [], 1.0, True)]
    out = compute_cohesion_scores(df, infos)
    assert ((out >= 0) & (out <= 1)).all()
    assert out.iloc[0] > out.iloc[2]  # cluster 0 members score higher than cluster 1's
