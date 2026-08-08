import numpy as np

from fallback_curator.eval import metrics as M


def test_precision_recall_at_k_basic():
    returned = ["a", "b", "c", "d", "e"]
    relevant = {"a", "c", "z"}
    assert M.precision_at_k(returned, relevant, 5) == 2 / 5
    assert M.recall_at_k(returned, relevant, 5) == 2 / 3


def test_precision_at_k_empty_returned_is_zero_not_error():
    assert M.precision_at_k([], {"a"}, 5) == 0.0


def test_recall_at_k_no_relevant_is_nan():
    assert M.recall_at_k(["a"], set(), 5) != M.recall_at_k(["a"], set(), 5)  # NaN != NaN


def test_average_precision_perfect_ranking():
    returned = ["a", "b", "c"]
    relevant = {"a", "b", "c"}
    assert M.average_precision(returned, relevant) == 1.0


def test_average_precision_penalizes_missed_relevant_docs():
    # finds 1 of 2 relevant docs, at rank 1 -> AP = (1/1) / 2 relevant = 0.5
    assert M.average_precision(["a", "x", "y"], {"a", "b"}) == 0.5


def test_average_precision_rewards_earlier_ranks():
    relevant = {"a", "b"}
    ap_early = M.average_precision(["a", "b", "x"], relevant)
    ap_late = M.average_precision(["x", "a", "b"], relevant)
    assert ap_early > ap_late


def test_diversity_ratio():
    assert M.diversity_ratio([1, 1, 1, 1]) == 0.25
    assert M.diversity_ratio([1, 2, 3, 4]) == 1.0


def test_mean_pairwise_similarity_identical_vectors_is_one():
    v = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    assert abs(M.mean_pairwise_similarity(v) - 1.0) < 1e-9


def test_mean_pairwise_similarity_orthogonal_is_zero():
    v = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert abs(M.mean_pairwise_similarity(v)) < 1e-9


def test_funnel_reduction_ratios():
    class Step:
        def __init__(self, stage, count, seconds=0.0):
            self.stage, self.count, self.seconds = stage, count, seconds

    funnel = [Step("corpus", 1000), Step("reduced", 100), Step("final", 10)]
    out = M.funnel_reduction_ratios(funnel)
    assert out[0]["fraction_of_previous"] == 1.0
    assert out[1]["fraction_of_previous"] == 0.1
    assert out[2]["fraction_of_previous"] == 0.1
