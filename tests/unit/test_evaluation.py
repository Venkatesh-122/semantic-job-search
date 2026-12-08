import math

import pytest

from jobsearch.evaluation import ndcg_at_k, oracle_recall_at_k, recall_at_k

RELEVANT = {"a": 2, "c": 1, "d": 2, "x": 0}


def test_recall_counts_relevant_documents_in_the_top_k():
    assert recall_at_k(["a", "b", "c"], RELEVANT, k=3) == pytest.approx(2 / 3)
    assert recall_at_k(["a", "b", "c"], RELEVANT, k=1) == pytest.approx(1 / 3)
    assert recall_at_k(["a"], {"a": 0}, k=10) == 0.0  # nothing relevant
    assert oracle_recall_at_k(RELEVANT, k=2) == pytest.approx(2 / 3)


def test_ndcg_uses_graded_gains_and_position_discounts():
    # DCG = (2^2-1)/log2(2) + 0 + (2^1-1)/log2(4) = 3.5; ideal grades [2, 2, 1].
    ideal = 3 + 3 / math.log2(3) + 1 / 2
    assert ndcg_at_k(["a", "b", "c"], RELEVANT, k=3) == pytest.approx(3.5 / ideal)
    assert ndcg_at_k(["a", "d", "c"], RELEVANT, k=3) == pytest.approx(1.0)


def test_ndcg_prefers_highly_relevant_first():
    assert ndcg_at_k(["a", "c"], RELEVANT, k=2) > ndcg_at_k(["c", "a"], RELEVANT, k=2)
