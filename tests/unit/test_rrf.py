import pytest

from jobsearch.search.hybrid import reciprocal_rank_fusion


def test_score_is_the_sum_of_reciprocal_ranks():
    fused = reciprocal_rank_fusion({"keyword": [10, 20], "vector": [20, 30]}, k=60)
    assert [f.job_id for f in fused] == [20, 10, 30]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[0].ranks == {"keyword": 2, "vector": 1}
    assert fused[2].ranks == {"vector": 2}


def test_k_trades_a_single_top_hit_against_agreement():
    # Job 1 is first in one list only; job 2 is fourth in both.
    rankings = {"keyword": [1, 7, 8, 2], "vector": [5, 6, 9, 2]}
    small_k = [f.job_id for f in reciprocal_rank_fusion(rankings, k=1)]
    large_k = [f.job_id for f in reciprocal_rank_fusion(rankings, k=60)]
    assert small_k.index(1) < small_k.index(2)  # k=1: 1/2 beats 2/5
    assert large_k.index(2) < large_k.index(1)  # k=60: 2/64 beats 1/61


def test_ties_break_deterministically():
    fused = reciprocal_rank_fusion({"keyword": [3, 4], "vector": [4, 3]}, k=60)
    assert [f.job_id for f in fused] == [3, 4]  # equal scores and best ranks: lower id first


def test_rejects_k_below_one():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"keyword": [1]}, k=0)
