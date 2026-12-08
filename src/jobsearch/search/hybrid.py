"""Reciprocal rank fusion (Cormack, Clarke & Buettcher, SIGIR 2009).

score(d) = sum over retrievers of 1 / (k + rank_r(d)), with rank starting at 1.

Only ranks are used, never raw scores: ts_rank and cosine similarity live on different,
query-dependent scales, so a weighted sum of them needs per-query normalization and tuning.
k sets how flat the curve is: small k lets the top of each list dominate; large k rewards
documents that both retrievers agree on. 60 is the value from the paper.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Fused:
    job_id: int
    score: float
    ranks: dict[str, int]  # retriever name -> 1-based rank in that retriever


def reciprocal_rank_fusion(rankings: Mapping[str, Sequence[int]], k: int = 60) -> list[Fused]:
    if k < 1:
        raise ValueError("k must be >= 1")
    scores: dict[int, float] = defaultdict(float)
    ranks: dict[int, dict[str, int]] = defaultdict(dict)
    for name, job_ids in rankings.items():
        for rank, job_id in enumerate(job_ids, start=1):
            scores[job_id] += 1.0 / (k + rank)
            ranks[job_id][name] = rank
    # Ties: the better single rank first, then the lower id, so results are deterministic.
    order = sorted(scores, key=lambda j: (-scores[j], min(ranks[j].values()), j))
    return [Fused(j, scores[j], ranks[j]) for j in order]
