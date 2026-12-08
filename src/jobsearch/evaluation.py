"""Offline ranking metrics with graded relevance (0 = not relevant, 1 = relevant, 2 = highly)."""

import math
from collections.abc import Mapping, Sequence


def recall_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int = 10) -> float:
    """Share of all relevant documents (grade > 0) that appear in the top k."""
    wanted = {doc for doc, grade in relevant.items() if grade > 0}
    if not wanted:
        return 0.0
    return len(wanted.intersection(ranked[:k])) / len(wanted)


def oracle_recall_at_k(relevant: Mapping[str, int], k: int = 10) -> float:
    """The best recall@k any ranking could reach: below 1 when more than k docs are relevant."""
    n = sum(1 for grade in relevant.values() if grade > 0)
    return min(k, n) / n if n else 0.0


def _dcg(grades: Sequence[int]) -> float:
    return sum((2**grade - 1) / math.log2(position + 2) for position, grade in enumerate(grades))


def ndcg_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int = 10) -> float:
    """DCG of the top k (gain 2^grade - 1, log2 position discount) over the ideal DCG.
    Rewards putting highly relevant jobs first, not just retrieving them."""
    ideal = _dcg(sorted((g for g in relevant.values() if g > 0), reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return _dcg([relevant.get(doc, 0) for doc in ranked[:k]]) / ideal
