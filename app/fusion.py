"""Reciprocal rank fusion (RRF).

BM25 and embedding scores use different scales, so adding them is meaningless. RRF looks
only at positions: each list gives an item 1 / (k + rank), and the points are summed.
"""

from collections import defaultdict
from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60
) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda entry: (-entry[1], entry[0]))
