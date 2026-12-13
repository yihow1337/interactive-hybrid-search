"""Reciprocal rank fusion (Cormack, Clarke & Buettcher, SIGIR 2009).

    RRF(d) = sum over rankings r of  w_r / (k + rank_r(d))

Only ranks are used, so the BM25 scores (unbounded) and the cosine similarities (0..1) need
no score normalisation before they are combined.
"""
from __future__ import annotations


def rrf(rankings: list[list[int]], k: int = 60, weights: list[float] | None = None
        ) -> list[tuple[int, float]]:
    """Fuse ranked lists of document IDs -> [(doc_id, score), ...], best first."""
    scores: dict[int, float] = {}
    best_rank: dict[int, int] = {}
    for r, ranking in enumerate(rankings):
        w = weights[r] if weights else 1.0
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank)
            if rank < best_rank.get(doc_id, 1 << 30):
                best_rank[doc_id] = rank
    return sorted(scores.items(), key=lambda kv: (-kv[1], best_rank[kv[0]], kv[0]))
