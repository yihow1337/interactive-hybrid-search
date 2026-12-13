"""Evaluation measures, defined as in trec_eval (which BEIR uses through pytrec_eval).

``ranking`` is a list of document identifiers, best first; ``qrels`` maps the judged
documents of the query to a relevance grade (0 = not relevant).
"""
from __future__ import annotations

import math


def ndcg_at_k(ranking: list, qrels: dict, k: int = 10) -> float:
    """nDCG@k with gain = relevance grade and discount log2(rank + 1)."""
    dcg = sum(qrels.get(doc, 0) / math.log2(rank + 1) for rank, doc in enumerate(ranking[:k], 1))
    ideal = sorted((rel for rel in qrels.values() if rel > 0), reverse=True)[:k]
    idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal, 1))
    return dcg / idcg if idcg else 0.0


def average_precision(ranking: list, qrels: dict, k: int | None = None) -> float:
    """(M)AP: mean of the precision values at the ranks of the relevant documents, divided
    by the number of relevant documents of the query (``map_cut_k`` when ``k`` is given)."""
    n_relevant = sum(1 for rel in qrels.values() if rel > 0)
    if not n_relevant:
        return 0.0
    hits, total = 0, 0.0
    for rank, doc in enumerate(ranking[:k] if k else ranking, 1):
        if qrels.get(doc, 0) > 0:
            hits += 1
            total += hits / rank
    return total / n_relevant


def recall_at_k(ranking: list, qrels: dict, k: int = 100) -> float:
    n_relevant = sum(1 for rel in qrels.values() if rel > 0)
    if not n_relevant:
        return 0.0
    return sum(1 for doc in ranking[:k] if qrels.get(doc, 0) > 0) / n_relevant


def per_query_scores(run: dict[str, list], qrels: dict[str, dict], ndcg_k: int = 10, map_k: int = 100,
                     recall_k: int = 100) -> dict[str, dict[str, float]]:
    """``{qid: {"ndcg@10", "map", "recall@100"}}`` for the queries of ``run`` that have at
    least one relevant document in ``qrels`` (the others cannot be scored)."""
    scores = {}
    for qid, ranking in run.items():
        judged = qrels.get(qid, {})
        if not any(rel > 0 for rel in judged.values()):
            continue
        scores[qid] = {f"ndcg@{ndcg_k}": ndcg_at_k(ranking, judged, ndcg_k),
                       "map": average_precision(ranking, judged, map_k),
                       f"recall@{recall_k}": recall_at_k(ranking, judged, recall_k)}
    return scores


def evaluate_run(run: dict[str, list], qrels: dict[str, dict], ndcg_k: int = 10, map_k: int = 100,
                 recall_k: int = 100) -> dict[str, float]:
    """Mean of each measure over the scorable queries of ``run``."""
    scores = per_query_scores(run, qrels, ndcg_k, map_k, recall_k)
    names = (f"ndcg@{ndcg_k}", "map", f"recall@{recall_k}")
    if not scores:
        return {**{name: 0.0 for name in names}, "queries": 0}
    return {**{name: sum(s[name] for s in scores.values()) / len(scores) for name in names},
            "queries": len(scores)}
