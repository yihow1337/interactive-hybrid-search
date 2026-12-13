"""Relevance feedback with the Rocchio algorithm (IIR ch. 9), applied to both query
representations of the hybrid system:

    q_m = alpha * q_0  +  beta * mean(d in D_r)  -  gamma * mean(d in D_nr)

* sparse - q and d are term vectors.  Documents use the TF-IDF weights of HW#2,
  w = (1 + log10 tf) * log10(N / df), normalised to unit length.  The modified query is
  cut down to the original terms plus the best ``max_new_terms`` new terms, and its
  weights are then used as term weights of the BM25 ranking.
* dense - q and d are the BGE-M3 embeddings; the result is re-normalised and sent to FAISS.

Guards against query drift: negative weights are dropped, the number of added terms is
capped, and no added term may outweigh the strongest original query term.
"""
from __future__ import annotations

import math

import numpy as np

from .ir_core import InvertedIndex


def is_expansion_candidate(index: InvertedIndex, term: str, max_df_ratio: float = 1.0) -> bool:
    """Terms that may be added to a query: real words that occur in more than one document
    and are not so common that they match a large part of the collection."""
    if len(term) < 3 or not any(ch.isalpha() for ch in term):
        return False
    df = index.df(term)
    return df >= 2 and df <= max_df_ratio * index.n_docs


def unit(vec: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(w * w for w in vec.values()))
    return {t: w / norm for t, w in vec.items()} if norm else {}


def doc_vector(index: InvertedIndex, doc_id: int, weighting: str = "tfidf") -> dict[str, float]:
    """Unit-length term vector of one document.

    ``tfidf``  w = (1 + log10 tf) * log10(N / df)      (the HW#2 weights)
    ``tf``     w = 1 + log10 tf, without terms that occur in more than 10% of the documents
               (BM25 applies the IDF itself when the modified query is run)
    """
    vec = {}
    for term, tf in index.term_freqs(doc_id).items():
        if weighting == "tf":
            w = (1.0 + math.log10(tf)) if index.df(term) <= 0.1 * index.n_docs else 0.0
        else:
            w = (1.0 + math.log10(tf)) * index.idf(term)
        if w > 0:
            vec[term] = w
    return unit(vec)


def rocchio_sparse(index: InvertedIndex, query: dict[str, float], relevant: list[int],
                   nonrelevant: list[int], alpha: float, beta: float, gamma: float,
                   max_new_terms: int, weighting: str = "tfidf") -> dict[str, float]:
    """Modified sparse query ``{term: weight}``."""
    modified = {t: alpha * w for t, w in unit(query).items()}
    for docs, coeff in ((relevant, beta), (nonrelevant, -gamma)):
        if not docs or not coeff:
            continue
        for doc_id in docs:
            for term, w in doc_vector(index, doc_id, weighting).items():
                modified[term] = modified.get(term, 0.0) + coeff * w / len(docs)

    original = {t: w for t, w in modified.items() if t in query and w > 0}
    if not original:  # the feedback cancelled the whole query: keep it as it was
        original = {t: alpha * w for t, w in unit(query).items()}
    cap = max(original.values())
    added = sorted(((t, w) for t, w in modified.items()
                    if t not in query and w > 0 and is_expansion_candidate(index, t)),
                   key=lambda tw: (-tw[1], tw[0]))[:max_new_terms]
    return {**original, **{t: min(w, cap) for t, w in added}}


def rocchio_dense(q: np.ndarray, relevant: np.ndarray, nonrelevant: np.ndarray,
                  alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Modified dense query vector (unit length).  ``relevant`` / ``nonrelevant`` are
    [n, dim] matrices of document embeddings and may be empty."""
    modified = alpha * q.astype(np.float32)
    if len(relevant):
        modified = modified + beta * relevant.mean(axis=0)
    if len(nonrelevant):
        modified = modified - gamma * nonrelevant.mean(axis=0)
    norm = float(np.linalg.norm(modified))
    return (modified / norm).astype(np.float32) if norm > 1e-9 else q.astype(np.float32)
