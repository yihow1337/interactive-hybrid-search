"""The search pipeline.  ``retrieve`` is the ranking core and is used unchanged by the Web
API and by the evaluation script; ``search`` adds what the user interface shows (snippets,
suggestions, judgments, timings).

    query ─► parse (phrases / AND / OR ► filter) ─► spelling check
       sparse: query terms (+ accepted expansion terms) ─► [RM3] ─► [Rocchio] ─► BM25 top 100
       dense : BGE-M3 query vector                              ─► [Rocchio] ─► FAISS top 100
                              reciprocal rank fusion ─► top 100
                              cross-encoder re-scores the top 50
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import config
from .corpus import Collection
from .expansion import expansion_weights, relevance_model, rm3_query, suggest_rm3, surface_forms
from .feedback import rocchio_dense, rocchio_sparse
from .fusion import rrf
from .metrics import average_precision, ndcg_at_k
from .models import get_encoder, get_reranker
from .snippets import make_snippet, passage_for_rerank

MODES = ("bm25", "dense", "hybrid")
SNIPPET_SCAN_CHARS = 8000   # a snippet is taken from the first 8,000 characters (long Web pages)


@dataclass
class SearchParams:
    query: str
    mode: str = "hybrid"                 # bm25 | dense | hybrid
    rerank: bool = True                  # cross-encoder over the top RERANK_K
    expansion: list[dict] = field(default_factory=list)   # accepted suggestions [{"text", "weight"}]
    relevant: list[int] = field(default_factory=list)     # doc IDs marked relevant
    nonrelevant: list[int] = field(default_factory=list)  # doc IDs marked non-relevant
    alpha: float = config.ROCCHIO_ALPHA
    beta: float = config.ROCCHIO_BETA
    gamma: float = config.ROCCHIO_GAMMA
    prf: bool = False                    # automatic RM3 expansion of the sparse query
    top_k: int = config.RESULT_K
    hide_nonrelevant: bool = True        # documents marked non-relevant leave the result list
    # After feedback the final order fuses the cross-encoder ranking with the first-stage
    # (Rocchio) ranking; this is the weight of the latter.  0 = cross-encoder order only.
    feedback_weight: float = config.FEEDBACK_RANK_WEIGHT


@dataclass
class Retrieval:
    doc_ids: list[int]                   # final ranking, best first
    evidence: dict[int, dict]            # per document: ranks / scores of every stage
    text: str                            # query without operators (given to the neural models)
    base_query: dict[str, float]         # original query terms
    accepted: dict[str, float]           # terms from accepted suggestions
    sparse_query: dict[str, float]       # weighted query that was run against the index
    q_vec0: np.ndarray | None            # dense query before feedback
    q_vec: np.ndarray | None             # dense query that was searched
    mode: str                            # mode that actually ran (hybrid falls back to bm25 without embeddings)
    filtered: int | None                 # size of the Boolean / phrase candidate set, if any
    timings: dict[str, float]


def retrieve(col: Collection, p: SearchParams) -> Retrieval:
    timings: dict[str, float] = {}
    t_start = clock = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        timings[name] = round((now - clock) * 1000, 1)
        clock = now

    engine, index = col.engine, col.index
    mode = p.mode if p.mode in MODES else "hybrid"
    if mode != "bm25" and not col.has_dense:
        mode = "bm25"
    use_sparse, use_dense = mode in ("bm25", "hybrid"), mode in ("dense", "hybrid")
    relevant = [d for d in dict.fromkeys(p.relevant) if d in col.docnos]
    nonrelevant = [d for d in dict.fromkeys(p.nonrelevant) if d in col.docnos and d not in relevant]
    has_feedback = bool(relevant or nonrelevant)

    terms, candidates = engine.parse(p.query)
    text = engine.plain_text(p.query)
    base = {t: float(c) for t, c in Counter(terms).items()}
    accepted = expansion_weights(index, p.expansion, base)
    query = {**base, **accepted}
    lap("parse")

    # ---------------------------------------------------------------- sparse ranking
    sparse: list[tuple[int, float]] = []
    if use_sparse and query:
        if p.prf:
            first = engine.rank(query, config.RM3_FB_DOCS, "bm25", candidates)
            query = rm3_query(query, relevance_model(index, [(h.doc_id, h.score) for h in first]))
        if has_feedback:
            query = rocchio_sparse(index, query, relevant, nonrelevant, p.alpha, p.beta, p.gamma,
                                   config.EXPANSION_MAX_TERMS)
        sparse = [(h.doc_id, h.score) for h in engine.rank(query, config.SPARSE_K, "bm25", candidates)
                  if h.score > 0]
    lap("bm25")

    # ---------------------------------------------------------------- dense ranking
    dense: list[tuple[int, float]] = []
    q_vec0 = q_vec = None
    if use_dense and text:
        q_vec0 = q_vec = get_encoder().encode_query(text)
        lap("encode")
        if has_feedback:
            q_vec = rocchio_dense(q_vec0, col.doc_vectors(relevant), col.doc_vectors(nonrelevant),
                                  p.alpha, p.beta, p.gamma)
        dense = col.dense_search(q_vec, config.DENSE_K, candidates)
        lap("dense")

    # ---------------------------------------------------------------- fusion
    evidence: dict[int, dict] = {}
    for rank, (doc_id, score) in enumerate(sparse, 1):
        evidence.setdefault(doc_id, {}).update(bm25_rank=rank, bm25=round(score, 3))
    for rank, (doc_id, score) in enumerate(dense, 1):
        evidence.setdefault(doc_id, {}).update(dense_rank=rank, dense=round(score, 4))
    if mode == "hybrid":
        fused = rrf([[d for d, _ in sparse], [d for d, _ in dense]], k=config.RRF_K)
        for doc_id, score in fused:
            evidence[doc_id]["rrf"] = round(score, 5)
        ranking = [d for d, _ in fused]
    else:
        ranking = [d for d, _ in (sparse if mode == "bm25" else dense)]
    if p.hide_nonrelevant and nonrelevant:
        hidden = set(nonrelevant)
        ranking = [d for d in ranking if d not in hidden]
    ranking = ranking[: p.top_k]
    for rank, doc_id in enumerate(ranking, 1):
        evidence[doc_id]["first_rank"] = rank
    lap("fuse")

    # ---------------------------------------------------------------- neural re-ranking
    if p.rerank and ranking and text:
        head = ranking[: config.RERANK_K]
        idf = {t: index.idf(t) + 0.01 for t in base}
        passages = []
        for doc_id in head:
            title = index.doc_info(doc_id)[2]
            passages.append(passage_for_rerank(index.tokenizer, title, col.body(doc_id, title), idf))
        scores = get_reranker().score(text, passages, keys=[(col.name, d) for d in head])
        by_ce = sorted(range(len(head)), key=lambda i: (-scores[i], i))
        for i, doc_id in enumerate(head):
            evidence[doc_id]["ce"] = round(scores[i], 4)
        if has_feedback and p.feedback_weight > 0:
            # The cross-encoder only sees the original query text.  After feedback the
            # first-stage ranking carries what the user said, so both orders are fused.
            ce_rank = {head[i]: rank for rank, i in enumerate(by_ce, 1)}
            head = sorted(head, key=lambda d: (-(1.0 / (config.RRF_K + ce_rank[d])
                                                 + p.feedback_weight / (config.RRF_K + evidence[d]["first_rank"])),
                                               ce_rank[d]))
        else:
            head = [head[i] for i in by_ce]
        ranking = head + ranking[config.RERANK_K:]
        lap("rerank")

    timings["total"] = round((time.perf_counter() - t_start) * 1000, 1)
    return Retrieval(doc_ids=ranking, evidence=evidence, text=text, base_query=base, accepted=accepted,
                     sparse_query=query, q_vec0=q_vec0, q_vec=q_vec, mode=mode,
                     filtered=None if candidates is None else len(candidates), timings=timings)


# --------------------------------------------------------------------------- UI response
def _stage_score(r: Retrieval, doc_id: int, reranked: bool) -> float:
    """Score of the last stage a document went through (weights the RM3 feedback documents)."""
    ev = r.evidence[doc_id]
    if reranked and "ce" in ev:
        return ev["ce"]
    return ev.get("rrf") or ev.get("bm25") or ev.get("dense") or 0.0


def _query_terms(col: Collection, p: SearchParams, r: Retrieval, relevant: list[int]) -> list[dict]:
    """The weighted sparse query, for display: which terms are searched, with what weight
    and where each term came from."""
    index = col.index
    forms = {term: p.query[s:e].lower() for term, s, e in index.tokenizer.spans(p.query)}
    for item in p.expansion:
        text = str(item.get("text", ""))
        for term, s, e in index.tokenizer.spans(text):
            forms.setdefault(term, text[s:e].lower())
    missing = [t for t in r.sparse_query if t not in forms]
    if missing and relevant:
        doc_forms = surface_forms(index, relevant)
        forms.update({t: doc_forms[t] for t in missing if t in doc_forms})
    top = max(r.sparse_query.values(), default=1.0) or 1.0
    rows = []
    for term, weight in r.sparse_query.items():
        kind = "query" if term in r.base_query else "expansion" if term in r.accepted else "feedback"
        rows.append({"term": term, "text": forms.get(term, term), "weight": round(weight / top, 3),
                     "kind": kind, "df": index.df(term)})
    order = {"query": 0, "expansion": 1, "feedback": 2}
    rows.sort(key=lambda row: (order[row["kind"]], -row["weight"], row["term"]))
    return rows


def search(col: Collection, p: SearchParams, snippets: bool = True) -> dict:
    """Run the pipeline and build the JSON response of ``POST /api/search``."""
    r = retrieve(col, p)
    index = col.index
    started = time.perf_counter()
    relevant = [d for d in dict.fromkeys(p.relevant) if d in col.docnos]
    nonrelevant = [d for d in dict.fromkeys(p.nonrelevant) if d in col.docnos and d not in relevant]
    marks = {**{d: "nonrelevant" for d in nonrelevant}, **{d: "relevant" for d in relevant}}

    # highlight every term of the query that was actually run, weighted by weight x idf
    top_w = max(r.sparse_query.values(), default=1.0) or 1.0
    hl = {t: (w / top_w) * (index.idf(t) + 0.01) for t, w in r.sparse_query.items() if w > 0}
    if not hl:
        hl = {t: index.idf(t) + 0.01 for t in {**r.base_query, **r.accepted}}

    qid = col.find_query_id(r.text)
    judged = col.judgments(qid) if qid else {}

    results = []
    for rank, doc_id in enumerate(r.doc_ids, 1):
        docno, url, title = index.doc_info(doc_id)
        row = {"rank": rank, "doc_id": doc_id, "docno": docno, "title": title or docno, "url": url,
               **r.evidence[doc_id]}
        if snippets:
            row["snippet"] = make_snippet(index.tokenizer, col.body(doc_id, title)[:SNIPPET_SCAN_CHARS], hl)
        if doc_id in marks:
            row["mark"] = marks[doc_id]
        if qid:
            row["rel"] = judged.get(doc_id, 0)
        results.append(row)

    reranked = p.rerank and any("ce" in r.evidence[d] for d in r.doc_ids[:1])
    fb_docs = [(d, _stage_score(r, d, reranked)) for d in r.doc_ids[: config.RM3_FB_DOCS]]
    suggestions = suggest_rm3(index, {**r.base_query, **r.accepted}, fb_docs)

    metrics = None
    if qid:
        n_rel = sum(1 for rel in judged.values() if rel > 0)
        metrics = {"qid": qid, "ndcg@10": round(ndcg_at_k(r.doc_ids, judged, 10), 4),
                   "ap": round(average_precision(r.doc_ids, judged, 100), 4),
                   "relevant_in_top10": sum(1 for d in r.doc_ids[:10] if judged.get(d, 0) > 0),
                   "relevant_found": sum(1 for d in r.doc_ids if judged.get(d, 0) > 0),
                   "relevant_total": n_rel}

    did_you_mean = col.speller.suggest(p.query, index) if r.base_query or r.text else None
    timings = dict(r.timings)
    timings["render"] = round((time.perf_counter() - started) * 1000, 1)
    timings["total"] = round(timings["total"] + timings["render"], 1)
    return {
        "collection": col.name, "query": p.query, "mode": r.mode, "requested_mode": p.mode,
        "reranked": bool(reranked), "filtered": r.filtered,
        "results": results, "query_terms": _query_terms(col, p, r, relevant),
        "suggestions": suggestions, "did_you_mean": did_you_mean, "metrics": metrics,
        "feedback": {"relevant": relevant, "nonrelevant": nonrelevant,
                     "alpha": p.alpha, "beta": p.beta, "gamma": p.gamma},
        "timings": timings,
    }
