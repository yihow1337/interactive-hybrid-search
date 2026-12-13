"""Unit tests of the parts that need no neural model: the homework index / search core,
fusion, Rocchio, RM3, spelling correction, snippets and the evaluation measures.

    python -m pytest tests -q
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from backend.expansion import expansion_weights, relevance_model, rm3_query, suggest_rm3
from backend.feedback import doc_vector, rocchio_dense, rocchio_sparse
from backend.fusion import rrf
from backend.ir_core import InvertedIndex, SearchEngine, SourceDocument, build
from backend.metrics import average_precision, evaluate_run, ndcg_at_k, recall_at_k
from backend.snippets import make_snippet
from backend.spell import SpellChecker, edit_distance

DOCS = [
    ("d1", "Insulin and diabetes", "Insulin resistance is the main cause of type 2 diabetes. Insulin lowers blood glucose."),
    ("d2", "Diabetes diet", "A plant based diet improves blood glucose control in patients with diabetes."),
    ("d3", "Heart disease", "Saturated fat raises cholesterol and the risk of heart disease and myocardial infarction."),
    ("d4", "Heart attack", "A heart attack, or myocardial infarction, happens when a coronary artery is blocked."),
    ("d5", "Exercise", "Regular exercise lowers blood pressure and improves insulin sensitivity."),
    ("d6", "New York marathon", "Runners in the New York marathon train for months. York is also a city in England."),
    ("d7", "Cholesterol", "Dietary cholesterol and saturated fat are found in animal products."),
    ("d8", "Glucose", "Blood glucose rises after a meal; the pancreas then releases insulin."),
]


@pytest.fixture(scope="module")
def engine(tmp_path_factory) -> SearchEngine:
    index_dir = tmp_path_factory.mktemp("index")
    stats = build((SourceDocument(docno, title, f"{title}\n{text}") for docno, title, text in DOCS), index_dir)
    assert stats["n_docs"] == len(DOCS)
    return SearchEngine(InvertedIndex(index_dir / "index.sqlite"))


def ids(hits) -> list[int]:
    return [h.doc_id for h in hits]


# --------------------------------------------------------------------------- homework core
def test_bm25_ranks_matching_documents_first(engine):
    hits = engine.rank(engine.index.tokenizer.terms("insulin diabetes"), 5, "bm25")
    assert ids(hits)[0] == 1
    assert all(h.score > 0 for h in hits)
    assert 3 not in ids(hits)


def test_weighted_query_equals_term_list(engine):
    terms = engine.index.tokenizer.terms("blood glucose insulin")
    as_list = engine.rank(terms, 8, "bm25")
    as_dict = engine.rank({t: 1.0 for t in terms}, 8, "bm25")
    assert ids(as_list) == ids(as_dict)
    assert [round(h.score, 6) for h in as_list] == [round(h.score, 6) for h in as_dict]


def test_term_weights_change_the_ranking(engine):
    tok = engine.index.tokenizer
    heart, glucose = tok.terms("heart")[0], tok.terms("glucose")[0]
    assert ids(engine.rank({heart: 1.0, glucose: 0.05}, 1, "bm25"))[0] in (3, 4)
    assert ids(engine.rank({heart: 0.05, glucose: 1.0}, 1, "bm25"))[0] in (1, 2, 8)
    assert engine.rank({heart: 0.0, glucose: -1.0}, 5, "bm25") == []


def test_phrase_and_boolean_constraints(engine):
    terms, docs = engine.parse('"new york" marathon')
    assert docs == {6}
    _, docs = engine.parse('"york new"')
    assert docs == set()
    _, docs = engine.parse("insulin AND exercise")
    assert docs == {5}
    _, docs = engine.parse("marathon OR cholesterol")
    assert docs == {3, 6, 7}
    terms, docs = engine.parse("plain free text")
    assert docs is None and terms
    assert engine.plain_text('"new york" AND marathon') == "new york marathon"


def test_forward_view_matches_postings(engine):
    index = engine.index
    tfs = index.term_freqs(1)
    insulin = index.tokenizer.terms("insulin")[0]
    assert tfs[insulin] == 3  # title + two occurrences in the text
    assert dict(index.doc_tfs(insulin))[1] == 3


# --------------------------------------------------------------------------- fusion
def test_rrf():
    fused = rrf([[1, 2, 3], [3, 1, 4]], k=60)
    scores = dict(fused)
    assert scores[1] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[3] == pytest.approx(1 / 63 + 1 / 61)
    assert scores[4] == pytest.approx(1 / 63)
    assert [d for d, _ in fused] == [1, 3, 2, 4]
    assert rrf([[5, 6]], k=60, weights=[2.0])[0] == (5, pytest.approx(2 / 61))


# --------------------------------------------------------------------------- Rocchio
def test_doc_vector_is_unit_length(engine):
    vec = doc_vector(engine.index, 4)
    assert math.sqrt(sum(w * w for w in vec.values())) == pytest.approx(1.0)


def test_rocchio_sparse_adds_terms_of_relevant_documents(engine):
    tok = engine.index.tokenizer
    query = {t: 1.0 for t in tok.terms("heart attack")}
    new = rocchio_sparse(engine.index, query, relevant=[4], nonrelevant=[5], alpha=1.0, beta=0.75,
                         gamma=0.15, max_new_terms=3)
    assert set(query) <= set(new)                       # the original terms are kept
    added = set(new) - set(query)
    assert 0 < len(added) <= 3                          # capped
    assert tok.terms("myocardial")[0] in added          # vocabulary of the relevant document
    assert tok.terms("exercise")[0] not in new          # only in the non-relevant document
    assert max(new[t] for t in added) <= max(new[t] for t in query)   # original query stays on top
    # the expanded query now finds the document that says "myocardial infarction" but not "heart attack"
    before = ids(engine.rank(query, 8, "bm25"))
    after = ids(engine.rank(new, 8, "bm25"))
    assert after.index(3) <= before.index(3)


def test_rocchio_sparse_without_feedback_keeps_the_ranking(engine):
    query = {t: 1.0 for t in engine.index.tokenizer.terms("blood glucose diet")}
    same = rocchio_sparse(engine.index, query, [], [], 1.0, 0.75, 0.15, 10)
    assert set(same) == set(query)
    assert ids(engine.rank(same, 8, "bm25")) == ids(engine.rank(query, 8, "bm25"))


def test_rocchio_dense_moves_towards_relevant():
    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    rel = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    non = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    out = rocchio_dense(q, rel, non, 1.0, 0.75, 0.15)
    assert np.linalg.norm(out) == pytest.approx(1.0, abs=1e-6)
    assert out @ rel[0] > q @ rel[0] and out @ non[0] < q @ non[0]
    expected = np.array([1.0, 0.75, -0.15])
    assert np.allclose(out, expected / np.linalg.norm(expected), atol=1e-6)
    empty = np.zeros((0, 3), dtype=np.float32)
    assert np.allclose(rocchio_dense(q, empty, empty, 1.0, 0.75, 0.15), q)


# --------------------------------------------------------------------------- RM3
def test_relevance_model_and_rm3(engine):
    index = engine.index
    query = {t: 1.0 for t in index.tokenizer.terms("heart attack")}
    fb_docs = [(h.doc_id, h.score) for h in engine.rank(query, 3, "bm25")]
    model = relevance_model(index, fb_docs, fb_terms=5, max_df_ratio=1.0)
    assert len(model) <= 5 and sum(model.values()) == pytest.approx(1.0)
    expanded = rm3_query(query, model, orig_weight=0.5)
    assert sum(expanded.values()) == pytest.approx(1.0)
    assert set(query) <= set(expanded)
    suggestions = suggest_rm3(index, query, fb_docs, n=5, max_df_ratio=1.0)
    assert suggestions and all(s["term"] not in query for s in suggestions)
    assert all(0 < s["weight"] < 1 for s in suggestions)
    by_term = {s["term"]: s["text"] for s in suggestions}
    stem = index.tokenizer.terms("infarction")[0]
    assert stem != "infarction" and by_term.get(stem, "infarction") == "infarction"  # shown as a word, not a stem


def test_expansion_weights_are_capped(engine):
    index = engine.index
    query = {t: 1.0 for t in index.tokenizer.terms("heart")}
    accepted = [{"text": "myocardial infarction", "weight": 0.5}, {"text": "heart", "weight": 0.9},
                {"text": "zzzunknown", "weight": 0.5}, {"text": "cholesterol", "weight": 5}]
    weights = expansion_weights(index, accepted, query, max_terms=10, max_df_ratio=1.0)
    tok = index.tokenizer
    assert weights[tok.terms("myocardial")[0]] == 0.5
    assert tok.terms("heart")[0] not in weights           # already in the query
    assert tok.terms("zzzunknown")[0] not in weights      # not in the collection
    assert all(w < 1 for w in weights.values())            # never above an original term
    one = expansion_weights(index, accepted, query, max_terms=1, max_df_ratio=1.0)
    assert len(one) == 2                                   # one suggestion, two words
    # a term that occurs in too large a share of the documents is not added
    assert expansion_weights(index, [{"text": "myocardial", "weight": 0.5}], query, max_df_ratio=0.1) == {}


# --------------------------------------------------------------------------- spelling
def test_edit_distance():
    assert edit_distance("diabetes", "diabetes") == 0
    assert edit_distance("diabtes", "diabetes") == 1      # deletion
    assert edit_distance("diabetse", "diabetes") == 1     # transposition
    assert edit_distance("insullin", "insulin") == 1
    assert edit_distance("abc", "xyz", limit=3) == 3


def test_spell_checker(engine):
    speller = SpellChecker({"diabetes": 40, "diabetic": 12, "insulin": 30, "glucose": 25, "dialysis": 3})
    assert speller.correct_word("diabtes") == "diabetes"
    assert speller.correct_word("insullin") == "insulin"
    assert speller.correct_word("qqqqqq") is None
    assert speller.suggest("insullin diabtes", engine.index) == "insulin diabetes"
    assert speller.suggest("insulin glucose", engine.index) is None   # every word is in the index


# --------------------------------------------------------------------------- snippets
def test_snippet_highlights_query_terms(engine):
    tok = engine.index.tokenizer
    text = ("Unrelated introduction. " * 20) + "A heart attack is also called myocardial infarction. " + ("Tail. " * 30)
    weights = {t: 1.0 for t in tok.terms("heart attack")}
    segments = make_snippet(tok, text, weights, width=120)
    highlighted = [s["t"].lower() for s in segments if s["h"]]
    assert highlighted == ["heart", "attack"]
    assert sum(len(s["t"]) for s in segments) <= 130
    assert segments[0]["t"].startswith("…") and segments[-1]["t"].endswith("…")
    plain = make_snippet(tok, "No match here.", weights)
    assert plain == [{"t": "No match here.", "h": False}]


# --------------------------------------------------------------------------- measures
def test_metrics():
    qrels = {"a": 2, "b": 1, "c": 0, "d": 1}
    ranking = ["c", "a", "x", "b"]
    dcg = 2 / math.log2(3) + 1 / math.log2(5)
    idcg = 2 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(ranking, qrels, 10) == pytest.approx(dcg / idcg)
    assert average_precision(ranking, qrels) == pytest.approx((1 / 2 + 2 / 4) / 3)
    assert recall_at_k(ranking, qrels, 100) == pytest.approx(2 / 3)
    assert ndcg_at_k(["a", "b", "d"], qrels, 10) == pytest.approx(1.0)
    assert ndcg_at_k([], qrels, 10) == 0.0
    summary = evaluate_run({"q1": ranking, "q2": ["a"]}, {"q1": qrels, "q2": {"z": 0}})
    assert summary["queries"] == 1 and summary["ndcg@10"] == pytest.approx(dcg / idcg)
