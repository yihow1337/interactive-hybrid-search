"""API tests on a tiny BM25-only collection (no embeddings, so no neural model is loaded).

    python -m pytest tests -q
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from backend import app as app_module
from backend import config
from backend.ir_core import SourceDocument, build

DOCS = [
    ("d1", "Insulin and diabetes", "Insulin resistance is the main cause of type 2 diabetes. Insulin lowers blood glucose."),
    ("d2", "Diabetes diet", "A plant based diet improves blood glucose control in patients with diabetes."),
    ("d3", "Heart disease", "Saturated fat raises cholesterol and the risk of heart disease and myocardial infarction."),
    ("d4", "Heart attack", "A heart attack, or myocardial infarction, happens when a coronary artery is blocked."),
    ("d5", "Exercise", "Regular exercise lowers blood pressure and improves insulin sensitivity."),
    ("d6", "Glucose", "Blood glucose rises after a meal; the pancreas then releases insulin."),
]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("data")
    col_dir = data_dir / "tiny"
    build((SourceDocument(docno, title, f"{title}\n{text}") for docno, title, text in DOCS), col_dir)
    (col_dir / "collection.json").write_text(json.dumps({
        "name": "tiny", "title": "Tiny", "description": "six documents", "index": "index.sqlite",
        "samples": ["heart attack"]}), encoding="utf-8")
    (col_dir / "queries.jsonl").write_text(json.dumps({"_id": "q1", "text": "heart attack"}) + "\n", encoding="utf-8")
    (col_dir / "qrels.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td4\t2\nq1\td3\t1\n", encoding="utf-8")

    patch = pytest.MonkeyPatch()
    patch.setattr(config, "DATA_DIR", data_dir)
    patch.setattr(app_module, "_warm_up", lambda: None)
    app_module.collections.clear()
    with TestClient(app_module.app) as test_client:
        yield test_client
    app_module.collections.clear()
    patch.undo()


def search(client, **body):
    resp = client.post("/api/search", json={"collection": "tiny", "mode": "bm25", "rerank": False, **body})
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_collections(client):
    cols = client.get("/api/collections").json()
    assert [c["name"] for c in cols] == ["tiny"]
    assert cols[0]["n_docs"] == 6 and cols[0]["has_dense"] is False and cols[0]["n_test_queries"] == 1


def test_search_returns_ranked_results_with_evidence(client):
    out = search(client, query="heart attack")
    assert out["mode"] == "bm25" and out["reranked"] is False
    assert [r["docno"] for r in out["results"][:2]] == ["d4", "d3"]
    first = out["results"][0]
    assert first["rank"] == 1 and first["bm25_rank"] == 1 and first["bm25"] > 0
    assert any(seg["h"] for seg in first["snippet"])            # query terms are highlighted
    assert {t["kind"] for t in out["query_terms"]} == {"query"}
    assert "bm25" in out["timings"] and "total" in out["timings"]


def test_test_query_gets_live_metrics(client):
    out = search(client, query="Heart Attack")                  # matched case-insensitively
    assert out["metrics"]["qid"] == "q1"
    assert out["metrics"]["ndcg@10"] == pytest.approx(1.0)
    assert out["metrics"]["relevant_total"] == 2
    assert [r["rel"] for r in out["results"][:2]] == [2, 1]
    assert search(client, query="insulin")["metrics"] is None


def test_hybrid_falls_back_to_bm25_without_embeddings(client):
    out = search(client, query="insulin", mode="hybrid")
    assert out["requested_mode"] == "hybrid" and out["mode"] == "bm25"


def test_relevance_feedback_changes_the_query_and_hides_nonrelevant(client):
    before = search(client, query="heart attack")
    d4 = next(r["doc_id"] for r in before["results"] if r["docno"] == "d4")
    d6 = next((r["doc_id"] for r in search(client, query="glucose")["results"] if r["docno"] == "d6"))
    after = search(client, query="heart attack", relevant=[d4], nonrelevant=[d6])
    kinds = {t["kind"] for t in after["query_terms"]}
    assert "feedback" in kinds                                   # Rocchio added terms of the relevant document
    assert all(r["doc_id"] != d6 for r in after["results"])      # marked non-relevant -> hidden
    marked = next(r for r in after["results"] if r["doc_id"] == d4)
    assert marked["mark"] == "relevant"
    assert after["feedback"]["relevant"] == [d4] and after["feedback"]["alpha"] == config.ROCCHIO_ALPHA


def test_phrase_and_boolean_queries_filter_the_candidates(client):
    out = search(client, query='"myocardial infarction" AND coronary')
    assert out["filtered"] == 1 and [r["docno"] for r in out["results"]] == ["d4"]
    assert search(client, query='"infarction myocardial"')["results"] == []


def test_spelling_suggestion(client):
    out = search(client, query="insullin glucose")
    assert out["did_you_mean"] == "insulin glucose"
    assert search(client, query="insulin glucose")["did_you_mean"] is None


def test_document_endpoint_and_errors(client):
    doc = client.get("/api/collections/tiny/docs/4").json()
    assert doc["docno"] == "d4" and doc["title"] == "Heart attack" and doc["text"].startswith("A heart attack")
    assert client.get("/api/collections/tiny/docs/999").status_code == 404
    assert client.get("/api/collections/nope/docs/1").status_code == 404
    assert client.post("/api/search", json={"collection": "tiny", "query": "   "}).status_code == 400
    assert client.post("/api/search", json={"collection": "tiny", "query": "x", "mode": "magic"}).status_code == 422
    assert client.post("/api/cluster", json={"collection": "tiny", "query": "x", "doc_ids": [1]}).status_code == 400
