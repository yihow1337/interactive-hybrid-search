"""A searchable collection: the HW#1 inverted index, the offline document embeddings with
their FAISS index, and (for the BEIR test collections) the test queries and relevance
judgments.

Layout of ``data/<name>/``

    collection.json   {"name", "title", "description", "index", "samples"}
                      "index" is a path to index.sqlite - relative to this directory, or the
                      absolute path of an index built by the homework programs
    index.sqlite      inverted index + document cache            (scripts/prepare_data.py)
    vocab.tsv         surface words and their document frequency (spelling correction)
    embeddings.npy    float32 [n_docs, dim], row i = document i+1 (scripts/build_dense.py)
    faiss.index       FAISS inner-product index over the same rows
    queries.jsonl     BEIR test queries                          (optional)
    qrels.tsv         BEIR relevance judgments, test split       (optional)
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import numpy as np

from . import config
from .ir_core import InvertedIndex, SearchEngine

_WS_RE = re.compile(r"\s+")


def normalize_query(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


class Collection:
    def __init__(self, directory: Path):
        self.dir = Path(directory)
        meta = json.loads((self.dir / "collection.json").read_text(encoding="utf-8"))
        self.name: str = meta["name"]
        self.title: str = meta.get("title", self.name)
        self.description: str = meta.get("description", "")
        self.samples: list[str] = meta.get("samples", [])
        index_path = Path(meta.get("index", "index.sqlite"))
        if not index_path.is_absolute():
            index_path = self.dir / index_path
        self.index = InvertedIndex(index_path)
        self.engine = SearchEngine(self.index)
        self.n_docs: int = self.index.n_docs

        # external identifiers (BEIR _id / ClueWeb09 WARC-TREC-ID)
        self.docnos: dict[int, str] = {}
        self.doc_ids: dict[str, int] = {}
        for doc_id, docno in self.index.db.execute("SELECT doc_id, docno FROM docs"):
            self.docnos[doc_id] = docno
            self.doc_ids[docno] = doc_id

        # ---- dense side (optional until build_dense.py has been run)
        self.embeddings: np.ndarray | None = None
        self.faiss = None
        self.dense_meta: dict = {}
        self._faiss_lock = threading.Lock()
        emb_path = self.dir / "embeddings.npy"
        if emb_path.exists():
            self.embeddings = np.load(emb_path).astype(np.float32, copy=False)
            if self.embeddings.shape[0] != self.n_docs:
                raise ValueError(f"{emb_path}: {self.embeddings.shape[0]} rows but the index has "
                                 f"{self.n_docs} documents - run scripts/build_dense.py again")
            meta_path = self.dir / "dense.json"
            if meta_path.exists():
                self.dense_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            import faiss
            faiss_path = self.dir / "faiss.index"
            if faiss_path.exists():
                self.faiss = faiss.read_index(str(faiss_path))
            else:
                self.faiss = faiss.IndexFlatIP(self.embeddings.shape[1])
                self.faiss.add(self.embeddings)

        # ---- test queries and relevance judgments (optional)
        self.queries: dict[str, str] = {}
        self.qrels: dict[str, dict[str, int]] = {}
        queries_path, qrels_path = self.dir / "queries.jsonl", self.dir / "qrels.tsv"
        if queries_path.exists() and qrels_path.exists():
            with open(qrels_path, encoding="utf-8") as f:
                next(f, None)  # header
                for line in f:
                    qid, docno, rel = line.rstrip("\n").split("\t")
                    self.qrels.setdefault(qid, {})[docno] = int(rel)
            with open(queries_path, encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    if row["_id"] in self.qrels:
                        self.queries[row["_id"]] = row["text"]
        self._qid_by_text = {normalize_query(text): qid for qid, text in self.queries.items()}

        self._speller = None
        self._speller_lock = threading.Lock()
        self._common_words: set[str] | None = None

    # ------------------------------------------------------------------ documents
    @property
    def has_dense(self) -> bool:
        return self.embeddings is not None

    def doc_vectors(self, doc_ids: list[int]) -> np.ndarray:
        """Embeddings of the given documents, shape [len(doc_ids), dim]."""
        assert self.embeddings is not None
        if not doc_ids:
            return np.zeros((0, self.embeddings.shape[1]), dtype=np.float32)
        return self.embeddings[np.asarray(doc_ids, dtype=np.int64) - 1]

    def body(self, doc_id: int, title: str | None = None) -> str:
        """Document text without the leading title line (BEIR documents are indexed as
        ``title\\ntext``)."""
        text = self.index.doc_text(doc_id)
        if title is None:
            title = self.index.doc_info(doc_id)[2]
        if title and text.startswith(title):
            rest = text[len(title):].lstrip()
            return rest or text
        return text

    # ------------------------------------------------------------------ dense search
    def dense_search(self, q_vec: np.ndarray, k: int, candidates: set[int] | None = None
                     ) -> list[tuple[int, float]]:
        """Nearest documents by inner product (= cosine, the vectors are normalised).
        With ``candidates`` the search is exact over that subset instead of going to FAISS."""
        assert self.embeddings is not None
        q = np.ascontiguousarray(q_vec, dtype=np.float32).reshape(1, -1)
        if candidates is not None:
            if not candidates:
                return []
            ids = np.fromiter(candidates, dtype=np.int64, count=len(candidates))
            scores = self.embeddings[ids - 1] @ q[0]
            order = np.argsort(-scores, kind="stable")[:k]
            return [(int(ids[i]), float(scores[i])) for i in order]
        with self._faiss_lock:
            scores, rows = self.faiss.search(q, min(k, self.n_docs))
        return [(int(row) + 1, float(score)) for row, score in zip(rows[0], scores[0]) if row >= 0]

    # ------------------------------------------------------------------ judgments
    def find_query_id(self, text: str) -> str | None:
        """ID of the test query with exactly this text (enables live metrics in the UI)."""
        return self._qid_by_text.get(normalize_query(text))

    def judgments(self, qid: str) -> dict[int, int]:
        """{doc_id: relevance grade} of one test query."""
        return {self.doc_ids[docno]: rel for docno, rel in self.qrels.get(qid, {}).items()
                if docno in self.doc_ids}

    # ------------------------------------------------------------------ spelling
    @property
    def speller(self):
        with self._speller_lock:
            if self._speller is None:
                from .spell import SpellChecker
                self._speller = SpellChecker.for_collection(self)
            return self._speller

    @property
    def common_words(self) -> set[str]:
        """Surface words found in more than 10% of the documents: too general to describe
        a cluster of results (the same threshold RM3 uses for expansion terms)."""
        if self._common_words is None:
            limit = config.RM3_MAX_DF_RATIO * self.n_docs
            self._common_words = {word for word, df in self.speller.vocab.items() if df > limit}
        return self._common_words

    def info(self) -> dict:
        return {
            "name": self.name, "title": self.title, "description": self.description,
            "n_docs": self.n_docs, "n_terms": self.index.meta.get("n_terms"),
            "avg_doc_len": round(self.index.avg_doc_len, 1),
            "has_dense": self.has_dense, "embed_model": self.dense_meta.get("model"),
            "n_test_queries": len(self.queries), "samples": self.samples,
        }


def collection_dirs() -> list[Path]:
    if not config.DATA_DIR.exists():
        return []
    return sorted(p for p in config.DATA_DIR.iterdir()
                  if p.is_dir() and not p.name.startswith("_") and (p / "collection.json").exists())


def load_collections() -> dict[str, Collection]:
    return {col.name: col for col in (Collection(p) for p in collection_dirs())}
