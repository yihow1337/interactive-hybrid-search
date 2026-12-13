"""HW#2 component - query processing and ranked search over the HW#1 inverted index.

    python -m backend.ir_core.search --index data/scifact/index.sqlite -v "gene expression"

This is the search function of the programming exercises.  Two things were added for the
term project, the rest is unchanged:

* ``SearchEngine.rank`` also accepts ``{term: weight}`` instead of a list of terms, which is
  what relevance feedback (Rocchio) and query expansion (RM3) produce;
* ``InvertedIndex.term_freqs`` returns the term frequencies of one document (the forward
  view of the index, needed to build document vectors for feedback).

Ranking: vector space model, TF-IDF weights, cosine similarity (as specified in HW#2)

    w_ij = (1 + log10 tf_ij) * log10(N / df_i)          sim(d_j, q) = d_j . q / (|d_j| |q|)

Query types
    free text        Hong Kong business
    Boolean          open source AND Linux      software engineer OR project manager
    phrase           "new york"                 (uses the positions stored in the index)
Optional weighting scheme: ``--scheme bm25`` (Okapi BM25, k1 = 1.2, b = 0.75).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
import zlib
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .index_builder import decode_doc_tf, decode_postings
from .text_processing import Tokenizer, TokenizerConfig

BM25_K1 = 1.2
BM25_B = 0.75


@dataclass
class SearchHit:
    doc_id: int      # doc#  (1-based position in the collection)
    score: float     # cosine similarity (or BM25 score)
    docno: str = ""  # ClueWeb09 WARC-TREC-ID
    url: str = ""
    title: str = ""


class InvertedIndex:
    """Read-only access to ``index.sqlite`` (terms are fetched on demand, not preloaded)."""

    def __init__(self, db_path: Path):
        if not Path(db_path).exists():
            raise FileNotFoundError(f"{db_path} not found - build the index first.")
        self.db = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, check_same_thread=False)
        self.meta = {k: json.loads(v) for k, v in self.db.execute("SELECT key, value FROM meta")}
        self.n_docs: int = self.meta["n_docs"]
        self.avg_doc_len: float = self.meta["avg_doc_len"]
        self.tokenizer = Tokenizer(TokenizerConfig(**self.meta["tokenizer"]))
        self.norms: dict[int, float] = {}
        self.doc_len: dict[int, int] = {}
        for doc_id, n_tokens, norm in self.db.execute("SELECT doc_id, n_tokens, norm FROM docs"):
            self.norms[doc_id] = norm
            self.doc_len[doc_id] = n_tokens
        self.postings = lru_cache(maxsize=256)(self._postings)   # with positions (phrase queries)
        self.doc_tfs = lru_cache(maxsize=4096)(self._doc_tfs)    # (doc, tf) only (ranking)
        self.term_freqs = lru_cache(maxsize=2048)(self._term_freqs)  # forward view of one document

    def _postings(self, term: str):
        row = self.db.execute("SELECT postings FROM terms WHERE term=?", (term,)).fetchone()
        return decode_postings(row[0]) if row else []

    def _doc_tfs(self, term: str):
        row = self.db.execute("SELECT postings FROM terms WHERE term=?", (term,)).fetchone()
        return decode_doc_tf(row[0]) if row else []

    @lru_cache(maxsize=65536)
    def df(self, term: str) -> int:
        row = self.db.execute("SELECT df FROM terms WHERE term=?", (term,)).fetchone()
        return row[0] if row else 0

    def idf(self, term: str) -> float:
        df = self.df(term)
        return math.log10(self.n_docs / df) if df else 0.0

    def doc_info(self, doc_id: int) -> tuple[str, str, str]:
        row = self.db.execute("SELECT docno, url, title FROM docs WHERE doc_id=?", (doc_id,)).fetchone()
        return row if row else ("", "", "")

    def doc_text(self, doc_id: int) -> str:
        row = self.db.execute("SELECT text FROM docs WHERE doc_id=?", (doc_id,)).fetchone()
        return zlib.decompress(row[0]).decode("utf-8") if row else ""

    def _term_freqs(self, doc_id: int) -> dict[str, int]:
        """{term: tf} of one document.  The index is inverted, so the forward view is
        recovered by tokenizing the cached document text exactly as the indexer did."""
        return dict(Counter(self.tokenizer.terms(self.doc_text(doc_id))))

    def doc_chunks(self, doc_id: int) -> list[tuple[int, int, str]]:
        return self.db.execute("SELECT chunk_id, seq, text FROM chunks WHERE doc_id=? ORDER BY seq",
                               (doc_id,)).fetchall()

    def iter_chunks(self):
        yield from self.db.execute(
            "SELECT c.chunk_id, c.doc_id, c.seq, c.text, d.docno, d.url, d.title "
            "FROM chunks c JOIN docs d USING (doc_id) ORDER BY c.chunk_id")


class SearchEngine:
    _OPERATOR_RE = re.compile(r"\s+(AND|OR)\s+")
    _PHRASE_RE = re.compile(r'"([^"]+)"')

    def __init__(self, index: InvertedIndex):
        self.index = index

    # ------------------------------------------------------------------ ranking
    def rank(self, terms: list[str] | dict[str, float], top_k: int = 10, scheme: str = "tfidf",
             candidates: set[int] | None = None) -> list[SearchHit]:
        """Term-at-a-time scoring of ``terms``; ``candidates`` restricts the result set.

        ``terms`` is the list of query terms (a repeated term counts twice) or a weighted
        query ``{term: weight}``; terms whose weight is not positive are ignored.
        """
        index = self.index
        q_tf = Counter(terms) if not isinstance(terms, dict) else {t: w for t, w in terms.items() if w > 0}
        scores: dict[int, float] = {}
        q_norm_sq = 0.0
        for term, tf_q in q_tf.items():
            plist = index.doc_tfs(term)
            if not plist:
                continue
            df = len(plist)
            if scheme == "bm25":
                idf = math.log(1.0 + (index.n_docs - df + 0.5) / (df + 0.5))
                k1, b = BM25_K1, BM25_B
                for doc_id, tf in plist:
                    if candidates is not None and doc_id not in candidates:
                        continue
                    denom = tf + k1 * (1 - b + b * index.doc_len[doc_id] / index.avg_doc_len)
                    scores[doc_id] = scores.get(doc_id, 0.0) + tf_q * idf * tf * (k1 + 1) / denom
            else:
                idf = math.log10(index.n_docs / df)
                w_q = ((1.0 + math.log10(tf_q)) if tf_q >= 1 else tf_q) * idf
                q_norm_sq += w_q * w_q
                for doc_id, tf in plist:
                    if candidates is not None and doc_id not in candidates:
                        continue
                    scores[doc_id] = scores.get(doc_id, 0.0) + w_q * (1.0 + math.log10(tf)) * idf
        if scheme != "bm25":
            q_norm = math.sqrt(q_norm_sq)
            for doc_id in scores:
                d_norm = index.norms.get(doc_id, 0.0)
                scores[doc_id] = scores[doc_id] / (d_norm * q_norm) if d_norm and q_norm else 0.0
            if candidates and not any(scores.values()):
                # every query term occurs in every document (idf = 0): keep the Boolean matches
                scores = {doc_id: 0.0 for doc_id in candidates}
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [SearchHit(doc_id, score, *index.doc_info(doc_id)) for doc_id, score in ranked]

    def search_free_text(self, query: str, top_k: int = 10, scheme: str = "tfidf") -> list[SearchHit]:
        """Plain vector-space search (no operator parsing) - used by the RAG retriever."""
        return self.rank(self.index.tokenizer.terms(query), top_k, scheme)

    # ------------------------------------------------------------------ Boolean / phrase
    def _docs_with_all(self, terms: list[str]) -> set[int]:
        result: set[int] | None = None
        for term in sorted(set(terms), key=self.index.df):  # rarest term first
            docs = {doc_id for doc_id, _ in self.index.doc_tfs(term)}
            result = docs if result is None else result & docs
            if not result:
                return set()
        return result or set()

    def docs_with_phrase(self, phrase: str) -> set[int]:
        tokens = self.index.tokenizer.tokenize(phrase)
        if not tokens:
            return set()
        first_pos = tokens[0][1]
        offsets = [(term, pos - first_pos) for term, pos in tokens]
        result = set()
        candidates = self._docs_with_all([t for t, _ in offsets])
        position_sets = [{d: set(p) for d, _, p in self.index.postings(t) if d in candidates} for t, _ in offsets]
        for doc_id in candidates:
            for start in position_sets[0][doc_id]:
                if all(start + off in position_sets[i][doc_id] for i, (_, off) in enumerate(offsets)):
                    result.add(doc_id)
                    break
        return result

    def _operand_docs(self, operand: str) -> set[int]:
        docs: set[int] | None = None
        for phrase in self._PHRASE_RE.findall(operand):
            matched = self.docs_with_phrase(phrase)
            docs = matched if docs is None else docs & matched
        rest = self.index.tokenizer.terms(self._PHRASE_RE.sub(" ", operand))
        if rest:
            matched = self._docs_with_all(rest)
            docs = matched if docs is None else docs & matched
        return docs or set()

    def parse(self, query: str) -> tuple[list[str], set[int] | None]:
        """Split a query into its ranking terms and its Boolean / phrase constraint.

        Returns ``(terms, candidates)``: ``candidates`` is ``None`` for a free-text query,
        otherwise the set of documents that satisfy the phrases ("...") and the AND / OR
        operators (evaluated left to right).  The hybrid pipeline applies the same set as a
        filter to the dense ranking.
        """
        query = query.strip()
        has_operator = bool(self._OPERATOR_RE.search(query))
        has_phrase = bool(self._PHRASE_RE.search(query))
        terms = self.index.tokenizer.terms(self._OPERATOR_RE.sub(" ", query).replace('"', " "))
        if not has_operator and not has_phrase:
            return terms, None
        parts = self._OPERATOR_RE.split(query)  # [operand, OP, operand, OP, ...]
        docs = self._operand_docs(parts[0])
        for op, operand in zip(parts[1::2], parts[2::2]):
            other = self._operand_docs(operand)
            docs = docs & other if op == "AND" else docs | other
        return terms, docs

    @classmethod
    def plain_text(cls, query: str) -> str:
        """The query without operators and quotes (what the neural models are given)."""
        return re.sub(r"\s+", " ", cls._OPERATOR_RE.sub(" ", query).replace('"', " ")).strip()

    def search(self, query: str, top_k: int = 10, scheme: str = "tfidf") -> list[SearchHit]:
        """Free text, phrase ("...") and simple Boolean (AND / OR, evaluated left to right)."""
        terms, docs = self.parse(query)
        if docs is None:
            return self.rank(terms, top_k, scheme)
        if not docs:
            return []
        return self.rank(terms, top_k, scheme, candidates=docs)


def print_hits(hits: list[SearchHit], verbose: bool = False) -> None:
    if not hits:
        print("(no matching documents)")
    for hit in hits:
        line = f"{hit.doc_id}\t{hit.score:.3f}"
        if verbose:
            line += f"\t{hit.docno}\t{hit.title[:70]}"
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", nargs="*", help="query text (omit for interactive mode)")
    parser.add_argument("--index", type=Path, required=True, help="path of index.sqlite")
    parser.add_argument("-k", "--top-k", type=int, default=10)
    parser.add_argument("--scheme", choices=["tfidf", "bm25"], default="tfidf")
    parser.add_argument("-v", "--verbose", action="store_true", help="also print Document ID and title")
    args = parser.parse_args()
    engine = SearchEngine(InvertedIndex(args.index))
    if args.query:
        print_hits(engine.search(" ".join(args.query), args.top_k, args.scheme), args.verbose)
        return
    print(f"{engine.index.n_docs} documents indexed. Empty line to quit.")
    while True:
        try:
            query = input("cmd> ").strip()
        except EOFError:
            break
        if not query:
            break
        print_hits(engine.search(query, args.top_k, args.scheme), args.verbose)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if not sys.stdin.isatty():  # prompts piped in from a file or script are read as UTF-8
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    main()
