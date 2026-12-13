"""HW#1 component - build a positional inverted index.

This is the indexer of the programming exercises with one change: instead of reading
ClueWeb09 WARC files itself, ``build`` takes any iterable of documents, so the same code
indexes the BEIR test collections.  The on-disk format is unchanged, which means an index
built by the homework (``index.sqlite`` of HW#1-#3) can be opened by this system as it is.

Outputs (in ``index_dir``)
    index.sqlite     terms(term, df, cf, postings)    postings = zlib(uint32[doc, tf, pos...])
                     docs(doc_id, docno, url, title, n_tokens, norm, text)
                     chunks(chunk_id, doc_id, seq, text)   (passage table of HW#3, optional)
                     meta(key, value)
    dictionary.txt   sorted vocabulary, one term per line                     (HW#1 format)
    postings.txt     term, df: <doc1, tf: <pos1, pos2, ...>; doc2, tf: <...>; ...>   (HW#1 format)
                     (the two text files are only written with ``text_export=True``)

Document IDs (doc#) are 1-based and follow the order of the input; the external identifier
of every document (BEIR ``_id`` / ClueWeb09 WARC-TREC-ID) is kept in ``docs.docno``.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
import zlib
from array import array
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .text_processing import Tokenizer, TokenizerConfig, chunk_text


@dataclass
class SourceDocument:
    docno: str        # external identifier
    title: str
    text: str         # the text that is indexed (title included)
    url: str = ""


SCHEMA = """
CREATE TABLE meta   (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE docs   (doc_id INTEGER PRIMARY KEY, docno TEXT UNIQUE, url TEXT, title TEXT,
                     n_tokens INTEGER, norm REAL, text BLOB);
CREATE TABLE terms  (term TEXT PRIMARY KEY, df INTEGER, cf INTEGER, postings BLOB) WITHOUT ROWID;
CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, doc_id INTEGER, seq INTEGER, text TEXT);
CREATE INDEX chunks_doc ON chunks(doc_id);
"""


def decode_postings(blob: bytes) -> list[tuple[int, int, array]]:
    """zlib(uint32[doc, tf, pos1..pos_tf, doc, tf, ...]) -> [(doc_id, tf, positions), ...]"""
    flat = array("I")
    flat.frombytes(zlib.decompress(blob))
    out = []
    i, n = 0, len(flat)
    while i < n:
        doc_id, tf = flat[i], flat[i + 1]
        out.append((doc_id, tf, flat[i + 2: i + 2 + tf]))
        i += 2 + tf
    return out


def decode_doc_tf(blob: bytes) -> list[tuple[int, int]]:
    """Like ``decode_postings`` but skips the positions: [(doc_id, tf), ...] (used for ranking)."""
    flat = array("I")
    flat.frombytes(zlib.decompress(blob))
    out = []
    i, n = 0, len(flat)
    while i < n:
        tf = flat[i + 1]
        out.append((flat[i], tf))
        i += 2 + tf
    return out


def build(documents: Iterable[SourceDocument], index_dir: Path, tok_cfg: TokenizerConfig | None = None,
          text_export: bool = False, chunk_chars: int = 0, chunk_overlap: int = 120,
          source: str = "") -> dict:
    """Index ``documents`` into ``index_dir``.  ``chunk_chars > 0`` also fills the passage
    table used by the RAG homework; the search system itself does not need it."""
    tok_cfg = tok_cfg or TokenizerConfig()
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    db_path = index_dir / "index.sqlite"
    for stale in (db_path, index_dir / "dictionary.txt", index_dir / "postings.txt"):
        stale.unlink(missing_ok=True)

    started = time.time()
    tokenizer = Tokenizer(tok_cfg)
    db = sqlite3.connect(db_path)
    db.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;" + SCHEMA)

    # term -> flat uint32 array [doc, tf, pos..., doc, tf, pos..., ...]; doc IDs ascend
    # because documents are processed in order, so no sorting of postings is needed.
    postings: dict[str, array] = defaultdict(lambda: array("I"))
    df: dict[str, int] = defaultdict(int)
    n_docs = n_tokens = n_chunks = 0

    for doc in documents:
        n_docs += 1
        doc_id = n_docs
        per_term: dict[str, list[int]] = defaultdict(list)
        tokens = tokenizer.tokenize(doc.text)
        for term, pos in tokens:
            per_term[term].append(pos)
        for term, positions in per_term.items():
            flat = postings[term]
            flat.append(doc_id)
            flat.append(len(positions))
            flat.extend(positions)
            df[term] += 1
        n_tokens += len(tokens)
        db.execute("INSERT INTO docs VALUES (?,?,?,?,?,?,?)",
                   (doc_id, doc.docno, doc.url, doc.title, len(tokens), 0.0,
                    zlib.compress(doc.text.encode("utf-8"), 6)))
        if chunk_chars > 0:
            chunks = chunk_text(doc.text, chunk_chars, chunk_overlap)
            db.executemany("INSERT INTO chunks (doc_id, seq, text) VALUES (?,?,?)",
                           [(doc_id, seq, text) for seq, text in enumerate(chunks)])
            n_chunks += len(chunks)
        if n_docs % 2000 == 0:
            print(f"  {n_docs:>7} docs  {len(postings):>9} terms  {time.time() - started:6.0f}s", flush=True)

    # ---- write the dictionary + postings, and accumulate document vector lengths (HW#2)
    #      w_ij = (1 + log10 tf_ij) * log10(N / df_i)
    norms = [0.0] * (n_docs + 1)
    vocabulary = sorted(postings)
    dict_f = open(index_dir / "dictionary.txt", "w", encoding="utf-8", newline="\n") if text_export else None
    post_f = open(index_dir / "postings.txt", "w", encoding="utf-8", newline="\n") if text_export else None
    rows = []
    for term in vocabulary:
        flat = postings[term]
        idf = math.log10(n_docs / df[term])
        entries = []
        i, n = 0, len(flat)
        while i < n:
            doc_id, tf = flat[i], flat[i + 1]
            w = (1.0 + math.log10(tf)) * idf
            norms[doc_id] += w * w
            if post_f:
                entries.append(f"{doc_id}, {tf}: <{', '.join(map(str, flat[i + 2: i + 2 + tf]))}>")
            i += 2 + tf
        if text_export:
            dict_f.write(term + "\n")
            post_f.write(f"{term}, {df[term]}: <{'; '.join(entries)}>\n")
        rows.append((term, df[term], len(flat) - 2 * df[term], zlib.compress(flat.tobytes(), 6)))
        if len(rows) >= 20000:
            db.executemany("INSERT INTO terms VALUES (?,?,?,?)", rows)
            rows.clear()
    db.executemany("INSERT INTO terms VALUES (?,?,?,?)", rows)
    if text_export:
        dict_f.close()
        post_f.close()
    db.executemany("UPDATE docs SET norm=? WHERE doc_id=?",
                   [(math.sqrt(norms[d]), d) for d in range(1, n_docs + 1)])

    stats = {
        "n_docs": n_docs, "n_terms": len(vocabulary), "n_tokens": n_tokens, "n_chunks": n_chunks,
        "avg_doc_len": n_tokens / max(n_docs, 1),
        "tokenizer": tok_cfg.to_dict(),
        "chunk_chars": chunk_chars, "chunk_overlap": chunk_overlap,
        "source": source,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "build_seconds": round(time.time() - started, 2),
    }
    db.executemany("INSERT INTO meta VALUES (?,?)", [(k, json.dumps(v)) for k, v in stats.items()])
    db.commit()
    db.close()
    return stats
