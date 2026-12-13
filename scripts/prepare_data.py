"""Download the BEIR test collections and index them with the HW#1 indexer.

    python -m scripts.prepare_data                    # scifact + nfcorpus
    python -m scripts.prepare_data --datasets scifact
    python -m scripts.prepare_data --text-export      # also write dictionary.txt / postings.txt

For every dataset this creates ``data/<name>/`` with

    index.sqlite     positional inverted index + document cache (same format as the homework)
    queries.jsonl    test queries that have relevance judgments
    qrels.tsv        relevance judgments of the test split
    vocab.tsv        surface vocabulary for spelling correction
    collection.json  description shown in the user interface

A document is indexed as ``title + "\\n" + text``, which is how BEIR evaluates BM25.
The downloaded archives are kept in ``data/_raw/``.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import httpx

from backend import config
from backend.ir_core import InvertedIndex, SourceDocument, build
from backend.spell import build_vocab

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
DATASETS = {
    "scifact": {
        "title": "SciFact",
        "description": "5,183 abstracts of scientific papers; the queries are scientific claims "
                       "to be verified (BEIR, 300 test queries).",
    },
    "nfcorpus": {
        "title": "NFCorpus",
        "description": "3,633 medical abstracts from PubMed; the queries are nutrition and health "
                       "topics from NutritionFacts.org (BEIR, 323 test queries).",
    },
}


def download(name: str, raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / f"{name}.zip"
    if target.exists() and zipfile.is_zipfile(target):
        return target
    url = BEIR_URL.format(name=name)
    print(f"  downloading {url}")
    # httpx verifies TLS against the certifi bundle; the certificate store that Python uses
    # by default on Windows does not know the issuer of this server's certificate
    partial = target.with_suffix(".part")
    with httpx.stream("GET", url, timeout=120, follow_redirects=True) as resp:
        resp.raise_for_status()
        with open(partial, "wb") as out:
            for chunk in resp.iter_bytes(1 << 20):
                out.write(chunk)
    partial.replace(target)
    return target


def read_member(archive: zipfile.ZipFile, name: str, member: str) -> io.TextIOWrapper:
    """Open one known file of the archive as text (nothing is extracted to disk)."""
    return io.TextIOWrapper(archive.open(f"{name}/{member}"), encoding="utf-8")


def iter_corpus(archive: zipfile.ZipFile, name: str):
    with read_member(archive, name, "corpus.jsonl") as f:
        for line in f:
            row = json.loads(line)
            title = " ".join((row.get("title") or "").split())
            text = (row.get("text") or "").strip()
            yield SourceDocument(docno=str(row["_id"]), title=title,
                                 text=f"{title}\n{text}" if title else text)


def pick_samples(queries: dict[str, str], qrels: dict[str, dict], n: int = 8) -> list[str]:
    """A few short test queries with several relevant documents, as examples in the UI."""
    scored = sorted(((sum(1 for r in qrels[qid].values() if r > 0), qid) for qid in queries), reverse=True)
    short = [queries[qid] for count, qid in scored if count >= 2 and 2 <= len(queries[qid].split()) <= 9]
    step = max(len(short) // n, 1)
    return short[::step][:n]


def prepare(name: str, text_export: bool) -> None:
    spec = DATASETS[name]
    out_dir = config.DATA_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_path = download(name, config.DATA_DIR / "_raw" / name)
    with zipfile.ZipFile(archive_path) as archive:
        print("  indexing ...")
        stats = build(iter_corpus(archive, name), out_dir, text_export=text_export, source=f"BEIR/{name}")
        print(f"  {stats['n_docs']} documents, {stats['n_terms']} terms, {stats['n_tokens']} tokens, "
              f"avg length {stats['avg_doc_len']:.1f}, {stats['build_seconds']}s")

        qrels: dict[str, dict[str, int]] = {}
        with read_member(archive, name, "qrels/test.tsv") as f, \
                open(out_dir / "qrels.tsv", "w", encoding="utf-8", newline="\n") as out:
            out.write(next(f).rstrip("\r\n") + "\n")  # header: query-id, corpus-id, score
            for line in f:
                qid, docno, rel = line.rstrip("\r\n").split("\t")
                qrels.setdefault(qid, {})[docno] = int(rel)
                out.write(f"{qid}\t{docno}\t{rel}\n")
        queries: dict[str, str] = {}
        with read_member(archive, name, "queries.jsonl") as f, \
                open(out_dir / "queries.jsonl", "w", encoding="utf-8", newline="\n") as out:
            for line in f:
                row = json.loads(line)
                if str(row["_id"]) in qrels:
                    queries[str(row["_id"])] = row["text"]
                    out.write(json.dumps({"_id": str(row["_id"]), "text": row["text"]}, ensure_ascii=False) + "\n")
    print(f"  {len(queries)} test queries, {sum(len(v) for v in qrels.values())} judgments")

    index = InvertedIndex(out_dir / "index.sqlite")
    n_words = build_vocab(index, out_dir / "vocab.tsv")
    index.db.close()
    print(f"  {n_words} surface words for spelling correction")

    meta = {"name": name, "title": spec["title"], "description": spec["description"],
            "index": "index.sqlite", "samples": pick_samples(queries, qrels)}
    (out_dir / "collection.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--text-export", action="store_true",
                        help="also write dictionary.txt / postings.txt in the HW#1 format")
    args = parser.parse_args()
    for name in args.datasets:
        print(f"[{name}]")
        prepare(name, args.text_export)
    print("Done. Next: python -m scripts.build_dense")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
