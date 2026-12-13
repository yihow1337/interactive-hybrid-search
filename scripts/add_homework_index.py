"""Register an index that was built by the homework programs (HW#1-#3) as a collection.

    python -m scripts.add_homework_index D:\\hw\\hw3\\rag_hw3\\index\\index.sqlite
    python -m scripts.build_dense clueweb09          # then embed its pages (14 min on an RTX 2060)

The term project keeps the on-disk format of the homework index, so nothing is converted or
copied: ``data/<name>/collection.json`` simply points to the existing ``index.sqlite``, which
is opened read-only.  Only the files this system adds (vocabulary for spelling correction,
embeddings, FAISS index) are written to ``data/<name>/``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from backend import config
from backend.ir_core import InvertedIndex
from backend.spell import build_vocab

SAMPLES = ["arnold arboretum", "112590044", "open source AND linux", '"new york" hotels',
           "contrail formation temperature", "st patrick's cathedral architect"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("index", type=Path, help="path of the homework index.sqlite")
    parser.add_argument("--name", default="clueweb09")
    parser.add_argument("--title", default="ClueWeb09 (homework)")
    args = parser.parse_args()

    index_path = args.index.resolve()
    index = InvertedIndex(index_path)
    out_dir = config.DATA_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    source = ", ".join(index.meta.get("source_files", [])) or index.meta.get("source", "")
    meta = {
        "name": args.name, "title": args.title,
        "description": f"{index.n_docs:,} Web pages of ClueWeb09 ({source}) - the collection and the "
                       "inverted index of the programming exercises, used as they are.",
        "index": str(index_path), "samples": SAMPLES,
    }
    (out_dir / "collection.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.name}] {index.n_docs} documents, {index.meta.get('n_terms')} terms -> {out_dir}")
    n_words = build_vocab(index, out_dir / "vocab.tsv", min_df=2)
    print(f"  {n_words} surface words scanned for spelling correction")
    print(f"Next: python -m scripts.build_dense {args.name}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
