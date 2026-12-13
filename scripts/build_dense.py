"""Offline step of dense retrieval: embed every document of a collection with BGE-M3 and
build the FAISS index.

    python -m scripts.build_dense                 # all collections that have no embeddings yet
    python -m scripts.build_dense scifact --force

Writes into ``data/<name>/``

    embeddings.npy   float32 [n_docs, 1024], unit length, row i = document i + 1
    faiss.index      IndexFlatIP over the same rows (inner product = cosine)
    dense.json       model name, dimension, build time

Doing this offline is what keeps the interactive system fast: at query time only the query
itself has to go through the encoder.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from backend import config
from backend.corpus import collection_dirs
from backend.ir_core import InvertedIndex
from backend.models import get_encoder

MAX_CHARS = 6000   # the encoder reads at most EMBED_MAX_TOKENS tokens; no need to pass more text


def build(directory, force: bool, batch_size: int) -> None:
    meta = json.loads((directory / "collection.json").read_text(encoding="utf-8"))
    emb_path = directory / "embeddings.npy"
    if emb_path.exists() and not force:
        print(f"[{meta['name']}] embeddings exist (use --force to rebuild)")
        return
    index_path = Path(meta.get("index", "index.sqlite"))
    index = InvertedIndex(index_path if index_path.is_absolute() else directory / index_path)
    print(f"[{meta['name']}] encoding {index.n_docs} documents with {config.EMBED_MODEL} ...")
    texts = [""] * index.n_docs
    for doc_id in range(1, index.n_docs + 1):
        texts[doc_id - 1] = index.doc_text(doc_id)[:MAX_CHARS]
    index.db.close()

    encoder = get_encoder()
    started = time.time()
    # longest first: batches of similar length waste less padding, and an out-of-memory
    # error would show up immediately instead of at the end
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    vectors = np.zeros((len(texts), 0), dtype=np.float32)
    done = 0
    chunk = 2000
    for start in range(0, len(order), chunk):
        ids = order[start:start + chunk]
        part = encoder.encode([texts[i] for i in ids], batch_size=batch_size)
        if vectors.shape[1] == 0:
            vectors = np.zeros((len(texts), part.shape[1]), dtype=np.float32)
        vectors[ids] = part
        done += len(ids)
        rate = done / max(time.time() - started, 1e-6)
        print(f"  {done:>7}/{len(texts)}  {rate:6.1f} docs/s", flush=True)
    seconds = round(time.time() - started, 1)

    import faiss
    faiss_index = faiss.IndexFlatIP(vectors.shape[1])
    faiss_index.add(vectors)
    np.save(emb_path, vectors)
    faiss.write_index(faiss_index, str(directory / "faiss.index"))
    (directory / "dense.json").write_text(json.dumps({
        "model": config.EMBED_MODEL, "dim": int(vectors.shape[1]), "n_docs": int(vectors.shape[0]),
        "max_tokens": config.EMBED_MAX_TOKENS, "device": encoder.device, "fp16": config.FP16,
        "encode_seconds": seconds, "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2), encoding="utf-8")
    print(f"  done in {seconds}s -> {emb_path.name} {vectors.shape}, faiss.index")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("collections", nargs="*", help="collection names (default: all)")
    parser.add_argument("--force", action="store_true", help="rebuild existing embeddings")
    parser.add_argument("--batch-size", type=int, default=config.EMBED_BATCH)
    args = parser.parse_args()
    dirs = [d for d in collection_dirs() if not args.collections or d.name in args.collections]
    if not dirs:
        raise SystemExit("No collections found - run python -m scripts.prepare_data first.")
    for directory in dirs:
        build(directory, args.force, args.batch_size)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
