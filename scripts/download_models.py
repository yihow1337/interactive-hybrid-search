"""Download the two neural models once, so the server and the offline scripts start fast.

    python -m scripts.download_models

Models (HuggingFace cache, about 4.6 GB in total):
    BAAI/bge-m3               dense retrieval encoder
    BAAI/bge-reranker-v2-m3   cross-encoder re-ranker
"""
from __future__ import annotations

import sys

from backend import config
from backend.models import get_encoder, get_reranker


def main() -> None:
    encoder = get_encoder()
    vec = encoder.encode(["hybrid search"])
    print(f"{config.EMBED_MODEL}: ok, dim={vec.shape[1]}, device={encoder.device}")
    reranker = get_reranker()
    scores = reranker.score("what is hybrid search", ["Hybrid search fuses sparse and dense retrieval.",
                                                      "The weather is nice today."])
    print(f"{config.RERANK_MODEL}: ok, scores={[round(s, 3) for s in scores]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
