"""Central configuration of the hybrid search system.

Every value can be overridden with an environment variable of the same name prefixed by
``HS_`` (e.g. ``HS_RERANK_MODEL=BAAI/bge-reranker-base``, ``HS_DEVICE=cpu``).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(f"HS_{name}", default)


# --------------------------------------------------------------------------- paths
DATA_DIR = Path(_env("DATA_DIR", str(ROOT / "data")))        # one sub-directory per collection
RESULTS_DIR = Path(_env("RESULTS_DIR", str(ROOT / "results")))  # evaluation output
FRONTEND_DIST = ROOT / "frontend" / "dist"                   # built React app served by FastAPI

# --------------------------------------------------------------------------- models
EMBED_MODEL = _env("EMBED_MODEL", "BAAI/bge-m3")               # dense retrieval (1024-d)
RERANK_MODEL = _env("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")  # cross-encoder
DEVICE = _env("DEVICE", "auto")                                # auto | cuda | cpu
FP16 = _env("FP16", "1") == "1"                                # half precision on the GPU
EMBED_MAX_TOKENS = int(_env("EMBED_MAX_TOKENS", "512"))        # document / query truncation
RERANK_MAX_TOKENS = int(_env("RERANK_MAX_TOKENS", "512"))      # query + passage
EMBED_BATCH = int(_env("EMBED_BATCH", "16"))
RERANK_BATCH = int(_env("RERANK_BATCH", "16"))

# Open-weight LLM used for query expansion, served locally by Ollama (same as HW#3).
OLLAMA_BASE_URL = _env("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
LLM_MODEL = _env("LLM_MODEL", "llama3.2:3b")
LLM_TIMEOUT = float(_env("LLM_TIMEOUT", "60"))

# --------------------------------------------------------------------------- retrieval
BM25_K1 = float(_env("BM25_K1", "1.2"))       # same values as the HW#2 search function
BM25_B = float(_env("BM25_B", "0.75"))
SPARSE_K = int(_env("SPARSE_K", "100"))       # candidates taken from the BM25 ranking
DENSE_K = int(_env("DENSE_K", "100"))         # candidates taken from the dense ranking
RRF_K = int(_env("RRF_K", "60"))              # reciprocal-rank-fusion constant
RESULT_K = int(_env("RESULT_K", "100"))       # size of the fused list returned to the UI
RERANK_K = int(_env("RERANK_K", "50"))        # only the top 50 go through the cross-encoder
CLUSTER_K = int(_env("CLUSTER_K", "100"))     # only the top 100 are clustered

# --------------------------------------------------------------------------- relevance feedback
ROCCHIO_ALPHA = float(_env("ROCCHIO_ALPHA", "1.0"))    # original query
ROCCHIO_BETA = float(_env("ROCCHIO_BETA", "0.75"))     # centroid of the relevant documents
ROCCHIO_GAMMA = float(_env("ROCCHIO_GAMMA", "0.15"))   # centroid of the non-relevant documents
EXPANSION_MAX_TERMS = int(_env("EXPANSION_MAX_TERMS", "10"))  # cap on terms added to a query
# After feedback, final order = RRF(cross-encoder rank, weight x first-stage Rocchio rank).
# The cross-encoder only knows the original query text, while the Rocchio ranking carries the
# user's judgments, so it gets the larger weight.  Tried 0 / 1 / 2 / 4 / 8 on both test
# collections (residual nDCG@10): 4 was best on SciFact and within 0.005 of the best on NFCorpus.
FEEDBACK_RANK_WEIGHT = float(_env("FEEDBACK_RANK_WEIGHT", "4.0"))

# --------------------------------------------------------------------------- query expansion
RM3_FB_DOCS = int(_env("RM3_FB_DOCS", "10"))             # pseudo-relevant documents
RM3_FB_TERMS = int(_env("RM3_FB_TERMS", "10"))           # expansion terms kept
RM3_ORIG_WEIGHT = float(_env("RM3_ORIG_WEIGHT", "0.5"))  # lambda: weight of the original query model
RM3_MAX_DF_RATIO = float(_env("RM3_MAX_DF_RATIO", "0.1"))  # terms in >10% of the documents are too general
LLM_MAX_TERMS = int(_env("LLM_MAX_TERMS", "8"))
LLM_TERM_WEIGHT = float(_env("LLM_TERM_WEIGHT", "0.5"))  # weight of an accepted LLM term (query term = 1)

# --------------------------------------------------------------------------- clustering
CLUSTER_MIN_DOCS = int(_env("CLUSTER_MIN_DOCS", "12"))   # fewer results are shown as one group
UMAP_NEIGHBORS = int(_env("UMAP_NEIGHBORS", "10"))
UMAP_COMPONENTS = int(_env("UMAP_COMPONENTS", "5"))
HDBSCAN_MIN_CLUSTER = int(_env("HDBSCAN_MIN_CLUSTER", "5"))
CLUSTER_MAX_TOPICS = int(_env("CLUSTER_MAX_TOPICS", "8"))  # one colour + marker shape per topic
