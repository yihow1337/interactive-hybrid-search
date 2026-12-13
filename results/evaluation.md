# Evaluation

Generated 2026-12-13 11:12 by `python -m scripts.evaluate`.

Models: `BAAI/bge-m3` (dense), `BAAI/bge-reranker-v2-m3` (cross-encoder), `llama3.2:3b` (LLM expansion); device: cuda.
BM25 k1=1.2, b=0.75; RRF k=60; re-ranking depth 50; Rocchio alpha=1.0, beta=0.75, gamma=0.15, at most 10 added terms; after feedback the re-ranked head is ordered by RRF(cross-encoder rank, 4 x Rocchio rank).

## SciFact (5183 documents, 300 test queries)

| Run | nDCG@10 | MAP@100 | Recall@100 | ms / query |
|---|---:|---:|---:|---:|
| BM25 (homework index) | 0.6817 | 0.6356 | 0.9276 | 6 |
| BM25 + RM3 expansion | 0.6400 \*\* | 0.5821 | 0.9203 | 12 |
| BM25 + LLM expansion | 0.6925 | 0.6462 | 0.9497 | 7 |
| Dense (BGE-M3, FAISS) | 0.6416 \* | 0.5991 | 0.9037 | 20 |
| Hybrid (RRF) | 0.7056 | 0.6643 | 0.9470 | 26 |
| Hybrid + cross-encoder re-ranking | 0.7450 \*\* | 0.7080 | 0.9470 | 841 |

\* / \*\*: nDCG@10 differs from BM25 with p < 0.05 / p < 0.01 (paired t-test).

Relevance feedback (Rocchio), top 10 results judged, residual collection:

| System | Queries | nDCG@10 before | after | MAP before | after | p (nDCG) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 59 | 0.1387 | 0.2437 | 0.1131 | 0.2073 | 0.00867 |
| Dense | 74 | 0.1362 | 0.1994 | 0.1162 | 0.1850 | 0.0308 |
| Hybrid (RRF) | 56 | 0.1839 | 0.2639 | 0.1511 | 0.2151 | 0.0239 |
| Hybrid + re-ranking | 46 | 0.1573 | 0.2517 | 0.1050 | 0.2151 | 0.0616 |
| Hybrid + re-ranking, CE order only | 46 | 0.1573 | 0.1729 | 0.1050 | 0.1173 | 0.304 |

## NFCorpus (3633 documents, 323 test queries)

| Run | nDCG@10 | MAP@100 | Recall@100 | ms / query |
|---|---:|---:|---:|---:|
| BM25 (homework index) | 0.3299 | 0.1470 | 0.2471 | 2 |
| BM25 + RM3 expansion | 0.3522 \*\* | 0.1744 | 0.3173 | 8 |
| BM25 + LLM expansion | 0.3481 \* | 0.1643 | 0.3155 | 6 |
| Dense (BGE-M3, FAISS) | 0.3165 | 0.1446 | 0.2838 | 20 |
| Hybrid (RRF) | 0.3512 \*\* | 0.1641 | 0.2999 | 21 |
| Hybrid + cross-encoder re-ranking | 0.3475 \* | 0.1616 | 0.2999 | 874 |

\* / \*\*: nDCG@10 differs from BM25 with p < 0.05 / p < 0.01 (paired t-test).

Relevance feedback (Rocchio), top 10 results judged, residual collection:

| System | Queries | nDCG@10 before | after | MAP before | after | p (nDCG) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 307 | 0.1108 | 0.2045 | 0.0321 | 0.0818 | 1.94e-16 |
| Dense | 311 | 0.1238 | 0.2128 | 0.0378 | 0.0779 | 2.49e-16 |
| Hybrid (RRF) | 308 | 0.1283 | 0.2304 | 0.0401 | 0.0883 | 2.04e-16 |
| Hybrid + re-ranking | 308 | 0.1314 | 0.2440 | 0.0403 | 0.0974 | 3.95e-21 |
| Hybrid + re-ranking, CE order only | 308 | 0.1314 | 0.1631 | 0.0403 | 0.0647 | 3.58e-06 |
