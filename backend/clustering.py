"""Search-result clustering and visualization (course Ch. 15) with BERTopic.

The top results of a query are grouped by topic so that a long mixed list can be browsed:

1. the BGE-M3 document embeddings (already computed offline) are reduced to a few dimensions
   with UMAP,
2. HDBSCAN finds the dense groups - the number of clusters is not fixed in advance, and
   documents that fit nowhere stay unclustered,
3. every cluster is labelled with its top c-TF-IDF terms (a TF-IDF in which a whole cluster
   is one "document", so a term scores high if it is frequent in this cluster and rare in
   the others),
4. a second UMAP projects the same embeddings to 2-D for the topic map.

Two kinds of words are left out of the labels (``exclude_words``): the words of the query -
every result matches the query, so they say nothing about what distinguishes one cluster
from another - and the words that occur in more than 10% of the collection ("study",
"results", "patients" in a collection of medical abstracts).
"""
from __future__ import annotations

import logging
import threading
import time

import numpy as np

from . import config

log = logging.getLogger(__name__)
# BERTopic warns on every manual topic update (outlier absorption); it resets its own log
# level whenever a model is created, so the message is filtered out instead.
logging.getLogger("BERTopic").addFilter(lambda record: "custom list of topic assignments" not in record.getMessage())
_lock = threading.Lock()   # numba-compiled UMAP code is not re-entrant during compilation
_ready = False


def _label(words: list[str], n: int = 3) -> str:
    """Join the best terms of a cluster, skipping terms that repeat a word already used
    ("insulin", "insulin resistance" -> only the first)."""
    chosen: list[str] = []
    used: set[str] = set()
    for word in words:
        parts = set(word.split())
        if not parts or parts & used:
            continue
        chosen.append(word)
        used |= parts
        if len(chosen) == n:
            break
    return ", ".join(chosen)


def _project_2d(vectors: np.ndarray) -> np.ndarray:
    """2-D layout of the embeddings (UMAP; PCA when there are too few points for it)."""
    n = len(vectors)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if n < 6:
        centered = vectors - vectors.mean(axis=0)
        u, s, _ = np.linalg.svd(centered, full_matrices=False)
        xy = (u * s)[:, :2]
        return np.pad(xy, ((0, 0), (0, 2 - xy.shape[1]))).astype(np.float32)
    from umap import UMAP
    reducer = UMAP(n_neighbors=min(config.UMAP_NEIGHBORS, n - 1), n_components=2, min_dist=0.25,
                   metric="cosine", random_state=42, init="spectral" if n > 12 else "random")
    return reducer.fit_transform(vectors).astype(np.float32)


def _absorb_outliers(topics: list[int], embeddings: np.ndarray) -> list[int]:
    """Give an unclustered document to the nearest cluster if it is at least as close to
    that cluster's centroid as the cluster's own least typical member."""
    topics = list(topics)
    ids = sorted(set(topics) - {-1})
    if not ids or -1 not in topics:
        return topics
    arr = np.asarray(topics)
    centroids, floors = [], []
    for t in ids:
        members = embeddings[arr == t]
        c = members.mean(axis=0)
        c /= np.linalg.norm(c) + 1e-12
        centroids.append(c)
        floors.append(float((members @ c).min()))
    sims = embeddings @ np.stack(centroids).T
    for i in np.where(arr == -1)[0]:
        best = int(np.argmax(sims[i]))
        if sims[i, best] >= floors[best]:
            topics[i] = ids[best]
    return topics


def cluster_documents(texts: list[str], embeddings: np.ndarray, extra_points: np.ndarray | None = None,
                      exclude_words: set[str] | None = None) -> dict:
    """Cluster ``texts`` (with their ``embeddings``) and lay them out in 2-D.

    ``extra_points`` are additional vectors (the query, the query after feedback) that are
    only placed on the map, not clustered.

    Returns ``{"topics": [{"id", "label", "words", "size"}], "assignments": [topic id per
    text], "xy": [[x, y] per text], "extra_xy": [[x, y] per extra point], "ms": {...}}``.
    Topic ``-1`` collects the unclustered documents.
    """
    global _ready
    n = len(texts)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    extra = np.zeros((0, embeddings.shape[1]), dtype=np.float32) if extra_points is None \
        else np.asarray(extra_points, dtype=np.float32).reshape(-1, embeddings.shape[1])
    timings: dict[str, float] = {}

    with _lock:
        started = time.perf_counter()
        assignments = [0] * n
        words: dict[int, list[str]] = {}
        if n >= config.CLUSTER_MIN_DOCS:
            try:
                assignments, words = _bertopic(texts, embeddings, exclude_words or set())
            except Exception:  # degenerate input (e.g. identical documents): show one group
                log.exception("clustering failed, falling back to a single group")
                assignments, words = [0] * n, {}
        timings["cluster"] = round((time.perf_counter() - started) * 1000, 1)

        started = time.perf_counter()
        layout = _project_2d(np.vstack([embeddings, extra]) if len(extra) else embeddings)
        timings["map"] = round((time.perf_counter() - started) * 1000, 1)
        _ready = True

    # renumber: biggest cluster first, unclustered documents last.  The topic map tells
    # clusters apart by colour and marker shape, which works for a limited number of them,
    # so only the largest CLUSTER_MAX_TOPICS are kept; the rest counts as unclustered.
    sizes: dict[int, int] = {}
    for t in assignments:
        sizes[t] = sizes.get(t, 0) + 1
    order = sorted((t for t in sizes if t != -1), key=lambda t: (-sizes[t], t))
    if len(order) > config.CLUSTER_MAX_TOPICS:
        dropped = set(order[config.CLUSTER_MAX_TOPICS:])
        assignments = [-1 if t in dropped else t for t in assignments]
        sizes[-1] = sizes.get(-1, 0) + sum(sizes.pop(t) for t in dropped)
        order = order[: config.CLUSTER_MAX_TOPICS]
    remap = {t: i for i, t in enumerate(order)}
    remap[-1] = -1
    topics = []
    for t in order:
        tw = words.get(t, [])
        topics.append({"id": remap[t], "label": _label(tw) or ("All results" if len(order) == 1 else f"Topic {remap[t] + 1}"),
                       "words": tw, "size": sizes[t]})
    if -1 in sizes:
        topics.append({"id": -1, "label": "Unclustered", "words": [], "size": sizes[-1]})
    return {"topics": topics, "assignments": [remap[t] for t in assignments],
            "xy": layout[:n].round(4).tolist(), "extra_xy": layout[n:].round(4).tolist(), "ms": timings}


def _bertopic(texts: list[str], embeddings: np.ndarray, exclude_words: set[str]
              ) -> tuple[list[int], dict[int, list[str]]]:
    from bertopic import BERTopic
    from bertopic.backend import BaseEmbedder
    from bertopic.vectorizers import ClassTfidfTransformer
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
    from umap import UMAP

    n = len(texts)
    umap_model = UMAP(n_neighbors=min(config.UMAP_NEIGHBORS, n - 1),
                      n_components=min(config.UMAP_COMPONENTS, n - 2), min_dist=0.0,
                      metric="cosine", random_state=42)
    hdbscan_model = HDBSCAN(min_cluster_size=max(3, min(config.HDBSCAN_MIN_CLUSTER, n // 6)),
                            min_samples=2, metric="euclidean", cluster_selection_method="eom")
    stop_words = sorted(ENGLISH_STOP_WORDS | {w.lower() for w in exclude_words})
    vectorizer = CountVectorizer(stop_words=stop_words, ngram_range=(1, 2),
                                 token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9-]+[a-zA-Z0-9]\b")
    ctfidf = ClassTfidfTransformer(reduce_frequent_words=True)
    model = BERTopic(embedding_model=BaseEmbedder(), umap_model=umap_model, hdbscan_model=hdbscan_model,
                     vectorizer_model=vectorizer, ctfidf_model=ctfidf, top_n_words=8, verbose=False)
    topics, _ = model.fit_transform(texts, embeddings)
    topics = [int(t) for t in topics]
    if len(set(topics) - {-1}) == 0:
        return [0] * n, {}

    absorbed = _absorb_outliers(topics, embeddings)
    if absorbed != topics:
        topics = absorbed
        model.update_topics(texts, topics=topics, vectorizer_model=vectorizer, ctfidf_model=ctfidf,
                            top_n_words=8)
    words = {}
    for t in set(topics) - {-1}:
        rep = model.get_topic(t) or []
        words[t] = [w for w, score in rep if w and score > 0]
    return topics, words


def is_ready() -> bool:
    return _ready


def warmup() -> None:
    """Run one tiny clustering so that numba compiles UMAP before the first real request."""
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(3, 32))
    vecs = np.vstack([c + 0.1 * rng.normal(size=(10, 32)) for c in centers]).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    vocab = ["alpha beta gamma", "delta epsilon zeta", "eta theta iota"]
    texts = [f"{vocab[i // 10]} document {i}" for i in range(30)]
    cluster_documents(texts, vecs, extra_points=vecs[:1])
