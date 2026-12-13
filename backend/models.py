"""The two neural models: the BGE-M3 bi-encoder (dense retrieval) and the BGE cross-encoder
(re-ranking).  Both are loaded lazily, share one GPU lock and cache their outputs, so that
repeated searches for the same query (feedback rounds, switching modes) cost almost nothing.
"""
from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from . import config

_gpu_lock = threading.Lock()   # one forward pass at a time (6 GB GPU)
_load_lock = threading.Lock()


def resolve_device() -> str:
    if config.DEVICE != "auto":
        return config.DEVICE
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


class _LRU(OrderedDict):
    def __init__(self, maxsize: int):
        super().__init__()
        self.maxsize = maxsize

    def get_or_none(self, key):
        if key in self:
            self.move_to_end(key)
            return self[key]
        return None

    def put(self, key, value) -> None:
        self[key] = value
        self.move_to_end(key)
        while len(self) > self.maxsize:
            self.popitem(last=False)


class Encoder:
    """Sentence-Transformers bi-encoder; returns L2-normalised float32 vectors."""

    def __init__(self, model_name: str = config.EMBED_MODEL):
        self.model_name = model_name
        self.device = resolve_device()
        self._model = None
        self._cache = _LRU(2048)

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self):
        with _load_lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer(self.model_name, device=self.device)
                model.max_seq_length = config.EMBED_MAX_TOKENS
                if self.device == "cuda" and config.FP16:
                    model.half()
                model.eval()
                self._model = model
        return self._model

    def encode(self, texts: list[str], batch_size: int = config.EMBED_BATCH,
               show_progress: bool = False) -> np.ndarray:
        model = self.load()
        with _gpu_lock:
            vecs = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=show_progress)
        return np.asarray(vecs, dtype=np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        """One query -> 1-D vector (cached)."""
        vec = self._cache.get_or_none(text)
        if vec is None:
            vec = self.encode([text])[0]
            self._cache.put(text, vec)
        return vec


class Reranker:
    """Cross-encoder: scores (query, passage) pairs jointly; the score is a probability-like
    value in [0, 1] (sigmoid of the relevance logit)."""

    def __init__(self, model_name: str = config.RERANK_MODEL):
        self.model_name = model_name
        self.device = resolve_device()
        self._model = None
        self._cache = _LRU(50_000)

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self):
        with _load_lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder
                model = CrossEncoder(self.model_name, max_length=config.RERANK_MAX_TOKENS, device=self.device)
                if self.device == "cuda" and config.FP16:
                    model.half()
                model.eval()
                self._model = model
        return self._model

    def score(self, query: str, passages: list[str], keys: list | None = None,
              batch_size: int = config.RERANK_BATCH) -> list[float]:
        """Relevance of every passage to ``query``.  ``keys`` (one hashable per passage)
        enables the cache; pairs scored before are not sent through the model again."""
        scores: list[float | None] = [None] * len(passages)
        todo = []
        for i in range(len(passages)):
            cached = self._cache.get_or_none((query, keys[i])) if keys else None
            if cached is None:
                todo.append(i)
            else:
                scores[i] = cached
        if todo:
            import torch
            model = self.load()
            with _gpu_lock:
                raw = model.predict([(query, passages[i]) for i in todo], batch_size=batch_size,
                                    show_progress_bar=False, convert_to_numpy=True,
                                    activation_fn=torch.nn.Sigmoid())
            raw = np.asarray(raw, dtype=np.float64).reshape(-1)
            for i, s in zip(todo, raw):
                scores[i] = float(s)
                if keys:
                    self._cache.put((query, keys[i]), float(s))
        return scores  # type: ignore[return-value]


_encoder: Encoder | None = None
_reranker: Reranker | None = None


def get_encoder() -> Encoder:
    global _encoder
    if _encoder is None:
        _encoder = Encoder()
    return _encoder


def get_reranker() -> Reranker:
    global _reranker
    if _reranker is None:
        _reranker = Reranker()
    return _reranker
