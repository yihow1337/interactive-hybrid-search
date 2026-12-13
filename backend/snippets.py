"""Query-biased snippets: the window of a document that covers the query terms best, cut into
highlighted / plain segments (the front end renders segments, never raw HTML)."""
from __future__ import annotations

import re

from .ir_core import Tokenizer

_WS_RE = re.compile(r"\s+")


def best_window(tokenizer: Tokenizer, text: str, weights: dict[str, float], width: int
                ) -> tuple[int, int, list[tuple[int, int]]]:
    """Find the ``width``-character window with the highest weighted coverage of the query
    terms.  Returns ``(start, end, matches)``; ``matches`` are the character spans of the
    query terms inside the window."""
    hits = [(start, end, term) for term, start, end in tokenizer.spans(text) if term in weights]
    if not hits:
        return 0, min(len(text), width), []
    best_score, best_i, best_j = -1.0, 0, 0
    j = 0
    for i in range(len(hits)):
        j = max(j, i)
        while j + 1 < len(hits) and hits[j + 1][1] - hits[i][0] <= width:
            j += 1
        seen: dict[str, int] = {}
        for k in range(i, j + 1):
            seen[hits[k][2]] = seen.get(hits[k][2], 0) + 1
        # distinct terms count fully, repetitions only a little (c / (c + 1) saturation)
        score = sum(weights[t] * (1.0 + 0.2 * c / (c + 1.0)) for t, c in seen.items())
        if score > best_score:
            best_score, best_i, best_j = score, i, j
    first, last = hits[best_i][0], hits[best_j][1]
    slack = max(width - (last - first), 0)
    start = max(first - slack // 3, 0)
    end = min(start + width, len(text))
    start = max(end - width, 0)
    if start > 0:  # do not start or end in the middle of a word
        space = text.find(" ", start, first)
        start = space + 1 if space != -1 else start
    if end < len(text):
        space = text.rfind(" ", last, end)
        end = space if space != -1 else end
    return start, end, [(s, e) for s, e, _ in hits if s >= start and e <= end]


def make_snippet(tokenizer: Tokenizer, text: str, weights: dict[str, float], width: int = 300
                 ) -> list[dict]:
    """``[{"t": text, "h": highlighted?}, ...]`` for the best window of ``text``."""
    text = _WS_RE.sub(" ", text).strip()
    start, end, matches = best_window(tokenizer, text, weights, width)
    segments: list[dict] = []
    pos = start
    if start > 0:
        segments.append({"t": "… ", "h": False})
    for s, e in matches:
        if s > pos:
            segments.append({"t": text[pos:s], "h": False})
        segments.append({"t": text[s:e], "h": True})
        pos = e
    if pos < end:
        segments.append({"t": text[pos:end], "h": False})
    if end < len(text):
        segments.append({"t": " …", "h": False})
    return segments


def passage_for_rerank(tokenizer: Tokenizer, title: str, body: str, weights: dict[str, float],
                       max_chars: int = 2000) -> str:
    """Text given to the cross-encoder.  Short documents (abstracts) go in whole; of a long
    document (a Web page) only the best-matching window is used, because the model reads at
    most 512 tokens."""
    body = _WS_RE.sub(" ", body).strip()
    if len(body) > max_chars:
        start, end, _ = best_window(tokenizer, body, weights, max_chars)
        body = body[start:end]
    return f"{title}\n{body}" if title else body
