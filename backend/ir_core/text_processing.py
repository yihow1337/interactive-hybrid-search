"""Tokenizer shared by the indexer (HW#1), the search engine (HW#2) and the RAG
passage selector (HW#3), so that documents and queries are always processed the
same way.

Tokenization rules
------------------
* digits        kept.  ``112590011`` and ``114598xxx`` are single tokens, so student IDs
                and other special tokens stay searchable.  ``1,040,809`` -> ``1040809``;
                ``3.14`` and ``140.124.183.39`` stay in one piece.
* hyphens       split: ``non-profit`` -> ``non`` ``profit`` (adjacent positions, so a
                phrase query still matches).
* punctuation   dropped.  Apostrophes are folded: ``user's`` -> ``user``, ``don't`` -> ``dont``.
* CJK           every Han character is its own token (unigram).
* positions     1-based and counted over *all* tokens, including removed stopwords, so
                phrase / proximity search keeps the original distances.

Optional steps (each can be switched off): case folding, stopword removal, Porter stemming.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from nltk.stem import PorterStemmer

_CJK = "㐀-䶿一-鿿"
TOKEN_RE = re.compile(
    r"\d{1,3}(?:,\d{3})+(?:\.\d+)?"                              # 1,040,809,705
    r"|\d+(?:\.\d+)+"                                            # 3.14 / 140.124.183.39
    rf"|[{_CJK}]"                                                # one Han character
    rf"|[^\W_{_CJK}]+(?:['’][^\W\d_{_CJK}]+)*",             # word / alphanumeric / don't
    re.UNICODE,
)
MAX_TOKEN_LEN = 64  # longer "tokens" are base64 blobs, hashes, ... -> ignored

STOPWORDS = frozenset(
    """a about above after again against all am an and any are arent as at be because been
    before being below between both but by can cant cannot could couldnt did didnt do does doesnt
    doing dont down during each few for from further had hadnt has hasnt have havent having he
    hed hell hes her here heres hers herself him himself his how hows i id ill im ive if in into
    is isnt it its itself lets me more most mustnt my myself no nor not of off on once only or
    other ought our ours ourselves out over own same shant she shed shell shes should shouldnt
    so some such than that thats the their theirs them themselves then there theres these they
    theyd theyll theyre theyve this those through to too under until up very was wasnt we wed
    well were weve werent what whats when whens where wheres which while who whos whom why whys
    with wont would wouldnt you youd youll youre youve your yours yourself yourselves s t will
    just now""".split()
)


@dataclass(frozen=True)
class TokenizerConfig:
    case_folding: bool = True
    remove_stopwords: bool = True
    stemming: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


class Tokenizer:
    def __init__(self, config: TokenizerConfig | None = None):
        self.config = config or TokenizerConfig()
        self._stemmer = PorterStemmer()
        self._cache: dict[str, str | None] = {}

    # -- single token -------------------------------------------------------
    def normalize(self, raw: str) -> str | None:
        """Map a raw token to an index term (``None`` = dropped)."""
        cached = self._cache.get(raw, "")
        if cached != "":
            return cached
        cfg = self.config
        tok = raw.lower() if cfg.case_folding else raw
        if "'" in tok or "’" in tok:
            tok = tok.replace("’", "'")
            if tok.lower().endswith("'s"):
                tok = tok[:-2]
            tok = tok.replace("'", "")
        if "," in tok:  # thousand separators
            tok = tok.replace(",", "")
        term: str | None = tok
        if not tok:
            term = None
        elif cfg.remove_stopwords and tok.lower() in STOPWORDS:
            term = None
        elif cfg.stemming and len(tok) > 2 and tok.isascii() and tok.isalpha():
            term = self._stemmer.stem(tok, to_lowercase=cfg.case_folding)
        if len(self._cache) > 2_000_000:
            self._cache.clear()
        self._cache[raw] = term
        return term

    # -- text ---------------------------------------------------------------
    def tokenize(self, text: str) -> list[tuple[str, int]]:
        """Return ``[(term, position), ...]``; positions are 1-based token offsets."""
        out: list[tuple[str, int]] = []
        pos = 0
        for m in TOKEN_RE.finditer(text):
            raw = m.group()
            if len(raw) > MAX_TOKEN_LEN:
                continue
            pos += 1
            term = self.normalize(raw)
            if term:
                out.append((term, pos))
        return out

    def terms(self, text: str) -> list[str]:
        return [t for t, _ in self.tokenize(text)]

    def spans(self, text: str) -> list[tuple[str, int, int]]:
        """Return ``[(term, start_char, end_char), ...]`` (used for highlighting)."""
        out: list[tuple[str, int, int]] = []
        for m in TOKEN_RE.finditer(text):
            raw = m.group()
            if len(raw) > MAX_TOKEN_LEN:
                continue
            term = self.normalize(raw)
            if term:
                out.append((term, m.start(), m.end()))
        return out


# --------------------------------------------------------------------------- passages
def chunk_text(text: str, max_chars: int = 900, overlap: int = 120) -> list[str]:
    """Split a document into overlapping passages of at most ``max_chars`` characters.

    Lines (= block-level HTML elements) are packed greedily; over-long lines are cut at
    sentence ends or spaces.  The tail of each passage is repeated at the start of the
    next one so that a fact cut by a boundary is still found in one piece.
    """
    units: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        while len(line) > max_chars:
            cut = max(line.rfind(". ", 0, max_chars), line.rfind("? ", 0, max_chars),
                      line.rfind("! ", 0, max_chars))
            cut = cut + 1 if cut >= max_chars // 2 else line.rfind(" ", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            units.append(line[:cut].strip())
            line = line[cut:].strip()
        if line:
            units.append(line)

    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for unit in units:
        if current and size + len(unit) + 1 > max_chars:
            chunks.append("\n".join(current))
            tail: list[str] = []
            tail_size = 0
            for prev in reversed(current):  # carry the overlap
                if tail_size + len(prev) + 1 > overlap:
                    break
                tail.insert(0, prev)
                tail_size += len(prev) + 1
            current, size = tail, tail_size
        current.append(unit)
        size += len(unit) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks
