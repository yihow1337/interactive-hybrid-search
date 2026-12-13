"""Spelling correction for query words that are not in the index (IIR ch. 3.3).

Isolated-term correction in two steps:

1. candidate generation with a k-gram index - the bigrams of the misspelled word (with
   ``$`` as word boundary) select the vocabulary words that share enough bigrams with it
   (Jaccard coefficient);
2. candidate ranking by Damerau-Levenshtein edit distance, ties broken by document
   frequency (the more common word is the more likely intention).

The vocabulary holds the *surface* words of the collection, not the stems of the index, so
a suggestion is a real word.  It is stored in ``vocab.tsv`` next to the index.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

_WORD_RE = re.compile(r"[a-z]{3,30}")
_QUERY_WORD_RE = re.compile(r"[A-Za-z]+")


def build_vocab(index, path: Path, min_df: int = 1) -> int:
    """Scan the document cache of the index and write ``word<TAB>df`` lines."""
    df: Counter = Counter()
    for (blob,) in index.db.execute("SELECT text FROM docs"):
        import zlib
        df.update(set(_WORD_RE.findall(zlib.decompress(blob).decode("utf-8").lower())))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for word, n in sorted(df.items()):
            if n >= min_df:
                f.write(f"{word}\t{n}\n")
    return len(df)


def _bigrams(word: str) -> set[str]:
    padded = f"${word}$"
    return {padded[i:i + 2] for i in range(len(padded) - 1)}


def edit_distance(a: str, b: str, limit: int = 3) -> int:
    """Damerau-Levenshtein distance (insert, delete, substitute, transpose adjacent);
    returns ``limit`` as soon as the distance is known to be at least that."""
    if abs(len(a) - len(b)) >= limit:
        return limit
    prev2: list[int] = []
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) >= limit:
            return limit
        prev2, prev = prev, cur
    return min(prev[-1], limit)


class SpellChecker:
    def __init__(self, vocab: dict[str, int]):
        self.vocab = vocab
        self.words = list(vocab)
        self.kgram: dict[str, list[int]] = defaultdict(list)
        for i, word in enumerate(self.words):
            for gram in _bigrams(word):
                self.kgram[gram].append(i)

    @classmethod
    def for_collection(cls, collection) -> "SpellChecker":
        path = collection.dir / "vocab.tsv"
        if not path.exists():
            build_vocab(collection.index, path)
        vocab = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                word, df = line.rstrip("\n").split("\t")
                # one-off words are mostly typos themselves and make poor suggestions
                if int(df) >= 2:
                    vocab[word] = int(df)
        return cls(vocab)

    def correct_word(self, word: str) -> str | None:
        """Best correction of ``word``, or ``None`` if nothing is close enough."""
        word = word.lower()
        grams = _bigrams(word)
        overlap: Counter = Counter()
        for gram in grams:
            for i in self.kgram.get(gram, ()):
                overlap[i] += 1
        max_dist = 1 if len(word) <= 4 else 2
        best: tuple[int, int, str] | None = None
        for i, shared in overlap.items():
            cand = self.words[i]
            if abs(len(cand) - len(word)) > max_dist:
                continue
            jaccard = shared / (len(grams) + len(cand) + 1 - shared)
            if jaccard < 0.25:
                continue
            dist = edit_distance(word, cand, max_dist + 1)
            if 0 < dist <= max_dist:
                key = (dist, -self.vocab[cand], cand)
                if best is None or key < best:
                    best = key
        return best[2] if best else None

    def suggest(self, query: str, index) -> str | None:
        """Corrected query ("did you mean"), or ``None`` when every word looks fine.

        A word is corrected if its index term occurs in no document.  A word that does occur,
        but only in one or two documents, is corrected too when a word that is at least 25
        times more frequent is within edit distance - collections contain typos themselves
        ("resistence" in 1 abstract, "resistance" in hundreds).
        """
        changed = False

        def fix(match: re.Match) -> str:
            nonlocal changed
            word = match.group()
            if len(word) < 4 or word in ("AND", "OR"):
                return word
            term = index.tokenizer.normalize(word)
            if term is None:
                return word
            df = index.df(term)
            if df > 2:
                return word
            better = self.correct_word(word)
            if better is None or (df > 0 and self.vocab[better] < 25 * df):
                return word
            changed = True
            return better

        corrected = _QUERY_WORD_RE.sub(fix, query)
        return corrected if changed else None
