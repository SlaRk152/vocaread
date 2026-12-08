"""Dictionary baseline (no learning): Norvig-style spell correction.

Every token is split into leading punctuation / word / trailing punctuation.
If the word core is not in the vocabulary built from the *clean training text*,
it is replaced by the most frequent vocabulary word within edit distance 1, else 2.
Case of the first letter is preserved. Cannot fix merged / split words.
"""
import re
from collections import Counter

_TOK = re.compile(r"^([^A-Za-z]*)(.*?)([^A-Za-z]*)$")
LETTERS = "abcdefghijklmnopqrstuvwxyz"


class DictionaryCorrector:
    def __init__(self, clean_lines):
        self.freq = Counter(w.lower() for ln in clean_lines for w in re.findall(r"[A-Za-z]+", ln))

    @staticmethod
    def _edits1(w):
        splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
        return set([a + b[1:] for a, b in splits if b] +
                   [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1] +
                   [a + c + b[1:] for a, b in splits if b for c in LETTERS] +
                   [a + c + b for a, b in splits for c in LETTERS])

    def _best(self, cands):
        known = [c for c in cands if c in self.freq]
        return max(known, key=self.freq.get) if known else None

    def correct_word(self, w):
        low = w.lower()
        if not low or low in self.freq:
            return w
        # map common OCR digit/symbol confusions to letters before searching
        low2 = low.translate(str.maketrans("015|!", "olsli"))
        if low2 in self.freq:
            best = low2
        else:
            e1 = self._edits1(low2)
            best = self._best(e1)
            if best is None and len(low2) <= 12:
                best = self._best(e2 for e in e1 for e2 in self._edits1(e))
        if best is None:
            return w
        return best.capitalize() if w[:1].isupper() else best

    def correct(self, line: str) -> str:
        out = []
        for tok in line.split():
            pre, core, post = _TOK.match(tok).groups()
            out.append(pre + self.correct_word(core) + post if core else tok)
        return " ".join(out)
