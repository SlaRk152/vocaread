"""Light rule-based guard applied after the neural correction (no retraining needed).

The seq2seq model sometimes "over-corrects": it changes a word that was already
right (e.g. "i get up" -> "in get up"), mangles numbers ("32" -> "Be?") or leaves
a merged word ("achest"). This guard compares the model output with its input,
word by word, and:

  1. keeps the input word when it is already a known English word (or a number)
     and the model replaced it 1:1 with something else; case-only changes of
     known words are also undone;
  2. fixes classic OCR readings of the pronoun I ("i", "l", "lam" -> "I", "I am");
  3. splits an unknown lower-case word into two known words ("achest" -> "a chest").

The vocabulary comes from the clean training books (data/clean_train.txt).
"""
import difflib
import os
import re
from collections import Counter

_CORE = re.compile(r"^([^A-Za-z0-9]*)(.*?)([^A-Za-z0-9]*)$")
_CORE_RU = re.compile(r"^([^\w]*)(.*?)([^\w]*)$")          # any Unicode letters (Cyrillic)
_PRONOUN = {"i": "I", "l": "I", "|": "I", "lam": "I am", "iam": "I am", "lm": "I'm", "im": "I'm"}


_MODERN = """hi hello hey bye goodbye yeah yep yes ok okay oh wow please thanks thank sorry
name number phone email internet online computer laptop video photo text message chat app
morning evening tonight today tomorrow weekend teacher student school university class
lol haha hehe cool nice awesome super great fine guys guy girl boy kids""".split()


def _core(tok):
    return _CORE.match(tok).groups()


class OutputGuard:
    def __init__(self, vocab_path, min_count=3, strict=True, lang="en"):
        """lang='ru': Cyrillic words, no English pronoun rules or modern-English word list."""
        self.strict, self.lang = strict, lang
        word_re = r"[^\W\d_]+" if lang == "ru" else r"[A-Za-z]+"
        self._core_re = _CORE_RU if lang == "ru" else _CORE
        self.freq = Counter()
        if os.path.exists(vocab_path):
            with open(vocab_path, encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    self.freq.update(w.lower() for w in re.findall(word_re, ln))
        self.freq = Counter({w: c for w, c in self.freq.items() if c >= min_count})
        if lang == "en":
            self.freq.update({"i": 1000, "a": 1000})
            # modern / conversational words that 19th-century training books lack
            self.freq.update({w: 50 for w in _MODERN})

    def known(self, word):
        return word.lower() in self.freq

    def _keep_input(self, src_tok, out_tok, trust_known=False):
        pre, core, post = self._core(src_tok)
        _, out_core, _ = self._core(out_tok)
        if not core:
            return False
        if any(ch.isdigit() for ch in core) and not any(ch.isalpha() for ch in core):
            return True                                   # never rewrite numbers (32, 6-7, 7:30)
        if core.lower() in ("i", "l"):
            return True                                   # turned into "I" by _fix_pronoun
        natural_case = core in (core.lower(), core.capitalize(), core.upper())
        if not (core.isalpha() and natural_case) or core.lower() in _PRONOUN:
            return False
        if self.known(core):
            if core != out_core and core.lower() == out_core.lower():
                return True                               # case-only change of a valid word
            if trust_known:
                return True                               # typed text: a real word is meant as typed
            if self.strict and not self.known(out_core):
                return True                               # model turned a valid word into a non-word
        elif trust_known and not self.known(out_core):
            return True                                   # typed text, unknown -> unknown: likely a name (Poli)
        return False

    def _fix_pronoun(self, tok):
        pre, core, post = self._core(tok)
        rep = _PRONOUN.get(core.lower()) if core and core in (core.lower(), core.capitalize()) else None
        if rep and core not in ("I",):
            if core.lower() in ("i", "l", "|") or not self.known(core):
                return pre + rep + post
        return tok

    def _split_merged(self, tok):
        pre, core, post = self._core(tok)
        if len(core) < 4 or not core.isalpha() or not core.islower() or self.known(core):
            return tok
        best, score = None, 0
        for k in range(1, len(core)):
            a, b = core[:k], core[k:]
            if (len(a) > 1 or a in ("a",)) and len(b) > 1 and self.known(a) and self.known(b):
                s = min(self.freq[a], self.freq[b])
                if s > score:
                    best, score = f"{a} {b}", s
        return pre + best + post if best and score >= 20 else tok

    def __call__(self, src: str, out: str, trust_known: bool = False) -> str:
        """trust_known=True (typed text): never replace a word that is already a valid word."""
        s, o = src.split(), out.split()
        sm = difflib.SequenceMatcher(None, [t.lower() for t in s], [t.lower() for t in o], autojunk=False)
        res = []
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op in ("equal", "replace") and i2 - i1 == j2 - j1:
                for a, b in zip(s[i1:i2], o[j1:j2]):        # word-for-word alignment
                    if self._core(a)[1].lower() in ("lam", "iam"):
                        pre, _, post = self._core(a)
                        res.append(pre + "I am" + post)   # OCR reading of "I am"
                    elif a != b and self._keep_input(a, b, trust_known):
                        res.append(a)
                    else:
                        res.append(b)
            else:
                res.extend(o[j1:j2])
        res = [self._split_merged(self._fix_pronoun(t)) for t in res]
        return " ".join(res)

    def _core(self, tok):
        return self._core_re.match(tok).groups()
