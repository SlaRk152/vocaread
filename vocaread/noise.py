"""Synthetic OCR-noise generator.

Takes clean text and corrupts it the way OCR engines typically fail:
  * visual character confusions (l/1/I, O/0, e/c, S/5, ...)
  * multi-character confusions (rn<->m, cl<->d, vv<->w, li<->h, ...)
  * dropped characters
  * spurious inserted characters (specks read as . , ' ` etc.)
  * merged words (lost spaces) and split words (extra spaces)
  * occasional case errors

`level` is roughly the per-character error probability. Data versions
used in experiments differ only by the range `level` is sampled from.
"""
import random

# single-character visual confusions (one-directional lists, sampled uniformly)
CONFUSIONS = {
    "l": ["1", "I", "i", "|", "t"], "1": ["l", "I", "7"], "I": ["l", "1", "|"],
    "i": ["l", "1", "j", "!"], "j": ["i", ";"], "t": ["f", "l", "+"], "f": ["t", "r"],
    "o": ["0", "c", "a", "e"], "O": ["0", "Q", "D", "C"], "0": ["O", "o"],
    "a": ["o", "e", "s", "d"], "e": ["c", "o", "a"], "c": ["e", "o", "("],
    "s": ["5", "a", "z"], "S": ["5", "8", "s"], "5": ["S", "s"],
    "B": ["8", "3", "R"], "8": ["B", "3"], "g": ["q", "9", "y"], "q": ["g", "9"],
    "h": ["b", "n", "k"], "b": ["h", "6", "o"], "n": ["h", "r", "u"], "u": ["v", "n", "ii"],
    "v": ["y", "u"], "y": ["v", "g"], "r": ["n", "t"], "m": ["n", "rn"], "w": ["vv", "v"],
    "d": ["cl", "a"], "k": ["h", "x"], "x": ["k", "y"], "z": ["2", "s"], "Z": ["2"],
    "E": ["F", "B"], "F": ["E", "P"], "P": ["F", "R"], "R": ["B", "P"], "T": ["I", "7"],
    "G": ["C", "6"], "C": ["G", "("], "D": ["O", "0"], "H": ["N", "K"], "M": ["N", "H"],
    "N": ["H", "M"], "U": ["V", "O"], "V": ["U", "Y"], "W": ["VV"], "A": ["4", "R"],
    ",": [".", "'"], ".": [",", ""], ";": [":", ","], ":": [";", "."], "'": ["`", ","],
    "\"": ["''", "'"], "!": ["l", "1", "I"], "?": ["7", "2"], "-": ["~", "_", ""],
}
# multi-character confusions applied as substring rewrites
MULTI = [("rn", "m"), ("m", "rn"), ("cl", "d"), ("d", "cl"), ("vv", "w"), ("w", "vv"),
         ("li", "h"), ("ri", "n"), ("in", "m"), ("ii", "u"), ("nn", "m"), ("fi", "f"),
         ("fl", "f"), ("ff", "f"), ("tt", "t")]
INSERT_JUNK = list(".,'`-:;~_^*") + ["i", "l", "1", "I"]


def corrupt(text: str, level: float, rng: random.Random, confusions=None, multi=None,
            junk=None) -> str:
    """Return an OCR-style corrupted copy of `text` (per-char error prob ~ level).
    confusions / multi / junk default to the English tables above; noise_ru.py passes
    Cyrillic tables to reuse the same corruption procedure for Russian."""
    CONFUSIONS = confusions if confusions is not None else globals()["CONFUSIONS"]
    MULTI = multi if multi is not None else globals()["MULTI"]
    INSERT_JUNK = junk if junk is not None else globals()["INSERT_JUNK"]
    if level <= 0:
        return text
    # 1) multi-char confusions
    s = text
    for src, dst in MULTI:
        if src in s and rng.random() < level * 6:
            idx = [i for i in range(len(s)) if s.startswith(src, i)]
            i = rng.choice(idx)
            s = s[:i] + dst + s[i + len(src):]
    # 2) character-level operations
    out = []
    for ch in s:
        r = rng.random()
        if ch == " ":
            if r < level * 1.5:          # lost space -> merged words
                continue
            out.append(ch)
            continue
        if r < level * 0.55:             # substitution
            cand = CONFUSIONS.get(ch)
            if cand:
                out.append(rng.choice(cand))
            elif ch.isalpha():
                out.append(ch.swapcase() if rng.random() < 0.5 else ch)
            else:
                out.append(ch)
        elif r < level * 0.80:           # deletion
            pass
        elif r < level * 0.92:           # spurious character after
            out.append(ch)
            out.append(rng.choice(INSERT_JUNK))
        elif r < level * 1.00:           # split word with a space
            out.append(ch)
            out.append(" ")
        elif r < level * 1.05 and ch.isalpha():  # case error
            out.append(ch.swapcase())
        else:
            out.append(ch)
    res = "".join(out)
    return " ".join(res.split()) if res.strip() else text


# Data versions used in experiments: (min_level, max_level), sampled uniformly per example
NOISE_VERSIONS = {
    "light": (0.01, 0.04),
    "mixed": (0.02, 0.12),
}


def sample_level(version: str, rng: random.Random) -> float:
    lo, hi = NOISE_VERSIONS[version]
    return rng.uniform(lo, hi)
