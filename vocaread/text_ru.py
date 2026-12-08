"""Russian text utilities: same interface as text.py, with a Cyrillic character vocabulary.

The vocabulary is printable ASCII (digits, punctuation, and Latin letters, since OCR often
outputs Latin look-alikes) plus the Russian alphabet. NFC normalisation keeps й and ё intact
(text.py uses NFKD, which would split them into a letter + a combining mark).
"""
import re
import unicodedata

from .text import MAX_CLEAN_LEN, MAX_SEQ_LEN, PAD, BOS, EOS, UNK, SPECIALS  # noqa: F401

RU_LETTERS = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя"
CHARS = [chr(c) for c in range(32, 127)] + list(RU_LETTERS) + ["№", "і"]
ITOS = SPECIALS + CHARS
STOI = {c: i for i, c in enumerate(ITOS)}
VOCAB_SIZE = len(ITOS)

_REPL = {"«": '"', "»": '"', "„": '"', "“": '"', "”": '"', "‘": "'", "’": "'",
         "—": "-", "–": "-", "…": "...", " ": " ", "_": ""}
_ALLOWED = set(CHARS)


def normalize(text: str) -> str:
    for a, b in _REPL.items():
        text = text.replace(a, b)
    text = unicodedata.normalize("NFC", text)
    return "".join(ch for ch in text if ch in _ALLOWED or ch in "\n\t")


def encode(s: str, add_bos_eos: bool = False):
    ids = [STOI.get(c, UNK) for c in s[:MAX_SEQ_LEN - 2]]
    return [BOS] + ids + [EOS] if add_bos_eos else ids + [EOS]


def decode(ids) -> str:
    out = []
    for i in ids:
        if i == EOS:
            break
        if i >= len(SPECIALS):
            out.append(ITOS[i])
    return "".join(out)


_SENT = re.compile(r"(?<=[.!?])\s+(?=[\"'\-A-ZА-ЯЁ])")


def segment(text: str, max_len: int = MAX_CLEAN_LEN):
    """Split running text into word-aligned chunks of at most max_len chars."""
    text = " ".join(normalize(text).split())
    if not text:
        return []
    chunks = []
    for sent in _SENT.split(text):
        cur = ""
        for w in sent.split(" "):
            if len(w) > max_len:
                continue
            if not cur:
                cur = w
            elif len(cur) + 1 + len(w) <= max_len:
                cur += " " + w
            else:
                chunks.append(cur)
                cur = w
        if cur:
            chunks.append(cur)
    return chunks


def librus_paragraphs(raw: str):
    """Paragraphs from a lib.ru plain-text file: drops the header (title, 'OCR:' credits,
    URLs, copyright lines) and short headings."""
    paras = []
    for ln in raw.splitlines():
        s = ln.strip()
        if not s or len(s) < 30 or s.isupper():
            continue
        if re.search(r"(OCR|Spellcheck|lib\.ru|http|www\.|©|Copyright|Источник|Изд\.|Собрание сочинений)", s):
            continue
        paras.append(s)
    return paras
