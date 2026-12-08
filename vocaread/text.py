"""Text normalisation, segmentation and the character vocabulary."""
import re
import unicodedata

MAX_CLEAN_LEN = 72   # clean segment length (chars)
MAX_SEQ_LEN = 110    # hard cap on model input/output length (noisy text can grow)

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<s>", "</s>", "<unk>"]
CHARS = [chr(c) for c in range(32, 127)]  # printable ASCII
ITOS = SPECIALS + CHARS
STOI = {c: i for i, c in enumerate(ITOS)}
VOCAB_SIZE = len(ITOS)

_REPL = {"‘": "'", "’": "'", "“": '"', "”": '"', "—": "-",
         "–": "-", "…": "...", " ": " ", "_": ""}


def normalize(text: str) -> str:
    for a, b in _REPL.items():
        text = text.replace(a, b)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if 32 <= ord(ch) < 127 or ch in "\n\t")
    return text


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


_SENT = re.compile(r"(?<=[.!?])\s+(?=[\"'A-Z])")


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


def gutenberg_paragraphs(raw: str):
    """Paragraphs from an NLTK-Gutenberg file, dropping the title line and headings."""
    lines = raw.split("\n")
    if lines and lines[0].startswith("["):
        lines = lines[1:]
    paras, cur = [], []
    for ln in lines:
        if ln.strip():
            cur.append(ln.strip())
        elif cur:
            paras.append(" ".join(cur))
            cur = []
    if cur:
        paras.append(" ".join(cur))
    # drop headings like "CHAPTER I" / very short lines
    return [p for p in paras if len(p) > 25 and not p.isupper()]
