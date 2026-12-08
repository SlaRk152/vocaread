"""Word / character error rate (Levenshtein-based, no external deps)."""


def _edit_distance(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(refs, hyps) -> float:
    """Corpus WER = total word edits / total reference words."""
    errs = sum(_edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps))
    return errs / max(1, sum(len(r.split()) for r in refs))


def cer(refs, hyps) -> float:
    errs = sum(_edit_distance(r, h) for r, h in zip(refs, hyps))
    return errs / max(1, sum(len(r) for r in refs))
