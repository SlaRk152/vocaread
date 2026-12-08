"""Inference wrapper: load a saved checkpoint and correct arbitrary OCR text."""
import re
import torch

from .models import build_model
from . import text as text_en, text_ru
from .text import PAD, MAX_CLEAN_LEN


def pick_device(pref: str = "auto"):
    if pref != "auto":
        return torch.device(pref)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pad_batch(seqs, device):
    L = max(len(s) for s in seqs)
    t = torch.full((len(seqs), L), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        t[i, :len(s)] = torch.tensor(s)
    return t.to(device)


class Corrector:
    def __init__(self, ckpt_path: str, device: str = "auto", guard_vocab: str = None):
        """guard_vocab: path to clean text (e.g. data/clean_train.txt). If given, the rule-based
        OutputGuard (vocaread/postprocess.py) is applied in correct_text(). The reported test
        metrics (scripts/evaluate.py) use the model alone, without the guard."""
        self.device = pick_device(device)
        ck = torch.load(ckpt_path, map_location=self.device)
        self.cfg = ck["config"]
        self.lang = self.cfg.get("lang", "en")         # Russian models use the Cyrillic vocabulary
        self.T = text_ru if self.lang == "ru" else text_en
        self.guard = None
        if guard_vocab:
            from .postprocess import OutputGuard
            self.guard = OutputGuard(guard_vocab, lang=self.lang)
        self.model = build_model(self.cfg["arch"], **self.cfg["model_kw"]).to(self.device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()

    @torch.no_grad()
    def correct_lines(self, lines, batch_size=128):
        out = []
        for i in range(0, len(lines), batch_size):
            chunk = lines[i:i + batch_size]
            src = pad_batch([self.T.encode(s) for s in chunk], self.device)
            ids = self.model.greedy(src).tolist()
            out.extend(self.T.decode(x) for x in ids)
        return out

    def correct_text(self, text: str, typed: bool = False) -> str:
        """Correct a whole OCR page: re-flow lines, split into model-sized chunks.

        typed=True is for text a person typed (chat messages): every line is kept as its own
        line, and the guard never replaces words that are already valid."""
        text = self.T.normalize(text)
        if typed:
            paras = [p for p in text.split("\n") if p.strip()]
        else:
            text = re.sub(r"-\n(?=[a-zа-яё])", "", text)  # join hyphenated line breaks
            paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
        result = []
        for p in paras:
            chunks = self.T.segment(p, MAX_CLEAN_LEN + 8)
            if chunks:
                fixed = self.correct_lines(chunks)
                if self.guard:
                    fixed = [self.guard(a, b, trust_known=typed) for a, b in zip(chunks, fixed)]
                result.append(" ".join(fixed))
        return ("\n" if typed else "\n\n").join(result)
