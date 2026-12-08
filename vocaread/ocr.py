"""OCR + correction pipeline (backend integration).

image bytes -> preprocessing -> Tesseract OCR (reused) -> our Corrector model -> clean text

The bot (bot/bot.py) only calls `Pipeline.image_to_text` / `Pipeline.fix_text`,
so the Telegram layer does not need to know anything about OCR or the model.
"""
import io
import os
import re
import time

import pytesseract
from PIL import Image, ImageOps

from .corrector import Corrector

if os.environ.get("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
elif os.name == "nt" and os.path.exists(r"C:\Program Files\Tesseract-OCR\tesseract.exe"):
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

_user_tessdata = os.path.join(os.environ.get("LOCALAPPDATA", ""), "tessdata")
if not os.environ.get("TESSDATA_PREFIX") and os.path.exists(os.path.join(_user_tessdata, "rus.traineddata")):
    os.environ["TESSDATA_PREFIX"] = _user_tessdata    # language data incl. Russian (see README)

TesseractNotFoundError = pytesseract.TesseractNotFoundError
MIN_SIDE = 1500           # small phone photos are upscaled: Tesseract reads them better


def preprocess(image_bytes: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("L")      # fix phone rotation, grayscale
    if max(img.size) < MIN_SIDE:
        k = MIN_SIDE / max(img.size)
        img = img.resize((int(img.width * k), int(img.height * k)), Image.LANCZOS)
    return img


def run_ocr(image_bytes: bytes, lang: str = "eng") -> str:
    return pytesseract.image_to_string(preprocess(image_bytes), lang=lang)


class Pipeline:
    def __init__(self, model_path: str = "models/best.pt", device: str = "auto",
                 guard_vocab: str = None):
        """guard_vocab: clean text file for the rule-based OutputGuard (see postprocess.py);
        defaults to data/clean_train.txt next to this package if it exists."""
        if guard_vocab is None:
            default = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "clean_train.txt")
            guard_vocab = default if os.path.exists(default) else None
        self.corrector = Corrector(model_path, device, guard_vocab)
        # Russian model (optional): models/best_ru.pt + data_ru/clean_train.txt for its guard
        root = os.path.dirname(os.path.dirname(__file__))
        ru_model = os.path.join(root, "models", "best_ru.pt")
        ru_vocab = os.path.join(root, "data_ru", "clean_train.txt")
        self.corrector_ru = (Corrector(ru_model, device, ru_vocab if os.path.exists(ru_vocab) else None)
                             if os.path.exists(ru_model) else None)

    @property
    def has_ru(self):
        return self.corrector_ru is not None

    def fix_text(self, raw_text: str, typed: bool = False, lang: str = "en"):
        """Correct OCR text (or typed text, typed=True) with our model for `lang`.
        Returns (corrected_text, seconds). Russian without a Russian model: text is only re-flowed."""
        t0 = time.time()
        if lang == "ru":
            if self.corrector_ru is None:
                paras = re.split(r"\n\s*\n", raw_text)
                return "\n".join(" ".join(p.split()) for p in paras if p.strip()), 0.0
            fixed = self.corrector_ru.correct_text(raw_text, typed=typed)
        else:
            fixed = self.corrector.correct_text(raw_text, typed=typed)
        return fixed, time.time() - t0

    def _english_ratio(self, text):
        words = re.findall(r"[A-Za-z]+", text)
        guard = self.corrector.guard
        if not words or guard is None:
            return 1.0 if words else 0.0
        return sum(guard.known(w) for w in words) / len(words)

    def ocr(self, image_bytes: bytes):
        """OCR with language detection. Returns (raw_text, lang) with lang 'en' or 'ru'.
        English is tried first; if the result does not look like English words, the page is
        read again with the Russian model and kept if it is mostly Cyrillic."""
        img = preprocess(image_bytes)
        raw = pytesseract.image_to_string(img, lang="eng")
        if self._english_ratio(raw) >= 0.5:
            return raw, "en"
        try:
            raw_ru = pytesseract.image_to_string(img, lang="rus")
        except pytesseract.TesseractError:            # Russian data not installed
            return raw, "en"
        cyr = len(re.findall(r"[А-Яа-яЁё]", raw_ru))
        if cyr >= 8 and cyr >= 0.6 * max(1, sum(ch.isalpha() for ch in raw_ru)):
            return raw_ru, "ru"
        return raw, "en"

    def image_to_text(self, image_bytes: bytes):
        """Full pipeline for a photo. Returns (raw_ocr_text, corrected_text, seconds_for_correction).
        Russian pages use the Russian model if models/best_ru.pt exists."""
        raw, lang = self.ocr(image_bytes)
        if not raw.strip():
            return raw, "", 0.0
        fixed, dt = self.fix_text(raw, lang=lang)
        return raw, fixed, dt
