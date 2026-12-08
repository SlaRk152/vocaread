"""EN <-> RU translation (reused service, not our model).

Direction is detected automatically from the alphabet: mostly Cyrillic text is
translated to English, everything else to Russian.

Engines, tried in order until one returns text in the target language:
Google Translate's public `gtx` endpoint, deep-translator's GoogleTranslator (its web
page often answers HTTP 429 when many requests come from one IP) and deep-translator's
MyMemoryTranslator, so the button keeps working during a demo.
"""
import re

import requests
from deep_translator import GoogleTranslator, MyMemoryTranslator

MAX_CHARS = 4500


def detect_lang(text: str) -> str:
    cyr = len(re.findall(r"[А-Яа-яЁё]", text))
    lat = len(re.findall(r"[A-Za-z]", text))
    return "ru" if cyr > lat else "en"


def _gtx(text, target):
    r = requests.get("https://translate.googleapis.com/translate_a/single",
                     params={"client": "gtx", "sl": "auto", "tl": target, "dt": "t", "q": text},
                     timeout=20)
    r.raise_for_status()
    return "".join(seg[0] for seg in r.json()[0] if seg and seg[0])


def _mymemory(text, target):
    src = "ru-RU" if target == "en" else "en-GB"
    return MyMemoryTranslator(source=src, target="en-GB" if target == "en" else "ru-RU").translate(text)


def translate(text: str):
    """Returns (translated_text, source_lang, target_lang)."""
    src = detect_lang(text)
    target = "en" if src == "ru" else "ru"
    text = text[:MAX_CHARS]
    errors = []
    for engine in (lambda t: _gtx(t, target),
                   lambda t: GoogleTranslator(source="auto", target=target).translate(t),
                   lambda t: _mymemory(t, target)):
        try:
            out = engine(text)
            if out and out.strip() and detect_lang(out) == target:
                return out, src, target
        except Exception as e:                   # try the next engine
            errors.append(repr(e))
    raise RuntimeError("translation failed: " + "; ".join(errors))
