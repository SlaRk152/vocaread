"""Text-to-speech module: text -> MP3 audio bytes.

Main engine: edge-tts (Microsoft Edge neural voices, reused library), which offers
many English voices (US, UK, Australian, Indian and other accents) and Russian voices.
Fallback: gTTS (Google), used automatically if edge-tts fails (e.g. no connection).

Long texts are split into sentence-sized pieces and the MP3 parts are concatenated
(MP3 frames can be joined byte by byte).
"""
import asyncio
import io
import json
import os
import re
import time

import edge_tts
from gtts import gTTS, gTTSError

MAX_CHARS = 3000          # one request per piece, well under the services' limits
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, "cache")
CATALOG_PATH = os.path.join(CACHE_DIR, "voices.json")
SAMPLES_DIR = os.path.join(CACHE_DIR, "samples")

# Default voices for the two big buttons
BASE_VOICES = {
    "en": {"male": "en-US-GuyNeural", "female": "en-US-JennyNeural"},
    "ru": {"male": "ru-RU-DmitryNeural", "female": "ru-RU-SvetlanaNeural"},
}
# Accent groups shown in "More voices" / /voices (key -> title, locales)
ACCENT_GROUPS = {
    "en": [("US", "🇺🇸 American", ["en-US"]),
           ("GB", "🇬🇧 British", ["en-GB"]),
           ("AU", "🇦🇺 Australian", ["en-AU"]),
           ("IN", "🇮🇳 Indian", ["en-IN"]),
           ("XX", "🌍 Other English", None)],          # None = every other en-* locale
    "ru": [("RU", "🇷🇺 Russian", ["ru-RU"])],
}
SAMPLE_TEXT = {"en": "Hello! I'm one of the VocaRead voices. Send me a photo and I will read it aloud.",
               "ru": "Привет! Я один из голосов VocaRead. Пришлите фото, и я прочитаю текст вслух."}


# ---------------------------------------------------------------- text preparation
def prepare_for_speech(text: str) -> str:
    """Make text easier to read aloud:
    * every line becomes its own sentence, so there is a pause between chat lines;
    * '6-7' / '6–7' is read as 'six seven' instead of 'six minus seven' or being skipped."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    lines = [ln if ln[-1] in ".!?,;:" else ln + "." for ln in lines]
    text = " ".join(lines)
    return re.sub(r"(?<=\d)\s*[-–]\s*(?=\d)", " ", text)


def split_for_tts(text: str, max_chars: int = MAX_CHARS):
    """Split text on sentence boundaries into pieces of at most max_chars."""
    text = " ".join(prepare_for_speech(text).split())
    if len(text) <= max_chars:
        return [text] if text else []
    parts, cur = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", text):
        if cur and len(cur) + 1 + len(sent) > max_chars:
            parts.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        parts.append(cur)
    return parts


# ---------------------------------------------------------------- voice catalog
_catalog = None


def _pretty(v):
    name = v["ShortName"].split("-", 2)[-1].replace("Neural", "")
    name = name.replace("Multilingual", " (multilingual)").replace("Expressive", " (expressive)")
    return name.strip()


def load_catalog(max_age_days=7):
    """All English and Russian edge-tts voices: list of {id, name, gender, locale, lang}.
    Cached in cache/voices.json so the bot starts fast and works if the list API is down."""
    global _catalog
    if _catalog is not None:
        return _catalog
    fresh = os.path.exists(CATALOG_PATH) and time.time() - os.path.getmtime(CATALOG_PATH) < max_age_days * 86400
    voices = None
    if not fresh:
        try:
            raw = asyncio.run(edge_tts.list_voices())
            voices = [{"id": v["ShortName"], "name": _pretty(v), "gender": v["Gender"].lower(),
                       "locale": v["Locale"], "lang": v["Locale"][:2]}
                      for v in raw if v["Locale"].startswith(("en-", "ru-"))]
            voices.sort(key=lambda v: (v["locale"], v["gender"], v["name"]))
            os.makedirs(CACHE_DIR, exist_ok=True)
            json.dump(voices, open(CATALOG_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        except Exception:
            voices = None
    if voices is None and os.path.exists(CATALOG_PATH):
        voices = json.load(open(CATALOG_PATH, encoding="utf-8"))
    if voices is None:                                  # offline and no cache: base voices only
        voices = [{"id": vid, "name": vid.split("-")[-1].replace("Neural", ""), "gender": g,
                   "locale": vid[:5], "lang": lang}
                  for lang, d in BASE_VOICES.items() for g, vid in d.items()]
    _catalog = voices
    return voices


def voice_info(voice_id):
    return next((v for v in load_catalog() if v["id"] == voice_id), None)


def voices_in_group(lang, group_key):
    groups = ACCENT_GROUPS[lang]
    for key, _, locales in groups:
        if key == group_key:
            if locales is None:
                listed = {loc for _, _, locs in groups if locs for loc in locs}
                return [v for v in load_catalog() if v["lang"] == lang and v["locale"] not in listed]
            return [v for v in load_catalog() if v["locale"] in locales]
    return []


def voice_label(v):
    return ("👨 " if v["gender"] == "male" else "👩 ") + v["name"]


# ---------------------------------------------------------------- synthesis
async def _edge(text, voice, slow):
    out = io.BytesIO()
    com = edge_tts.Communicate(text, voice, rate="-30%" if slow else "+0%")
    async for chunk in com.stream():
        if chunk["type"] == "audio":
            out.write(chunk["data"])
    data = out.getvalue()
    if not data:
        raise RuntimeError("edge-tts returned no audio")
    return data


def _gtts(text, lang, slow):
    buf = io.BytesIO()
    gTTS(text=text, lang=lang, slow=slow, tld="us" if lang == "en" else "com").write_to_fp(buf)
    return buf.getvalue()


async def synthesize_async(text: str, voice: str = None, lang: str = "en", slow: bool = False) -> bytes:
    """MP3 bytes for `text` in edge-tts `voice` (default: base female voice of `lang`).
    Falls back to gTTS per piece if edge-tts fails twice."""
    voice = voice or BASE_VOICES.get(lang, BASE_VOICES["en"])["female"]
    lang = voice[:2] if voice[:2] in BASE_VOICES else lang
    buf = io.BytesIO()
    for piece in split_for_tts(text):
        for attempt in range(2):
            try:
                buf.write(await _edge(piece, voice, slow))
                break
            except Exception:
                if attempt == 1:
                    try:
                        buf.write(await asyncio.to_thread(_gtts, piece, lang, slow))
                    except gTTSError:
                        raise RuntimeError("both TTS engines failed")
    return buf.getvalue()


def synthesize(text: str, voice: str = None, lang: str = "en", slow: bool = False) -> bytes:
    """Synchronous wrapper of synthesize_async (for scripts and tests)."""
    return asyncio.run(synthesize_async(text, voice, lang, slow))


async def sample_async(voice: str) -> bytes:
    """Short demo phrase in `voice`, generated once and cached in cache/samples/."""
    path = os.path.join(SAMPLES_DIR, voice + ".mp3")
    if os.path.exists(path):
        return open(path, "rb").read()
    data = await synthesize_async(SAMPLE_TEXT.get(voice[:2], SAMPLE_TEXT["en"]), voice)
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    open(path, "wb").write(data)
    return data


async def prewarm_samples():
    """Generate missing voice samples in the background (called once at bot start)."""
    for v in load_catalog():
        try:
            await sample_async(v["id"])
        except Exception:
            pass
