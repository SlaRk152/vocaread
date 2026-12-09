"""VocaRead Telegram bot: photo -> OCR -> our correction model -> TTS -> audio.

Run from the repository root:
    python bot/bot.py

The token is read from the TELEGRAM_BOT_TOKEN environment variable or from a
`.env` file in the repository root (TELEGRAM_BOT_TOKEN=...). Never commit .env.

Optional env vars:
    VOCAREAD_MODEL   path to checkpoint (default models/best.pt)
    TESSERACT_CMD    full path to tesseract.exe if it is not found automatically
    VOCAREAD_DEVICE  cpu / cuda / auto (default auto)
"""
import asyncio, difflib, html, io, logging, os, re, sys, time, uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def load_dotenv(path=os.path.join(ROOT, ".env")):
    """Minimal .env reader (KEY=VALUE lines); real environment variables win."""
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv()

from telegram import (BotCommand, InlineKeyboardButton as Btn, InlineKeyboardMarkup, Update)
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest
from telegram.ext import (Application, CallbackQueryHandler, CommandHandler, ContextTypes,
                          MessageHandler, PicklePersistence, filters)

from vocaread.ocr import Pipeline, TesseractNotFoundError
from vocaread.translate import detect_lang, translate
from vocaread import effects as fx
from vocaread.tts import (ACCENT_GROUPS, BASE_VOICES, load_catalog, prewarm_samples, sample_async,
                          synthesize_async, voice_info, voice_label, voices_in_group)

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)   # httpx logs full URLs incl. the token
log = logging.getLogger("vocaread")

MODEL_PATH = os.environ.get("VOCAREAD_MODEL", os.path.join(ROOT, "models", "best.pt"))
PIPE = Pipeline(MODEL_PATH, os.environ.get("VOCAREAD_DEVICE", "auto"))
MODEL_NAME = PIPE.corrector.cfg.get("name", PIPE.corrector.cfg.get("exp", "?"))
log.info("Loaded model %s (%s) on %s", MODEL_PATH, PIPE.corrector.cfg.get("exp"), PIPE.corrector.device)
log.info("Voice catalog: %d voices", len(load_catalog()))

MAX_TG = 3800            # Telegram message limit is 4096 chars; keep a margin for markup
KEEP_RESULTS = 30        # results remembered per user for the inline buttons
LANG_NAME = {"en": "English", "ru": "Russian"}
FLAG = {"en": "🇬🇧", "ru": "🇷🇺"}

# ---------------------------------------------------------------- texts
WELCOME = (
    "👋 <b>Hi, I'm VocaRead!</b>\n\n"
    "I read printed text aloud. Send me a <b>photo</b> of a book page, a document or a sign "
    "and I will:\n"
    "1️⃣ recognise the text (OCR),\n"
    "2️⃣ fix OCR mistakes with our own neural network (English),\n"
    "3️⃣ read it aloud in the voice you choose, or translate it (English ↔ Russian).\n\n"
    "📸 Try it now: send a photo. You can also type any text and I'll fix and read it.\n\n"
    "/voices lets you listen to all voices and pick your favourite.\n"
    "/help shows tips, /about explains how it works."
)
HELP = (
    "<b>How to use VocaRead</b>\n\n"
    "📸 <b>Send a photo</b> (or an image file) with English or Russian text.\n"
    "⌨️ <b>Send text</b> to see how the model fixes typos and to hear it.\n\n"
    "<b>Buttons under every result</b>\n"
    "👨 Male / 👩 Female: read it with the base voice\n"
    "⭐ My voice: your favourite voice (set it in /voices)\n"
    "🎙 More voices: pick an accent, then a voice\n"
    "🌐 Translate: English ↔ Russian, then listen to the translation\n"
    "✨ Effects: fun voices (Anime, Chipmunk, Giant, Robot, Echo hall, Old radio, Alien, Ghost)\n"
    "📄 Raw OCR: what Tesseract saw before our correction\n"
    "🐢 Slow / 🔁 Again: replay the last voice slowly / once more\n\n"
    "<b>Commands</b>\n"
    "/voices  all voices with samples, set your favourite ⭐\n"
    "/raw  show or hide the raw OCR text automatically\n"
    "/clear  delete all messages in this chat (last 48 hours)\n"
    "/about  how VocaRead works\n\n"
    "<b>Tips for good photos</b>\n"
    "• good light, no shadows on the page\n"
    "• hold the phone straight above the text\n"
    "• one page per photo, text in focus\n"
    "• send as a <i>file</i> for maximum quality"
)
ABOUT = (
    "<b>About VocaRead</b>\n\n"
    "<code>photo → Tesseract OCR → our correction model → neural TTS → audio</code>\n\n"
    "🧠 The correction model is a character-level sequence-to-sequence network that we designed "
    "and trained from scratch (no pretrained weights) on synthetic OCR errors generated from "
    "public-domain books.\n"
    f"Current model: <b>{html.escape(MODEL_NAME)}</b>\n\n"
    "🔧 Reused tools: Tesseract (OCR), Microsoft Edge neural voices via edge-tts (speech, "
    "gTTS as a fallback), Google Translate via deep-translator (translation).\n"
    + ("Russian text is corrected by a second model of the same design, trained from scratch on "
       "Russian classics.\n" if PIPE.has_ru else
       "Russian text is read and translated, but not corrected: our model is trained on English.\n") +
    "Changed words are shown in <b><u>bold underline</u></b>."
)
BLURRY = ("😕 I couldn't read any clear text in this photo.\n\n"
          "Try again with better light, the phone held straight above the page, "
          "and the text in focus. Send /help for more tips.")
NOT_IMAGE = "📎 I can only read images. Please send a photo or an image file (JPG, PNG)."
OTHER = "📸 Send me a photo of a text, or just type some text. /help for tips."
CHOOSE = "\n\n🔊 <b>Choose a voice to read it aloud:</b>"

DESCRIPTION = ("VocaRead reads printed text aloud.\n\n"
               "Send a photo of a page: the bot recognises the text, fixes OCR errors with a "
               "neural network trained from scratch, and reads it in the voice you choose. "
               "It can also translate English ↔ Russian.")
SHORT_DESCRIPTION = "Photo of text → corrected text → audio in 30+ voices. EN↔RU translation."
COMMANDS = [BotCommand("start", "Welcome and quick start"),
            BotCommand("voices", "Listen to voices, set your favourite"),
            BotCommand("help", "How to use, photo tips"),
            BotCommand("raw", "Show/hide raw OCR text"),
            BotCommand("clear", "Delete all messages in this chat"),
            BotCommand("about", "How VocaRead works")]


# ---------------------------------------------------------------- helpers
def highlight_changes(raw: str, fixed: str):
    """HTML of `fixed` with words that differ from `raw` in bold underline; returns (html, n_changed)."""
    # Compare words only (any whitespace, incl. line/paragraph breaks, is a separator), but
    # rebuild the output with the corrected text's own spacing so paragraphs are kept.
    a = raw.split()
    parts = re.findall(r"\S+|\s+", fixed)              # words and the whitespace between them
    widx = [i for i, p in enumerate(parts) if not p.isspace()]
    b = [parts[i] for i in widx]
    marked = [False] * len(b)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if op == "replace" and i2 - i1 == j2 - j1:
            for k in range(j2 - j1):                  # word-by-word: mark only words that differ
                if a[i1 + k] != b[j1 + k]:
                    marked[j1 + k] = True
        else:
            for k in range(j1, j2):
                marked[k] = True
    out = [html.escape(p) for p in parts]
    for n, i in enumerate(widx):
        if marked[n]:
            out[i] = f"<b><u>{out[i]}</u></b>"
    return "".join(out), sum(marked)


def looks_like_text(raw: str) -> bool:
    letters = sum(c.isalpha() for c in raw)
    visible = sum(not c.isspace() for c in raw)
    return letters >= 8 and letters >= 0.5 * max(1, visible)


def remember(ctx, item: dict) -> str:
    store = ctx.user_data.setdefault("results", {})
    key = uuid.uuid4().hex[:10]
    store[key] = item
    while len(store) > KEEP_RESULTS:
        store.pop(next(iter(store)))
    return key


def my_voice(ctx, lang):
    vid = ctx.user_data.get(f"voice_{lang}")
    return voice_info(vid) if vid else None


# ---------------------------------------------------------------- keyboards
def main_kb(ctx, key: str, item: dict) -> InlineKeyboardMarkup:
    lang = item["lang"]
    rows = [[Btn("👨 Male", callback_data=f"g:m:{key}"), Btn("👩 Female", callback_data=f"g:f:{key}")]]
    mine = my_voice(ctx, lang)
    if mine:
        rows.append([Btn(f"⭐ My voice: {mine['name']}", callback_data=f"g:my:{key}")])
    target = "RU" if lang == "en" else "EN"
    rows.append([Btn("🎙 More voices", callback_data=f"mv:{key}"),
                 Btn(f"🌐 Translate → {target}", callback_data=f"tr:{key}")])
    if fx.available():
        rows.append([Btn("✨ Effects", callback_data=f"fx:{key}")])
    last = []
    if item.get("ocr") or item.get("raw", "").strip() != item["fixed"].strip():
        last.append(Btn("📄 Raw OCR" if item.get("ocr") else "📄 Original", callback_data=f"raw:{key}"))
    if item.get("voice"):
        last += [Btn("🐢 Slow", callback_data=f"slow:{key}"), Btn("🔁 Again", callback_data=f"again:{key}")]
    if last:
        rows.append(last)
    return InlineKeyboardMarkup(rows)


def groups_kb(lang: str, prefix: str, key: str = "", back: str = None) -> InlineKeyboardMarkup:
    """Accent groups; prefix 'ac' (under a result) or 'cg' (catalog)."""
    suffix = f":{key}" if key else ""
    rows = []
    for g, title, _ in ACCENT_GROUPS[lang]:
        n = len(voices_in_group(lang, g))
        if n:
            rows.append([Btn(f"{title} ({n})", callback_data=f"{prefix}:{lang}:{g}{suffix}")])
    if back:
        rows.append([Btn("⬅️ Back", callback_data=back)])
    return InlineKeyboardMarkup(rows)


def voices_kb(lang: str, group: str, key: str) -> InlineKeyboardMarkup:
    vs = voices_in_group(lang, group)
    rows = [[Btn(voice_label(v), callback_data=f"v:{v['id']}:{key}") for v in vs[i:i + 2]]
            for i in range(0, len(vs), 2)]
    nav = [Btn("⬅️ Accents", callback_data=f"mv:{key}"), Btn("✖️ Close", callback_data=f"bk:{key}")]
    if lang == "en":
        rows.append(nav)
    else:
        rows.append([nav[1]])
    return InlineKeyboardMarkup(rows)


def effects_kb(key: str) -> InlineKeyboardMarkup:
    names = list(fx.EFFECTS)
    rows = [[Btn(fx.EFFECTS[n][0], callback_data=f"fe:{n}:{key}") for n in names[i:i + 2]]
            for i in range(0, len(names), 2)]
    rows.append([Btn("✖️ Close", callback_data=f"bk:{key}")])
    return InlineKeyboardMarkup(rows)


ANIME_VOICE = {"en": "en-US-AnaNeural", "ru": "ru-RU-SvetlanaNeural"}


async def speak_effect(ctx, chat_id, item: dict, effect: str, reply_to=None):
    label, gender, _ = fx.EFFECTS[effect]
    lang = item["lang"]
    voice = (ANIME_VOICE[lang] if effect == "anime" and voice_info(ANIME_VOICE[lang])
             else BASE_VOICES[lang][gender])
    await ctx.bot.send_chat_action(chat_id, ChatAction.UPLOAD_VOICE)
    audio = await synthesize_async(item["fixed"], voice, lang, False)
    audio = await asyncio.to_thread(fx.apply, audio, effect)
    await ctx.bot.send_audio(chat_id, audio=io.BytesIO(audio), filename=f"vocaread_{effect}.mp3",
                             title=f"VocaRead · {label}", performer="VocaRead effects",
                             reply_to_message_id=reply_to)


def catalog_root_kb() -> InlineKeyboardMarkup:
    rows = []
    for lang in ("en", "ru"):
        for g, title, _ in ACCENT_GROUPS[lang]:
            n = len(voices_in_group(lang, g))
            if n:
                rows.append([Btn(f"{title} ({n})", callback_data=f"cg:{lang}:{g}")])
    return InlineKeyboardMarkup(rows)


def catalog_voices_kb(ctx, lang: str, group: str) -> InlineKeyboardMarkup:
    mine = ctx.user_data.get(f"voice_{lang}")
    rows = []
    for v in voices_in_group(lang, group):
        star = "✅" if v["id"] == mine else "⭐ Set"
        rows.append([Btn(f"▶️ {voice_label(v)}", callback_data=f"cs:{v['id']}"),
                     Btn(star, callback_data=f"cd:{v['id']}:{group}")])
    rows.append([Btn("⬅️ Back", callback_data="cb")])
    return InlineKeyboardMarkup(rows)


# ---------------------------------------------------------------- sending
async def set_status(msg, text):
    try:
        await msg.edit_text(text, parse_mode=ParseMode.HTML)
    except BadRequest:
        pass


async def edit_kb(q, kb):
    try:
        await q.edit_message_reply_markup(reply_markup=kb)
    except BadRequest:                                   # "message is not modified"
        pass


async def speak(ctx, chat_id, item: dict, voice: str, slow=False, reply_to=None):
    await ctx.bot.send_chat_action(chat_id, ChatAction.UPLOAD_VOICE)
    audio = await synthesize_async(item["fixed"], voice, item["lang"], slow)
    v = voice_info(voice)
    title = f"VocaRead · {v['name'] if v else voice}" + (" (slow)" if slow else "")
    await ctx.bot.send_audio(chat_id, audio=io.BytesIO(audio), filename="vocaread.mp3", title=title,
                             performer=v["locale"] if v else "VocaRead", reply_to_message_id=reply_to)


async def deliver(update: Update, ctx: ContextTypes.DEFAULT_TYPE, status, item: dict, timings: str,
                  show_raw: bool):
    """Replace the status message with the result card + voice buttons (audio comes on a click)."""
    chat_id = update.effective_chat.id
    key = remember(ctx, item)
    raw, fixed = item["raw"], item["fixed"]
    n_words = len(fixed.split())
    if item["lang"] == "en" or PIPE.has_ru:
        body, n = highlight_changes(raw, fixed)
        flag = f" {FLAG['ru']}" if item["lang"] == "ru" else ""
        header = f"✅ <b>Corrected text</b>{flag}  ·  {n_words} words, {n} fixed\n<i>{timings}</i>\n\n"
    else:
        body = html.escape(fixed)
        header = (f"✅ <b>Recognised text</b> {FLAG['ru']}  ·  {n_words} words\n<i>{timings} · Russian "
                  f"is read as is: our correction model is trained on English</i>\n\n")
    card = header + body + CHOOSE
    if len(card) > MAX_TG:                 # too long for one message: plain text, no highlight
        card = header + html.escape(fixed[:MAX_TG - len(header) - len(CHOOSE) - 20]) + " …" + CHOOSE
    if show_raw and item.get("ocr"):
        await ctx.bot.send_message(chat_id, "📄 <b>Raw OCR</b>\n\n" + html.escape(raw.strip()[:MAX_TG]),
                                   parse_mode=ParseMode.HTML)
    try:
        await status.edit_text(card, parse_mode=ParseMode.HTML, reply_markup=main_kb(ctx, key, item))
    except BadRequest:
        await update.message.reply_text(fixed[:MAX_TG], reply_markup=main_kb(ctx, key, item))


# ---------------------------------------------------------------- commands
async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(WELCOME, parse_mode=ParseMode.HTML)


async def help_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(HELP, parse_mode=ParseMode.HTML)


async def about(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(ABOUT, parse_mode=ParseMode.HTML)


async def toggle_raw(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    ctx.user_data["raw"] = not ctx.user_data.get("raw", False)
    state = "on 📄" if ctx.user_data["raw"] else "off (use the 📄 button when you need it)"
    await update.message.reply_text(f"Raw OCR text after each photo: {state}")


def catalog_text(ctx):
    mine = [voice_info(ctx.user_data.get(f"voice_{l}")) for l in ("en", "ru")]
    mine = [f"{FLAG[v['lang']]} {v['name']} ({v['locale']})" for v in mine if v]
    return ("🎙 <b>Voices</b>\n\nPick an accent, then press ▶️ to hear a sample or ⭐ to make a voice "
            "your favourite. It then appears as <b>⭐ My voice</b> under every result.\n\n"
            "Your favourites: " + (", ".join(mine) if mine else "none yet"))


CLEAR_SCAN = 5000        # how many message ids back /clear looks


async def clear_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    kb = InlineKeyboardMarkup([[Btn("🧹 Yes, delete everything", callback_data="clr:yes"),
                                Btn("Cancel", callback_data="clr:no")]])
    await update.message.reply_text(
        "🧹 <b>Clear this chat?</b>\n\nAll messages (yours and mine) from the last 48 hours will be "
        "deleted. Older ones can't be deleted by a bot: that is a Telegram rule.",
        parse_mode=ParseMode.HTML, reply_markup=kb)


async def do_clear(q, ctx):
    chat_id, last_id = q.message.chat_id, q.message.message_id
    await q.answer("🧹 Clearing…")
    deleted_any = False
    ids = list(range(last_id, max(0, last_id - CLEAR_SCAN), -1))
    for i in range(0, len(ids), 100):                  # Telegram accepts up to 100 ids per call
        try:
            deleted_any |= bool(await ctx.bot.delete_messages(chat_id, ids[i:i + 100]))
        except Exception as e:                         # ids that don't exist / too old are skipped
            log.debug("delete_messages: %r", e)
    ctx.user_data["results"] = {}
    await ctx.bot.send_message(
        chat_id, "🧹 Chat cleared." + ("" if deleted_any else " Nothing to delete.") +
        "\nMessages older than 48 hours stay (Telegram doesn't let bots delete them). "
        "To remove them, use ⋮ → <b>Clear history</b> in the chat menu.\n\n"
        "Send a photo or text to start again.", parse_mode=ParseMode.HTML)


async def voices_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(catalog_text(ctx), parse_mode=ParseMode.HTML,
                                     reply_markup=catalog_root_kb())


# ---------------------------------------------------------------- messages
async def on_photo(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    msg = update.message
    status = await msg.reply_text("📥 Got it! Reading the photo…")
    await ctx.bot.send_chat_action(update.effective_chat.id, ChatAction.TYPING)
    f = await (msg.photo[-1].get_file() if msg.photo else msg.document.get_file())
    data = bytes(await f.download_as_bytearray())

    t0 = time.time()
    try:
        raw, lang = await asyncio.to_thread(PIPE.ocr, data)
    except TesseractNotFoundError:
        await set_status(status, "⚠️ OCR engine is not installed on the server (see README).")
        return
    except Exception:
        log.exception("OCR failed")
        await set_status(status, "⚠️ I couldn't open this image. Please send a JPG or PNG photo.")
        return
    t_ocr = time.time() - t0
    if not looks_like_text(raw):
        await set_status(status, BLURRY)
        return

    if lang == "ru" and not PIPE.has_ru:                  # no Russian model: show text as read
        fixed, _ = await asyncio.to_thread(PIPE.fix_text, raw, False, "ru")
        timings = f"OCR {t_ocr:.1f}s"
    else:
        await set_status(status, "🧠 Text found! Fixing OCR mistakes…")
        fixed, t_fix = await asyncio.to_thread(PIPE.fix_text, raw, False, lang)
        timings = f"OCR {t_ocr:.1f}s · correction {t_fix:.1f}s"
    if not fixed.strip():
        await set_status(status, BLURRY)
        return
    item = {"raw": raw, "fixed": fixed, "lang": lang, "ocr": True}
    await deliver(update, ctx, status, item, timings, ctx.user_data.get("raw", False))


async def on_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    raw = update.message.text
    lang = detect_lang(raw)
    if lang == "ru" and not PIPE.has_ru:
        status = await update.message.reply_text("📝 Got it!")
        fixed, timings = "\n".join(l.strip() for l in raw.splitlines() if l.strip()), "Russian text"
    else:
        status = await update.message.reply_text("🧠 Fixing mistakes…")
        fixed, t_fix = await asyncio.to_thread(PIPE.fix_text, raw, True, lang)
        timings = f"correction {t_fix:.1f}s"
    if not fixed.strip():
        await set_status(status, "🤔 I couldn't find any text there.")
        return
    await deliver(update, ctx, status, {"raw": raw, "fixed": fixed, "lang": lang, "ocr": False},
                  timings, show_raw=False)


async def on_other_document(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(NOT_IMAGE)


async def on_other(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(OTHER)


# ---------------------------------------------------------------- buttons
async def on_catalog_button(q, ctx, parts):
    action = parts[0]
    if action == "cb":
        await edit_kb(q, catalog_root_kb())
        await q.answer()
    elif action == "cg":                                 # cg:<lang>:<group>
        await q.answer()
        await edit_kb(q, catalog_voices_kb(ctx, parts[1], parts[2]))
    elif action == "cs":                                 # cs:<voice> -> play sample
        v = voice_info(parts[1])
        await q.answer(f"▶️ {v['name'] if v else parts[1]}")
        await ctx.bot.send_chat_action(q.message.chat_id, ChatAction.UPLOAD_VOICE)
        audio = await sample_async(parts[1])
        await ctx.bot.send_audio(q.message.chat_id, audio=io.BytesIO(audio), filename="sample.mp3",
                                 title=f"Sample · {v['name'] if v else parts[1]}",
                                 performer=v["locale"] if v else "VocaRead")
    elif action == "cd":                                 # cd:<voice>:<group> -> set favourite
        v = voice_info(parts[1])
        if not v:
            await q.answer()
            return
        ctx.user_data[f"voice_{v['lang']}"] = v["id"]
        await q.answer(f"⭐ {v['name']} is now your {LANG_NAME[v['lang']]} voice")
        try:
            await q.edit_message_text(catalog_text(ctx), parse_mode=ParseMode.HTML,
                                      reply_markup=catalog_voices_kb(ctx, v["lang"], parts[2]))
        except BadRequest:
            pass


async def on_button(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    parts = q.data.split(":")
    action = parts[0]
    if action in ("cb", "cg", "cs", "cd"):
        await on_catalog_button(q, ctx, parts)
        return
    if action == "clr":
        if parts[1] == "yes":
            await do_clear(q, ctx)
        else:
            await q.answer("Cancelled")
            try:
                await q.message.delete()
            except BadRequest:
                pass
        return
    key = parts[-1]
    item = ctx.user_data.get("results", {}).get(key)
    if not item:
        await q.answer("This result is too old. Send it again.", show_alert=True)
        return
    chat_id, mid = q.message.chat_id, q.message.message_id
    lang = item.setdefault("lang", "en")                 # results saved by older bot versions

    if action in ("g", "v"):                             # g:<m|f|my>:<key>  /  v:<voice>:<key>
        if action == "v":
            voice = parts[1]
        elif parts[1] == "my" and my_voice(ctx, lang):
            voice = my_voice(ctx, lang)["id"]
        else:
            voice = BASE_VOICES[lang]["male" if parts[1] == "m" else "female"]
        v = voice_info(voice)
        await q.answer(f"🔊 {v['name'] if v else voice}")
        first = not item.get("voice")
        item["voice"] = voice                            # Slow / Again reuse it
        if first and action == "g":
            await edit_kb(q, main_kb(ctx, key, item))
        await speak(ctx, chat_id, item, voice, reply_to=mid)
    elif action == "mv":                                 # more voices -> accent groups
        await q.answer()
        if lang == "ru":
            await edit_kb(q, voices_kb("ru", "RU", key))
        else:
            await edit_kb(q, groups_kb(lang, "ac", key, back=f"bk:{key}"))
    elif action == "ac":                                 # ac:<lang>:<group>:<key>
        await q.answer()
        await edit_kb(q, voices_kb(parts[1], parts[2], key))
    elif action == "fx":                                 # effects menu
        await q.answer("✨ Pick an effect")
        await edit_kb(q, effects_kb(key))
    elif action == "fe":                                 # fe:<effect>:<key>
        if parts[1] not in fx.EFFECTS:
            await q.answer()
            return
        await q.answer(f"{fx.EFFECTS[parts[1]][0]}…")
        try:
            await speak_effect(ctx, chat_id, item, parts[1], reply_to=mid)
        except Exception as e:
            log.error("effect %s failed: %r", parts[1], e)
            await ctx.bot.send_message(chat_id, "⚠️ This effect failed, please try another one.",
                                       reply_to_message_id=mid)
    elif action == "bk":
        await q.answer()
        await edit_kb(q, main_kb(ctx, key, item))
    elif action == "tr":
        await q.answer("🌐 Translating…")
        await ctx.bot.send_chat_action(chat_id, ChatAction.TYPING)
        try:
            out, src, tgt = await asyncio.to_thread(translate, item["fixed"])
        except Exception as e:
            log.error("translation failed: %r", e)
            await ctx.bot.send_message(chat_id, "⚠️ Translation service is busy, please try again.",
                                       reply_to_message_id=mid)
            return
        new = {"raw": item["fixed"], "fixed": out, "lang": tgt, "ocr": False}
        new_key = remember(ctx, new)
        text = (f"🌐 <b>Translation</b> {FLAG[src]} → {FLAG[tgt]}\n\n" + html.escape(out[:MAX_TG]) + CHOOSE)
        await ctx.bot.send_message(chat_id, text, parse_mode=ParseMode.HTML, reply_to_message_id=mid,
                                   reply_markup=main_kb(ctx, new_key, new))
    elif action == "raw":
        await q.answer()
        title = "📄 <b>Raw OCR</b> (before correction)" if item.get("ocr") else "📄 <b>Original</b>"
        await ctx.bot.send_message(chat_id, title + "\n\n" + html.escape(item["raw"].strip()[:MAX_TG]),
                                   parse_mode=ParseMode.HTML, reply_to_message_id=mid)
    elif action in ("slow", "again"):
        voice = item.get("voice") or BASE_VOICES[lang]["female"]
        await q.answer("🐢 Reading slowly…" if action == "slow" else "🔁 Once more…")
        await speak(ctx, chat_id, item, voice, slow=action == "slow", reply_to=mid)
    else:
        await q.answer()


async def on_error(update, ctx: ContextTypes.DEFAULT_TYPE):
    log.error("error: %r", ctx.error)
    if isinstance(update, Update) and update.effective_chat:
        try:
            await ctx.bot.send_message(update.effective_chat.id,
                                       "⚠️ Something went wrong, please try again.")
        except Exception:
            pass


async def post_init(app: Application):
    """Set the command menu and profile texts; pre-generate voice samples in the background."""
    try:
        await app.bot.set_my_commands(COMMANDS)
        await app.bot.set_my_description(DESCRIPTION)
        await app.bot.set_my_short_description(SHORT_DESCRIPTION)
    except Exception as e:                       # not critical for the bot to work
        log.warning("could not set bot profile: %r", e)
    app.create_task(prewarm_samples())


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        sys.exit("Set TELEGRAM_BOT_TOKEN (env var or .env file), token from @BotFather.")
    # user settings (favourite voices, /raw, recent results) survive restarts; file is git-ignored
    state = PicklePersistence(os.path.join(ROOT, "bot_state.pickle"))
    app = Application.builder().token(token).persistence(state).post_init(post_init).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("about", about))
    app.add_handler(CommandHandler("voices", voices_cmd))
    app.add_handler(CommandHandler("clear", clear_cmd))
    app.add_handler(CommandHandler("raw", toggle_raw))
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, on_photo))
    app.add_handler(MessageHandler(filters.Document.ALL, on_other_document))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_handler(MessageHandler(~filters.COMMAND, on_other))
    app.add_error_handler(on_error)
    log.info("Bot is running. Press Ctrl+C to stop.")
    app.run_polling()


if __name__ == "__main__":
    main()
