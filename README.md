# VocaRead

VocaRead reads photographed or scanned text aloud. Send a photo to the Telegram bot and it replies with corrected text and an audio file.

```
photo -> Tesseract OCR (reused) -> our OCR-correction model (built and trained from scratch) -> neural TTS, edge-tts (reused) -> audio
                                                                    \-> optional EN<->RU translation (reused)
```

The core AI component is a **character-level sequence-to-sequence model that fixes OCR errors**. It was designed, implemented and trained from scratch by the team on a synthetic dataset we generate ourselves. OCR (Tesseract), text-to-speech (edge-tts, with gTTS as a fallback) and translation (Google Translate) are existing tools, reused as allowed by the course policy.

## What is built from scratch vs. reused

| Part | Status |
|---|---|
| Synthetic OCR-noise dataset generator (`vocaread/noise.py`, `scripts/prepare_data.py`) | built by us |
| Dictionary baseline (`vocaread/baseline.py`) | built by us |
| Seq2seq models: BiGRU+attention and Transformer (`vocaread/models.py`) | built by us, trained from scratch (no pretrained weights) |
| Training / evaluation / WER-CER metrics (`scripts/train.py`, `scripts/evaluate.py`, `vocaread/metrics.py`) | built by us |
| OCR + correction pipeline, image preprocessing (`vocaread/ocr.py`, `vocaread/corrector.py`) | built by us (Tesseract itself is reused) |
| TTS module: voice catalogue, accent groups, cached samples, text preparation, fallback (`vocaread/tts.py`) | built by us (edge-tts / gTTS voices are reused) |
| Translation EN↔RU with language detection and fallbacks (`vocaread/translate.py`) | built by us (Google Translate is reused) |
| Telegram bot (`bot/bot.py`) | built by us |
| Tesseract OCR, edge-tts, gTTS, deep-translator, PyTorch, python-telegram-bot | reused libraries |
| Clean text: 11 public-domain books from Project Gutenberg (NLTK `gutenberg` corpus) | reused data |

## Dataset

* **Clean text:** 11 English prose books from Project Gutenberg (`data/raw/`). We cut them into word-aligned segments of up to 72 characters.
* **Split:** the test set is a **held-out book** (*The Man Who Was Thursday*, Chesterton) that is never seen in training. The other books give about 88.5k training segments and 2.7k validation segments. The test set has 3,000 segments.
* **Noise:** `vocaread/noise.py` corrupts clean text the way OCR fails:
  * visual character confusions such as l/1/I, O/0, e/c, S/5, h/b
  * multi-character confusions: rn↔m, cl↔d, vv↔w, li↔h
  * dropped characters, and spurious specks (`. , ' ` -`)
  * lost spaces (merged words), extra spaces (split words), and case errors
* **Noise level:** a per-character error rate is sampled for each example. There are two data versions: **light** (1–4%) and **mixed** (2–12%). Training noise is regenerated for every batch, so the model never sees the same corruption twice. Validation and test noise is fixed with a seed.
* **Pairs:** every example is a (noisy → clean) pair, so no manual labelling is needed. `data/train_sample.tsv` shows example pairs.

## Experiments

| ID | Experiment |
|---|---|
| E0 | No correction (noisy text as is), the lower bound |
| E1 | Dictionary spell-checker baseline (edit distance ≤ 2 against the training vocabulary) |
| E2 | BiGRU encoder + GRU decoder with Luong attention, mixed noise |
| E3 | Transformer (d=256, 3+3 layers), **light** noise only |
| E4 | Transformer (d=256, 3+3 layers), mixed noise |
| E5 | Larger Transformer (d=384, 4+4 layers), mixed noise |

The metric is corpus **WER** (word error rate), and **CER** is also reported. The test set uses mixed noise, and the `light` columns show the same test sentences with light noise. The final model is the learned model with the lowest test WER, and it is copied to `models/best.pt`.

Results are written to `results/results.md`, `results/results.json` and `results/examples.md`. Per-run training logs are in `results/E*_train.json`.

## Results

Test set: 3,000 segments from the held-out book (never seen in training). Training: 12,000 steps, batch 256, AdamW with warmup and cosine decay, on an NVIDIA RTX 5070 Laptop GPU (8 GB).

| ID | Experiment | Test WER (mixed) | Test CER (mixed) | WER (light) | CER (light) | Train time |
|---|---|---|---|---|---|---|
| E0 | No correction (raw noisy OCR text) | 46.32% | 12.07% | 20.66% | 4.41% | – |
| E1 | Dictionary spell-checker baseline | 35.78% | 10.98% | 16.10% | 4.20% | – |
| E2 | **BiGRU + attention seq2seq (best)** | **10.15%** | **2.86%** | **4.49%** | **1.10%** | 16 min |
| E3 | Transformer, light-noise data | 33.43% | 9.96% | 15.61% | 4.14% | 16 min |
| E4 | Transformer, mixed-noise data | 29.51% | 9.03% | 15.84% | 4.51% | 16 min |
| E5 | Larger Transformer, mixed-noise data | 23.32% | 6.97% | 11.50% | 3.08% | 84 min |

**Findings**
* The best model (E2, BiGRU + attention) cuts word errors from 46.3% to 10.2%, a 78% relative reduction, and beats the dictionary baseline (35.8%) by a wide margin. It is also the fastest at inference (about 0.7 ms per line on the GPU).
* Training on mixed noise generalises better than training on light noise only (E4 vs E3 on the mixed test).
* A larger Transformer helps (E5 vs E4), but with this data size and training budget the Transformers still trail the recurrent model. A character-level task with short sequences and limited data suits the GRU's inductive bias, while the Transformers would need more steps or data.
* The dictionary baseline cannot fix merged or split words. The learned models can, because they rewrite the whole character sequence.

**Rule-based output guard (bot only).** Testing on real photos showed a few over-corrections, such as `i get up` → `in get up`, `32` → `Be?`, and `My` → `my`. The bot therefore runs a small guard after the model (`vocaread/postprocess.py`). The guard keeps numbers, undoes case-only changes to valid words, maps OCR readings of the pronoun (`i`, `l`, `lam`) to `I` / `I am`, and splits merged words such as `achest` → `a chest`. On the synthetic test set the guard costs about 0.4 WER points (10.15% → 10.53%), because that noise deliberately flips letter case. The table above therefore reports the model alone.

`models/best.pt` is a copy of E2. Full numbers are in `results/results.json`, and sample corrections are in `results/examples.md`.

## Install

Python 3.10+ is required.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
# GPU (NVIDIA RTX 50xx needs CUDA 12.8 wheels):
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**Tesseract OCR** is a separate program:
* Windows: install it from https://github.com/UB-Mannheim/tesseract/wiki. If it is not on PATH, set `TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe`.
* Ubuntu: `sudo apt install tesseract-ocr`. macOS: `brew install tesseract`.

## Russian model

The same approach also works for Russian. The Russian model is a separate model, trained from scratch.

* **Data.** Training uses 94 works of A. P. Chekhov from lib.ru (66,432 segments). The test set is 3,000 segments from Lermontov's *A Hero of Our Time*, a book never seen in training. The data is built by `scripts/prepare_data_ru.py` into `data_ru/`.
* **Alphabet and noise.** `vocaread/text_ru.py` adds the Cyrillic alphabet to the character vocabulary. `vocaread/noise_ru.py` adds Russian OCR confusions on top of the English noise generator: similar Cyrillic letters (и/н/п, ш/щ, б/6, з/3), Latin look-alikes (о/o, с/c, р/p), lost diacritics (й→и, ё→е), and split letters (ы→ьі, м→пл).
* **Model.** R2 is the same BiGRU + attention architecture as E2. It was trained for 20,000 steps with batch 256 on mixed noise, which took 47 minutes.

| ID | System | Test WER (mixed) | Test CER (mixed) | WER (light) | CER (light) |
|---|---|---|---|---|---|
| R0 | No correction | 47.81% | 11.89% | 22.09% | 4.43% |
| R2 | **BiGRU + attention, Russian (model only)** | **13.30%** | **3.00%** | **5.85%** | **1.20%** |
| R2+G | R2 + output guard (as used in the bot) | 14.22% | 3.18% | 6.76% | 1.30% |

R2 cuts word errors by 72%, from 47.8% to 13.3%. Russian is harder than English because of its rich inflection: one wrong letter in an ending makes the whole word wrong.

`models/best_ru.pt` is a copy of R2. When it is present, the bot loads it and corrects Russian photos and text. Train and evaluate it with:

```bash
python scripts/prepare_data_ru.py
python scripts/train.py --exp R2 --steps 20000
python scripts/evaluate_ru.py
```

The full numbers are in `results/results_ru.json`. Sample corrections are in `results/examples_ru.md`.

## Train and evaluate

```bash
python scripts/prepare_data.py        # build data/ (already included in the repo)
python scripts/run_all.py             # trains E2..E5 and evaluates everything
# or one at a time:
python scripts/train.py --exp E4
python scripts/evaluate.py
```

The scripts use CUDA automatically when it is available. A quick smoke test runs with `python scripts/run_all.py --steps 300`.

## Run the bot

1. Create a bot with [@BotFather](https://t.me/BotFather) and copy the token.
2. Put the token in a `.env` file in the repository root (it is in `.gitignore`, never commit it):
   ```
   TELEGRAM_BOT_TOKEN=123456:ABC...
   ```
   An environment variable with the same name works too and takes priority.
3. Start the bot from the repository root:
   ```bash
   python bot/bot.py
   ```
4. Send the bot a photo of English text. It shows live progress and replies with the corrected text (words changed by the model are **bold underlined**). It then asks which voice to use, every time, and sends an MP3 that Telegram plays on Desktop and Android. Plain text messages are corrected and read aloud too.
   * **Voices** come from edge-tts (Microsoft Edge neural voices). If edge-tts fails, the bot falls back to gTTS. There are 47 English voices and 2 Russian ones, and the list is cached in `cache/voices.json`. The buttons under each result are:
     * **👨 Male** / **👩 Female**: the base US voices (Guy / Jenny), or Dmitry / Svetlana for Russian text.
     * **⭐ My voice**: the user's favourite voice, shown once one is set.
     * **🎙 More voices**: an inline menu under the same message. You pick an accent (🇺🇸 US, 🇬🇧 UK, 🇦🇺 Australia, 🇮🇳 India, 🌍 other English) and then a voice (👨/👩). **⬅️ Back** and **✖️ Close** collapse the menu.
     * **🌐 Translate**: English ↔ Russian, with the direction detected automatically. The translation comes with its own voice buttons, so it can be read aloud in the right language.
     * **📄 Raw OCR** (text before correction), **🐢 Slow** and **🔁 Again**. Slow and Again replay the voice used last.
   * **`/voices`** shows the voice catalogue. The navigation is the same (accent, then voice). Each voice has **▶️** to play a short sample and **⭐ Set** to make it the user's favourite. Samples are generated once and cached in `cache/samples/`, and they are pre-generated in the background when the bot starts.
   * **Russian.** Tesseract reads Russian pages too (the `rus` language data is needed). The bot reads the page as English first and switches to Russian if the result does not look like English. Russian text is corrected by our separate Russian model (`models/best_ru.pt`, see *Russian model* above), then shown with highlights, read aloud and translated.
   * **Translation** uses Google Translate: first its public `gtx` endpoint, then deep-translator's GoogleTranslator, then MyMemory as fallbacks. This is a reused service, not our model.
   * Commands: `/start`, `/voices`, `/help` (photo tips), `/about` (how it works), `/raw` (always show raw OCR), `/clear` (delete all messages in the chat; Telegram lets bots delete only messages from the last 48 hours). User settings, such as favourite voices, survive restarts (`bot_state.pickle`, git-ignored). The command menu and bot description are set automatically on startup.
   * Blurry photos, empty images and non-image files get a friendly hint instead of an error.

The bot only loads the saved models (`models/best.pt`, or `VOCAREAD_MODEL=...`, and `models/best_ru.pt`). It never retrains.

## Repository layout

```
vocaread/      noise generator, text utils, models, baseline, metrics, inference wrapper,
               ocr.py (OCR + correction pipeline), tts.py (text-to-speech)
scripts/       prepare_data.py, train.py, evaluate.py, run_all.py
bot/bot.py     Telegram bot
data/          raw books + generated train/val/test
models/        trained checkpoints (best.pt is used by the bot)
results/       experiment table and logs
```

## Team

| Member | Role | Files |
|---|---|---|
| Makhsetov Nurmukhammed | Data generator | `vocaread/noise.py`, `vocaread/text.py`, `scripts/prepare_data.py`, `data/` |
| Makhsetov Salamat | Model design and training | `vocaread/models.py`, `vocaread/experiments.py`, `scripts/train.py` |
| Inoyatov Sherzod | Training pipeline and metrics | `vocaread/metrics.py`, `vocaread/baseline.py`, `scripts/evaluate.py`, `scripts/run_all.py`, `results/` |
| Sattarov Shohruh | TTS module and translation | `vocaread/tts.py`, `vocaread/translate.py` |
| Temur Kuchkarov | Backend integration | `vocaread/ocr.py`, `vocaread/corrector.py`, `vocaread/postprocess.py` |
| Arzumanyants Vyacheslav | Telegram bot and deployment | `bot/bot.py`, `requirements.txt`, `.gitignore`, `README.md`, `models/best.pt` |

The team worked together on one laptop (the only machine with an NVIDIA GPU). Each member committed their own part from their own GitHub account. AI assistance (Claude) was used for writing code and documentation. Every member reviewed and is able to explain their part.

## References

**Methods and models**

1. Sutskever, I., Vinyals, O., Le, Q. V. (2014). Sequence to Sequence Learning with Neural Networks. Advances in Neural Information Processing Systems (NeurIPS) 27.
2. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., Bengio, Y. (2014). Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation. EMNLP 2014.
3. Schuster, M., Paliwal, K. K. (1997). Bidirectional Recurrent Neural Networks. IEEE Transactions on Signal Processing, 45(11), 2673-2681.
4. Bahdanau, D., Cho, K., Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. ICLR 2015.
5. Luong, M.-T., Pham, H., Manning, C. D. (2015). Effective Approaches to Attention-based Neural Machine Translation. EMNLP 2015.
6. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., Polosukhin, I. (2017). Attention Is All You Need. NeurIPS 2017.
7. Xiong, R. et al. (2020). On Layer Normalization in the Transformer Architecture. ICML 2020.
8. Loshchilov, I., Hutter, F. (2019). Decoupled Weight Decay Regularization (AdamW). ICLR 2019.
9. Loshchilov, I., Hutter, F. (2017). SGDR: Stochastic Gradient Descent with Warm Restarts (cosine schedule). ICLR 2017.
10. Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., Wojna, Z. (2016). Rethinking the Inception Architecture for Computer Vision (label smoothing). CVPR 2016.

**OCR post-correction and evaluation**

11. Nguyen, T. T. H., Jatowt, A., Coustaty, M., Doucet, A. (2021). Survey of Post-OCR Processing Approaches. ACM Computing Surveys, 54(6), Article 124.
12. Rigaud, C., Doucet, A., Coustaty, M., Moreux, J.-P. (2019). ICDAR 2019 Competition on Post-OCR Text Correction. ICDAR 2019.
13. Hämäläinen, M., Hengchen, S. (2019). From the Paft to the Fiiture: a Fully Automatic NMT and Word Embeddings Method for OCR Post-Correction. RANLP 2019.
14. Norvig, P. (2007). How to Write a Spelling Corrector. https://norvig.com/spell-correct.html (basis of our dictionary baseline E1).
15. Levenshtein, V. I. (1966). Binary Codes Capable of Correcting Deletions, Insertions, and Reversals. Soviet Physics Doklady, 10(8), 707-710 (edit distance behind WER/CER).

**Data sources (reused, public domain)**

16. Project Gutenberg. https://www.gutenberg.org (English books, accessed via the NLTK gutenberg corpus).
17. Bird, S., Klein, E., Loper, E. (2009). Natural Language Processing with Python. O'Reilly. NLTK: https://www.nltk.org
18. Moshkov's Library (lib.ru). http://lib.ru (Russian texts: A. P. Chekhov, collected works; M. Yu. Lermontov, A Hero of Our Time).

**Software and services (reused)**

19. Smith, R. (2007). An Overview of the Tesseract OCR Engine. ICDAR 2007, 629-633. Tesseract: https://github.com/tesseract-ocr/tesseract
20. pytesseract: https://github.com/madmaze/pytesseract
21. Paszke, A. et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 2019. https://pytorch.org
22. python-telegram-bot: https://github.com/python-telegram-bot/python-telegram-bot
23. edge-tts (Microsoft Edge neural text-to-speech voices): https://github.com/rany2/edge-tts
24. gTTS (Google Text-to-Speech, fallback): https://github.com/pndurette/gTTS
25. Google Translate: https://translate.google.com ; deep-translator: https://github.com/nidhaltn/deep-translator ; MyMemory: https://mymemory.translated.net
26. Pillow (image preprocessing): https://python-pillow.org
