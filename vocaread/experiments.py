"""Experiment registry. E0/E1 are non-learned baselines (see scripts/evaluate.py).
EXPERIMENTS_RU (bottom) holds the Russian model (scripts/evaluate_ru.py)."""

EXPERIMENTS = {
    "E0": {"name": "No correction (raw noisy OCR text)", "kind": "identity",
           "description": "Noisy input passed through unchanged; lower bound on usefulness."},
    "E1": {"name": "Dictionary spell-checker baseline", "kind": "dictionary",
           "description": "Norvig-style edit-distance (<=2) correction against the training-text vocabulary."},
    "E2": {"name": "BiGRU + attention seq2seq", "kind": "model", "arch": "gru", "noise": "mixed",
           "description": "Char-level 2-layer BiGRU encoder, 2-layer GRU decoder, Luong attention.",
           "model_kw": {"emb": 128, "hid": 256, "layers": 2, "dropout": 0.1}, "lr": 1e-3},
    "E3": {"name": "Transformer, light-noise data", "kind": "model", "arch": "transformer", "noise": "light",
           "description": "Small char-level Transformer trained only on light noise (1-4% char errors).",
           "model_kw": {"d_model": 256, "nhead": 4, "num_enc": 3, "num_dec": 3, "ff": 1024, "dropout": 0.1},
           "lr": 5e-4},
    "E4": {"name": "Transformer, mixed-noise data", "kind": "model", "arch": "transformer", "noise": "mixed",
           "description": "Same Transformer trained on mixed noise (2-12% char errors).",
           "model_kw": {"d_model": 256, "nhead": 4, "num_enc": 3, "num_dec": 3, "ff": 1024, "dropout": 0.1},
           "lr": 5e-4},
    "E5": {"name": "Larger Transformer, mixed-noise data", "kind": "model", "arch": "transformer", "noise": "mixed",
           "description": "Wider/deeper Transformer (d=384, 4+4 layers) on mixed noise.",
           "model_kw": {"d_model": 384, "nhead": 6, "num_enc": 4, "num_dec": 4, "ff": 1536, "dropout": 0.1},
           "lr": 4e-4},
}

# Russian OCR correction: the best English architecture (E2) retrained on Russian data
# (Chekhov for training, Lermontov held out for test). vocab = text_ru.VOCAB_SIZE.
from .text_ru import VOCAB_SIZE as _RU_VOCAB

EXPERIMENTS_RU = {
    "R0": {"name": "No correction (raw noisy OCR text)", "kind": "identity", "lang": "ru",
           "description": "Noisy Russian input passed through unchanged."},
    "R2": {"name": "BiGRU + attention seq2seq, Russian", "kind": "model", "arch": "gru", "noise": "mixed",
           "lang": "ru",
           "description": "Same architecture as E2, Cyrillic vocabulary, trained on Russian OCR noise.",
           "model_kw": {"emb": 128, "hid": 256, "layers": 2, "dropout": 0.1, "vocab": _RU_VOCAB},
           "lr": 1e-3},
}
