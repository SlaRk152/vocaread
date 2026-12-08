"""Evaluate the Russian OCR-correction model on the held-out book (Lermontov).

    python scripts/evaluate_ru.py

Compares R0 (no correction), R2 (our model alone) and R2 + rule-based guard (what the bot
uses). Writes results/results_ru.json, results/results_ru.md, results/examples_ru.md and
copies the model to models/best_ru.pt (the file the bot loads for Russian text).
"""
import argparse, json, os, random, shutil, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vocaread.corrector import Corrector
from vocaread.metrics import wer, cer
from vocaread.noise_ru import corrupt, sample_level

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_ru")
    ap.add_argument("--model", default="models/R2.pt")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    test = [tuple(l.rstrip("\n").split("\t")) for l in open(os.path.join(a.data, "test.tsv"), encoding="utf-8")]
    refs = [c for _, c in test]
    r = random.Random(5)
    sets = {"mixed": [n for n, _ in test], "light": [corrupt(c, sample_level("light", r), r) for c in refs]}
    stats = json.load(open(os.path.join(a.data, "stats.json")))
    c = Corrector(a.model, a.device, guard_vocab=os.path.join(a.data, "clean_train.txt"))
    tj = "results/R2_train.json"
    train_info = json.load(open(tj)) if os.path.exists(tj) else {}

    rows, examples = [], {}
    systems = [("R0", "No correction (raw noisy OCR text)", lambda xs: list(xs)),
               ("R2", "BiGRU + attention seq2seq, Russian (model only)", c.correct_lines),
               ("R2+G", "R2 + rule-based guard (as used in the bot)",
                lambda xs: [c.guard(x, y) for x, y in zip(xs, c.correct_lines(xs))])]
    for sid, name, fn in systems:
        t0 = time.time()
        hm = fn(sets["mixed"])
        dt = time.time() - t0
        hl = fn(sets["light"])
        row = {"id": sid, "name": name, "wer": round(wer(refs, hm), 4), "cer": round(cer(refs, hm), 4),
               "wer_light": round(wer(refs, hl), 4), "cer_light": round(cer(refs, hl), 4),
               "infer_ms_per_line": round(1000 * dt / len(refs), 2)}
        rows.append(row)
        examples[sid] = hm[:12]
        print(f"{sid:5s} WER {row['wer']:.4f} CER {row['cer']:.4f} | light WER {row['wer_light']:.4f} | {name}")

    shutil.copy(a.model, "models/best_ru.pt")
    res = {"experiments": rows, "best": "R2",
           "dataset": {"source": "public-domain Russian classics from lib.ru: " + stats.get("train_source", ""),
                       "test": f"held-out book {stats['test_book']} (different author)",
                       "train": stats["train"], "val": stats["val"], "test_size": stats["test"],
                       "noise": "Cyrillic OCR confusions (и/н/п, ш/щ, б/6, з/3, Latin look-alikes, "
                                "ы->ьі, lost й/ё), deletions, specks, merged/split words, case errors; "
                                "light 1-4%, mixed 2-12% per char"},
           "training": {k: train_info.get(k) for k in ("steps", "batch", "optimizer", "hardware", "train_time_s",
                                                       "params", "best_val_cer")}}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/results_ru.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    with open("results/results_ru.md", "w", encoding="utf-8") as f:
        f.write("| ID | System | Test WER (mixed) | Test CER (mixed) | WER (light) | CER (light) |\n")
        f.write("|---|---|---|---|---|---|\n")
        for r_ in rows:
            f.write(f"| {r_['id']} | {r_['name']} | {r_['wer']*100:.2f}% | {r_['cer']*100:.2f}% | "
                    f"{r_['wer_light']*100:.2f}% | {r_['cer_light']*100:.2f}% |\n")
    with open("results/examples_ru.md", "w", encoding="utf-8") as f:
        for i in range(10):
            f.write(f"### Пример {i+1}\n- clean: `{refs[i]}`\n- noisy: `{sets['mixed'][i]}`\n")
            for sid in ("R2", "R2+G"):
                f.write(f"- {sid}: `{examples[sid][i]}`\n")
            f.write("\n")
    print(open("results/results_ru.md", encoding="utf-8").read())
    sys.stdout.flush()
    os._exit(0)          # all outputs are written; skip normal interpreter teardown
