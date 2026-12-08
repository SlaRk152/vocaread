"""Build the Russian VocaRead dataset (same design as prepare_data.py).

Clean source: public-domain Russian classics from lib.ru (data_ru/raw/):
  * training/validation: 94 works of Anton Chekhov (1860-1904)
  * test: a held-out book by a different author, M. Lermontov "A Hero of Our Time"

Outputs (data_ru/): clean_train.txt, val.tsv, test.tsv (noisy<TAB>clean, "mixed" noise),
train_sample.tsv, stats.json. All files are UTF-8.
"""
import argparse, json, os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vocaread.text_ru import segment, librus_paragraphs
from vocaread.noise_ru import corrupt, sample_level

TEST_BOOK = "lermontov_geroi.txt"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data_ru/raw")
    ap.add_argument("--out", default="data_ru")
    ap.add_argument("--val_frac", type=float, default=0.02)
    ap.add_argument("--test_size", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    train, test = [], []
    for fn in sorted(os.listdir(a.raw)):
        if not fn.endswith(".txt"):
            continue
        raw = open(os.path.join(a.raw, fn), encoding="utf-8").read()
        segs = [s for p in librus_paragraphs(raw) for s in segment(p)]
        segs = [s for s in segs if len(s) >= 15]
        (test if fn == TEST_BOOK else train).extend(segs)
    print(f"train+val segments {len(train)}, test-book segments {len(test)}")
    rng.shuffle(train)
    n_val = int(len(train) * a.val_frac)
    val, train = train[:n_val], train[n_val:]
    rng.shuffle(test)
    test = test[:a.test_size]

    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "clean_train.txt"), "w", encoding="utf-8").write("\n".join(train) + "\n")

    def dump(name, lines, seed):
        r = random.Random(seed)
        with open(os.path.join(a.out, name), "w", encoding="utf-8") as f:
            for s in lines:
                f.write(corrupt(s, sample_level("mixed", r), r) + "\t" + s + "\n")

    dump("val.tsv", val, 1)
    dump("test.tsv", test, 2)
    dump("train_sample.tsv", train[:500], 3)
    stats = {"train": len(train), "val": len(val), "test": len(test), "test_book": TEST_BOOK,
             "train_source": "94 works of A. P. Chekhov (lib.ru)"}
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=2)
    print(stats)
