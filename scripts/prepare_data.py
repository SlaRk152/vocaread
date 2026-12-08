"""Build the VocaRead dataset from clean public-domain books.

Clean source: 11 prose books from Project Gutenberg (NLTK `gutenberg` corpus) in data/raw/.
Split by BOOK for the test set (held-out book never seen in training) and
randomly for validation.

Outputs (data/):
  clean_train.txt               clean segments; noisy inputs are generated on the fly
                                during training, so every epoch sees new corruptions
  val.tsv / test.tsv            fixed noisy<TAB>clean pairs ("mixed" noise, fixed seed)
  train_sample.tsv              500 example pairs for the report
  stats.json
"""
import argparse, json, os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vocaread.text import segment, gutenberg_paragraphs
from vocaread.noise import corrupt, sample_level

TEST_BOOK = "chesterton-thursday.txt"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data")
    ap.add_argument("--val_frac", type=float, default=0.03)
    ap.add_argument("--test_size", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    train, test = [], []
    for fn in sorted(os.listdir(a.raw)):
        if not fn.endswith(".txt"):
            continue
        raw = open(os.path.join(a.raw, fn), encoding="latin-1").read()
        segs = [s for p in gutenberg_paragraphs(raw) for s in segment(p)]
        segs = [s for s in segs if len(s) >= 15]
        (test if fn == TEST_BOOK else train).extend(segs)
        print(f"{fn:32s} {len(segs):7d} segments")
    rng.shuffle(train)
    n_val = int(len(train) * a.val_frac)
    val, train = train[:n_val], train[n_val:]
    rng.shuffle(test)
    test = test[:a.test_size]

    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "clean_train.txt"), "w").write("\n".join(train) + "\n")

    def dump(name, lines, seed):
        r = random.Random(seed)
        with open(os.path.join(a.out, name), "w") as f:
            for s in lines:
                f.write(corrupt(s, sample_level("mixed", r), r) + "\t" + s + "\n")

    dump("val.tsv", val, 1)
    dump("test.tsv", test, 2)
    dump("train_sample.tsv", train[:500], 3)
    stats = {"train": len(train), "val": len(val), "test": len(test), "test_book": TEST_BOOK}
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=2)
    print(stats)
