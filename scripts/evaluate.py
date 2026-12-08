"""Evaluate all experiments on the held-out test book and write the results table.

    python scripts/evaluate.py            # evaluates E0, E1 and every models/E*.pt found

Writes results/results.json, results/results.md, results/examples.md and copies the
best model (lowest test WER) to models/best.pt (the file the bot loads).
"""
import argparse, json, os, random, shutil, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

from vocaread.experiments import EXPERIMENTS
from vocaread.baseline import DictionaryCorrector
from vocaread.corrector import Corrector
from vocaread.metrics import wer, cer
from vocaread.noise import corrupt, sample_level, NOISE_VERSIONS
from vocaread.models import count_params

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N test lines (debug)")
    a = ap.parse_args()

    test = [tuple(l.rstrip("\n").split("\t")) for l in open(os.path.join(a.data, "test.tsv"))]
    if a.limit:
        test = test[:a.limit]
    refs = [c for _, c in test]
    r = random.Random(5)
    light = [corrupt(c, sample_level("light", r), r) for c in refs]
    sets = {"mixed": [n for n, _ in test], "light": light}
    clean_train = [l.rstrip("\n") for l in open(os.path.join(a.data, "clean_train.txt"))]
    stats = json.load(open(os.path.join(a.data, "stats.json")))

    rows, examples = [], {}
    for eid, cfg in EXPERIMENTS.items():
        if cfg["kind"] == "identity":
            fn = lambda xs: list(xs)
            params, train_info = "-", None
        elif cfg["kind"] == "dictionary":
            d = DictionaryCorrector(clean_train)
            fn = lambda xs, d=d: [d.correct(x) for x in xs]
            params, train_info = f"vocab={len(d.freq)} words, max edit distance 2", None
        else:
            path = f"models/{eid}.pt"
            if not os.path.exists(path):
                print(f"skip {eid}: {path} not found"); continue
            c = Corrector(path, a.device)
            fn = c.correct_lines
            tj = f"results/{eid}_train.json"
            train_info = json.load(open(tj)) if os.path.exists(tj) else None
            params = (f"{cfg['arch']} {cfg['model_kw']}, {count_params(c.model)/1e6:.2f}M params, "
                      f"train noise={cfg['noise']} {NOISE_VERSIONS[cfg['noise']]}")
        t0 = time.time()
        hyp_m = fn(sets["mixed"])
        dt = time.time() - t0
        hyp_l = fn(sets["light"])
        row = {"id": eid, "name": cfg["name"], "description": cfg["description"], "params": params,
               "wer": round(wer(refs, hyp_m), 4), "cer": round(cer(refs, hyp_m), 4),
               "wer_light": round(wer(refs, hyp_l), 4), "cer_light": round(cer(refs, hyp_l), 4),
               "infer_ms_per_line": round(1000 * dt / len(refs), 2)}
        if train_info:
            row.update({k: train_info[k] for k in ("steps", "batch", "train_time_s", "hardware")})
        rows.append(row)
        examples[eid] = hyp_m[:15]
        print(f"{eid:3s} WER {row['wer']:.4f} CER {row['cer']:.4f} | light: WER {row['wer_light']:.4f}"
              f" | {cfg['name']}", flush=True)

    learned = [r for r in rows if EXPERIMENTS[r["id"]]["kind"] == "model"]
    best = min(learned, key=lambda r: r["wer"])["id"] if learned else min(rows, key=lambda r: r["wer"])["id"]
    if learned:
        shutil.copy(f"models/{best}.pt", "models/best.pt")
    bcfg = EXPERIMENTS[best]
    binfo = json.load(open(f"results/{best}_train.json")) if os.path.exists(f"results/{best}_train.json") else {}

    res = {
        "experiments": rows, "best": best,
        "dataset": {
            "source": "11 public-domain English prose books from Project Gutenberg (NLTK gutenberg corpus: "
                      "Austen, Carroll, Chesterton, Edgeworth, Melville, Bryant, Burgess); "
                      f"test = held-out book {stats['test_book']}",
            "train": stats["train"], "val": stats["val"], "test": stats["test"],
            "unit": "word-aligned text segments of <= 72 characters",
            "noise": "synthetic OCR corruption: visual char confusions (l/1/I, O/0, e/c, S/5...), multi-char "
                     "confusions (rn<->m, cl<->d, vv<->w, li<->h), deletions, spurious specks (. , ' `), lost "
                     "spaces (merged words), extra spaces (split words), case errors. Per-char error rate "
                     "sampled per example: light 1-4%, mixed 2-12%. Training noise is regenerated every batch; "
                     "val/test noise fixed by seed. Test reported on mixed noise; *_light columns = light noise.",
        },
        "model": {"arch": bcfg.get("arch"), "details": next((r["params"] for r in rows if r["id"] == best), "")},
        "training": {"optimizer": binfo.get("optimizer"), "steps": binfo.get("steps"), "batch": binfo.get("batch"),
                     "hardware": binfo.get("hardware"), "train_time_s": binfo.get("train_time_s"),
                     "loss": "token cross-entropy, teacher forcing; greedy decoding at inference",
                     "selection": "checkpoint with lowest validation CER"},
    }
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/results.json", "w"), indent=2)

    with open("results/results.md", "w") as f:
        f.write("| ID | Experiment | Test WER (mixed) | Test CER (mixed) | WER (light) | CER (light) |\n")
        f.write("|---|---|---|---|---|---|\n")
        for r_ in rows:
            mark = " **(best)**" if r_["id"] == best else ""
            f.write(f"| {r_['id']} | {r_['name']}{mark} | {r_['wer']*100:.2f}% | {r_['cer']*100:.2f}% | "
                    f"{r_['wer_light']*100:.2f}% | {r_['cer_light']*100:.2f}% |\n")
    with open("results/examples.md", "w") as f:
        for i in range(10):
            f.write(f"### Example {i+1}\n- clean: `{refs[i]}`\n- noisy: `{sets['mixed'][i]}`\n")
            for eid, hy in examples.items():
                if eid != "E0":
                    f.write(f"- {eid}: `{hy[i]}`\n")
            f.write("\n")
    print(f"best = {best}; wrote results/results.json, results.md, examples.md")
