"""Run the full pipeline: data -> train E2..E5 -> evaluate (writes results/ and models/best.pt).

    python scripts/run_all.py                 # full run (GPU recommended)
    python scripts/run_all.py --steps 300     # quick smoke test
    python scripts/run_all.py --only E4 E5    # train a subset, then evaluate
"""
import argparse, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=12000)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--only", nargs="*", default=["E2", "E3", "E4", "E5"])
a = ap.parse_args()
py = sys.executable


def run(*args, done=None):
    print(">>", " ".join(args), flush=True)
    rc = subprocess.run([py, *args]).returncode
    # Windows + cuDNN GRU: the process can crash at interpreter shutdown (0xC0000409) after
    # all outputs were written. Accept that case if the expected output file is fresh.
    if rc != 0 and not (rc & 0xFFFFFFFF == 0xC0000409 and done and os.path.exists(done)
                        and os.path.getmtime(done) > t_start):
        raise subprocess.CalledProcessError(rc, [py, *args])


if not os.path.exists("data/clean_train.txt"):
    run("scripts/prepare_data.py")
import time
for e in a.only:
    t_start = time.time()
    run("scripts/train.py", "--exp", e, "--steps", str(a.steps), "--batch", str(a.batch),
        done=f"results/{e}_train.json")
t_start = time.time()
run("scripts/evaluate.py", done="results/results.md")
print(open("results/results.md", encoding="utf-8").read())
