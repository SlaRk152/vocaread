"""Train one correction model from scratch.

    python scripts/train.py --exp E4                # uses CUDA automatically if available
    python scripts/train.py --exp E4 --steps 300    # quick smoke test

Noisy inputs are generated on the fly from clean_train.txt (fresh corruption every
batch). Best checkpoint by validation CER is saved to models/<exp>.pt.
"""
import argparse, json, math, os, random, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import torch.nn.functional as F

from vocaread.experiments import EXPERIMENTS, EXPERIMENTS_RU
from vocaread.models import build_model, count_params
from vocaread import noise, noise_ru, text, text_ru
from vocaread.noise import sample_level
from vocaread.text import PAD

# language-specific text/noise modules (English by default; Russian for EXPERIMENTS_RU)
T, N = text, noise
from vocaread.metrics import wer, cer
from vocaread.corrector import pick_device, pad_batch


def make_batch(clean, bs, version, rng, device):
    tgt = rng.sample(clean, bs)
    src = [N.corrupt(s, sample_level(version, rng), rng) for s in tgt]
    x = pad_batch([T.encode(s) for s in src], device)
    y = pad_batch([T.encode(s, add_bos_eos=True) for s in tgt], device)
    return x, y[:, :-1], y[:, 1:]


def evaluate(model, pairs, device, bs=256):
    model.eval()
    hyps = []
    with torch.no_grad():
        for i in range(0, len(pairs), bs):
            src = pad_batch([T.encode(n) for n, _ in pairs[i:i + bs]], device)
            hyps += [T.decode(x) for x in model.greedy(src).tolist()]
    model.train()
    refs = [c for _, c in pairs]
    return wer(refs, hyps), cer(refs, hyps)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--data", default=None, help="default: data/ (English) or data_ru/ (Russian)")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--val_n", type=int, default=1000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = dict(EXPERIMENTS.get(a.exp) or EXPERIMENTS_RU[a.exp])
    if cfg.get("lang") == "ru":
        T, N = text_ru, noise_ru
    a.data = a.data or ("data_ru" if cfg.get("lang") == "ru" else "data")
    assert cfg["kind"] == "model", f"{a.exp} is not a trainable experiment"
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = pick_device(a.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    clean = [l.rstrip("\n") for l in open(os.path.join(a.data, "clean_train.txt"), encoding="utf-8") if l.strip()]
    val = [tuple(l.rstrip("\n").split("\t")) for l in open(os.path.join(a.data, "val.tsv"), encoding="utf-8")][:a.val_n]

    model = build_model(cfg["arch"], **cfg["model_kw"]).to(device)
    n_params = count_params(model)
    print(f"{a.exp}: {cfg['name']} | {n_params/1e6:.2f}M params | device={device}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.98), weight_decay=0.01)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    use_amp = device.type == "cuda"

    os.makedirs("models", exist_ok=True); os.makedirs("results", exist_ok=True)
    ckpt_path = f"models/{a.exp}.pt"
    best, log, t0 = 1e9, [], time.time()
    for step in range(1, a.steps + 1):
        x, yin, yout = make_batch(clean, a.batch, cfg["noise"], rng, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x, yin)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yout.reshape(-1),
                                   ignore_index=PAD, label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 100 == 0:
            print(f"step {step:6d} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{time.time()-t0:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            vw, vc = evaluate(model, val, device)
            log.append({"step": step, "loss": round(loss.item(), 4), "val_wer": vw, "val_cer": vc,
                        "time_s": round(time.time() - t0)})
            print(f"  [val] step {step} WER {vw:.4f} CER {vc:.4f}", flush=True)
            if vc < best:
                best = vc
                torch.save({"config": {**cfg, "exp": a.exp}, "model": model.state_dict(),
                            "step": step, "val_wer": vw, "val_cer": vc}, ckpt_path)
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    json.dump({"exp": a.exp, "params": n_params, "steps": a.steps, "batch": a.batch,
               "optimizer": f"AdamW lr={cfg['lr']} warmup={warm} cosine, wd=0.01, label_smoothing=0.05",
               "hardware": hw, "train_time_s": round(time.time() - t0), "best_val_cer": best,
               "log": log}, open(f"results/{a.exp}_train.json", "w"), indent=2)
    print(f"saved {ckpt_path} (best val CER {best:.4f})")
