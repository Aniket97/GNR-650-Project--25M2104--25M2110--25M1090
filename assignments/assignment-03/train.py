"""Train one stage of the cascade from scratch with flow matching.

    python train.py --stage base --data data/flowers/final --out runs/flowers/base --max-minutes 600
    python train.py --stage sr   --data data/flowers/final --out runs/flowers/sr   --max-minutes 240
    python train.py ... --resume            # continue from <out>/last.pt

Data = the export of the curation pipeline: train_<S>.npy (uint8 [N,S,S,3]) + train.jsonl (captions).
base: 64x64 images, text conditioning (short or long caption at random, 10% dropped for classifier-free
      guidance), random horizontal flips; the whole image array lives on the GPU.
sr:   random --patch crops of the 256x256 images; the conditioning image is the same crop downsampled x4,
      upsampled back and noise-augmented with a random level that the network is told.
The defaults are the settings of our submitted run (batch 32 on an 8 GB RTX 3050).
Saves <out>/last.pt (model, EMA, optimiser) every --ckpt-every steps and sample grids in <out>/samples/.
"""
import argparse
import json
import math
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.model import BaseModel, Pipeline, Upsampler, count_params, degrade, fm_loss, sample_t
from src.text import BOS, PAD, Tokenizer


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_grid(imgs, path, cols=8):
    n, h, w, _ = imgs.shape
    rows = math.ceil(n / cols)
    grid = np.full((rows * h, cols * w, 3), 255, np.uint8)
    for i, im in enumerate(imgs):
        grid[(i // cols) * h:(i // cols + 1) * h, (i % cols) * w:(i % cols + 1) * w] = im
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(path)


def to_float(x_uint8):  # [B,H,W,3] uint8 -> [B,3,H,W] in [-1, 1]
    return x_uint8.permute(0, 3, 1, 2).float().div(127.5).sub(1)


class Prefetcher:
    """Random crops from a memory-mapped uint8 array, assembled on a background thread."""

    def __init__(self, arr, bs, patch, seed=0):
        self.arr, self.bs, self.patch = arr, bs, patch
        self.q, self.rng = queue.Queue(maxsize=6), np.random.default_rng(seed)
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self):
        n, s, p = len(self.arr), self.arr.shape[1], self.patch
        while True:
            idx = np.sort(self.rng.choice(n, self.bs, replace=False))
            ys, xs = self.rng.integers(0, s - p + 1, self.bs), self.rng.integers(0, s - p + 1, self.bs)
            batch = np.stack([self.arr[i, y:y + p, x:x + p] for i, y, x in zip(idx, ys, xs)])
            self.q.put(torch.from_numpy(batch).pin_memory())

    def next(self, device):
        return self.q.get().to(device, non_blocking=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["base", "sr"], required=True)
    ap.add_argument("--data", required=True, help="final/ directory written by data_pipeline.export")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=400_000)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop (and save) after this wall-clock time")
    ap.add_argument("--bs", type=int, default=32, help="64 does not fit the base stage in 8 GB")
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-4 for base, 2e-4 for sr (what we used)")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.9999)
    ap.add_argument("--cfg-drop", type=float, default=0.1, help="base: probability of an empty caption")
    ap.add_argument("--short-prob", type=float, default=0.6, help="base: probability of the short caption")
    ap.add_argument("--patch", type=int, default=128, help="sr: training crop size")
    ap.add_argument("--max-aug", type=float, default=0.25, help="sr: max noise level on the conditioning image")
    ap.add_argument("--base-config", default="{}", help='JSON overrides, e.g. {"unet": {"ch": 96}}')
    ap.add_argument("--sr-config", default="{}")
    ap.add_argument("--min-count", type=int, default=2, help="base: min word count for the vocabulary")
    ap.add_argument("--sample-every", type=int, default=5000)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.lr is None:
        a.lr = 1e-4 if a.stage == "base" else 2e-4

    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    out, data = Path(a.out), Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    ck_path = out / "last.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False) if a.resume and ck_path.exists() else None

    recs = read_jsonl(data / "train.jsonl")
    test_recs = read_jsonl(data / "test.jsonl") if (data / "test.jsonl").exists() else recs
    sample_prompts = [r["captions"][0] for r in test_recs[:16]]

    if a.stage == "base":
        tok = Tokenizer.from_state(ck["tokenizer"]) if ck else Tokenizer.build(
            [c for r in recs for c in r["captions"]], min_count=a.min_count)
        model = BaseModel(len(tok.itos), tok.max_len, **json.loads(a.base_config)) if not ck else \
            BaseModel(**ck["config"])
        print(f"vocab {len(tok.itos)} | unk rate on held-out prompts {tok.unk_rate(sample_prompts):.3f}")
        images = torch.from_numpy(np.load(data / f"train_{model.config['unet']['res']}.npy")).to(dev)
        caps = torch.stack([tok([r["captions"][0] for r in recs]), tok([r["captions"][1] for r in recs])], 1).to(dev)
        assert len(images) == len(caps)
        null = torch.full((tok.max_len,), PAD, dtype=torch.long, device=dev)
        null[0] = BOS
    else:
        tok = None
        model = Upsampler(**json.loads(a.sr_config)) if not ck else Upsampler(**ck["config"])
        arr = np.load(data / f"train_{model.config['unet']['res']}.npy", mmap_mode="r")
        feeder = Prefetcher(arr, a.bs, a.patch, a.seed)
        test_low = np.load(data / "test_64.npy", mmap_mode="r")[:8] if (data / "test_64.npy").exists() else None
    model.to(dev)
    print(f"{a.stage}: {count_params(model) / 1e6:.2f}M trainable parameters on {dev}", flush=True)

    ema = type(model)(**model.config).to(dev).eval().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=a.wd)
    step = 0
    if ck:
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed at step {step}")

    def save():
        state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                 "config": model.config, "stage": a.stage, "args": vars(a),
                 "tokenizer": tok.state() if tok else None}
        torch.save(state, str(ck_path) + ".tmp")
        os.replace(str(ck_path) + ".tmp", ck_path)

    def samples():
        if a.stage == "base":
            p = Pipeline(tok, ema, None, dev, torch.bfloat16 if dev.type == "cuda" else torch.float32)
            imgs = np.concatenate([p.generate(sample_prompts, seed=0, cfg=c, out_size=64) for c in (1.0, 4.0)])
            save_grid(imgs, out / "samples" / f"{step:07d}.png")
            (out / "samples" / "prompts.txt").write_text("\n".join(sample_prompts) + "\n")
        elif test_low is not None:
            from src.model import euler, upsample_cond
            low = to_float(torch.from_numpy(np.array(test_low)).to(dev))
            R = model.config["unet"]["res"]
            lev = torch.full((len(low),), 0.1, device=dev)
            torch.manual_seed(0)
            cond = upsample_cond(low, R, lev)
            with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                x = euler(lambda x, t: ema(x, t, cond, lev).float(), torch.randn(len(low), 3, R, R, device=dev), 12)
            bic = F.interpolate(low, size=(R, R), mode="bicubic")
            imgs = torch.cat([bic, x]).clamp(-1, 1).add(1).mul(127.5).round().byte().permute(0, 2, 3, 1)
            save_grid(imgs.cpu().numpy(), out / "samples" / f"{step:07d}.png")

    t0, last_log = time.time(), time.time()
    model.train()
    while step < a.steps:
        if a.stage == "base":
            idx = torch.randint(0, len(images), (a.bs,), device=dev)
            x0 = to_float(images[idx])
            flip = torch.rand(a.bs, device=dev) < 0.5
            x0 = torch.where(flip[:, None, None, None], x0.flip(3), x0)
            which = (torch.rand(a.bs, device=dev) >= a.short_prob).long()
            ids = caps[idx, which]
            drop = torch.rand(a.bs, device=dev) < a.cfg_drop
            ids = torch.where(drop[:, None], null[None], ids)
            with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                cond = model.encode(ids)
                loss = fm_loss(lambda x, t: model(x, t, cond), x0, sample_t(a.bs, dev))
        else:
            x0 = to_float(feeder.next(dev))
            flip = torch.rand(a.bs, device=dev) < 0.5
            x0 = torch.where(flip[:, None, None, None], x0.flip(3), x0)
            lev = torch.rand(a.bs, device=dev) * a.max_aug
            res = model.config["unet"]["res"]
            low_res = a.patch * 64 // res
            cond_img = degrade(x0, low_res, lev)
            with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                loss = fm_loss(lambda x, t: model(x, t, cond_img, lev), x0, sample_t(a.bs, dev))

        lr = a.lr * min(1.0, (step + 1) / a.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        d = min(a.ema, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)

        if step % a.log_every == 0:
            el = time.time() - t0
            rate = a.log_every / (time.time() - last_log)
            last_log = time.time()
            print(f"step {step}  loss {loss.item():.4f}  gnorm {gnorm:.2f}  lr {lr:.2e}  {rate:.2f} it/s  "
                  f"{el / 60:.1f} min", flush=True)
        timeout = a.max_minutes and (time.time() - t0) / 60 >= a.max_minutes
        if step % a.ckpt_every == 0 or timeout or step == a.steps:
            save()
        if step % a.sample_every == 0 or timeout or step == a.steps:
            model.eval()
            samples()
            model.train()
        if timeout:
            print(f"wall-clock limit reached at step {step}")
            break
    save()
    print("done")


if __name__ == "__main__":
    main()
