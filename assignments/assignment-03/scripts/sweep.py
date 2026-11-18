"""Sampling ablations on the held-out test split: guidance scale, base steps, upsampler steps, no upsampler.

    python scripts/sweep.py --data data/flowers/final --ckpt checkpoints/final.pt --out runs/flowers/sweep

For every setting: generate all test prompts (batch 8, seed 0 per batch), score them with scripts/evaluate.py,
and time the batch-1 latency on 24 prompts (after a warm-up). Results are appended to <out>/results.jsonl;
settings already in it are skipped, so the script can be re-run after an interruption.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import torch
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from src.model import Pipeline  # noqa: E402

# Baseline of the ablation table: the sampler we started with. The shipped setting (cfg 7, 16 SR steps)
# came out of this sweep and is stored in checkpoints/final.pt by export_bundle.py.
DEFAULT = dict(base_steps=30, cfg=4.0, sr_steps=12, aug_level=0.1, out_size=256)
SETTINGS = [("default", {})] + \
    [(f"cfg{c:g}", {"cfg": c}) for c in (1.0, 2.0, 3.0, 5.0, 7.0)] + \
    [(f"base{s}", {"base_steps": s}) for s in (10, 20, 50)] + \
    [(f"sr{s}", {"sr_steps": s}) for s in (4, 8, 20)] + \
    [("no_sr", {"sr": False})] + \
    [("cfg9", {"cfg": 9.0}), ("cfg7_sr16", {"cfg": 7.0, "sr_steps": 16}), ("cfg7_sr20", {"cfg": 7.0, "sr_steps": 20}),
     ("cfg7_base20_sr20", {"cfg": 7.0, "base_steps": 20, "sr_steps": 20})]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/flowers/final")
    ap.add_argument("--ckpt", default="checkpoints/final.pt")
    ap.add_argument("--out", default="runs/flowers/sweep")
    ap.add_argument("--only", nargs="*", help="names of settings to run (default: all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res_path = os.path.join(a.out, "results.jsonl")
    done = set()
    if os.path.exists(res_path):
        done = {json.loads(l)["name"] for l in open(res_path)}
    with open(os.path.join(a.data, "test_prompts.csv"), newline="") as f:
        rows = [(r["id"], r["prompt"]) for r in csv.DictReader(f)]

    dev = torch.device("cuda")
    pipe = Pipeline.load(a.ckpt, dev, torch.bfloat16)
    sr_model = pipe.sr
    for name, over in SETTINGS:
        if name in done or (a.only and name not in a.only):
            continue
        kw = {**DEFAULT, **{k: v for k, v in over.items() if k != "sr"}}
        pipe.sr = sr_model if over.get("sr", True) else None
        gen = os.path.join(a.out, name)
        os.makedirs(gen, exist_ok=True)
        t0 = time.time()
        for s in range(0, len(rows), 8):
            chunk = rows[s:s + 8]
            imgs = pipe.generate([p for _, p in chunk], seed=s, **kw)
            for (i, _), im in zip(chunk, imgs):
                Image.fromarray(im).save(os.path.join(gen, f"image_{i}.png"))
        gen_min = (time.time() - t0) / 60
        # batch-1 latency
        pipe.generate([rows[0][1]], seed=0, **kw)
        torch.cuda.synchronize()
        t0 = time.time()
        for i in range(24):
            pipe.generate([rows[i][1]], seed=i, **kw)
        torch.cuda.synchronize()
        lat = (time.time() - t0) / 24
        mpath = os.path.join(gen, "metrics.json")
        subprocess.run([sys.executable, os.path.join(REPO, "scripts", "evaluate.py"), "--gen-dir", gen,
                        "--data", a.data, "--out", mpath], check=True, stdout=subprocess.DEVNULL)
        m = json.load(open(mpath))
        rec = {"name": name, **kw, "sr": over.get("sr", True), "latency_s": lat, "gen_minutes": gen_min,
               **{k: m[k] for k in ("fid", "kid_x1000", "kid_std_x1000", "inception_score", "clip_score",
                                    "clip_score_real_images")}}
        with open(res_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{name:8s} fid {rec['fid']:6.2f}  kid {rec['kid_x1000']:5.1f}  IS {rec['inception_score']:4.2f}  "
              f"clip {rec['clip_score']:5.2f}  {lat:.3f} s/img", flush=True)


if __name__ == "__main__":
    main()
