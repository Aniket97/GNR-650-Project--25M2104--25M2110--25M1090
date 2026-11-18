"""Qualitative figures for the results section (written to report/figures/).

    python scripts/results_figures.py [--sweep runs/flowers/sweep]

real_vs_gen.jpg  held-out captions (random, seed 0): real test image above, generated image below
prompts.jpg      hand-written prompts that are not in the dataset (colour, count, composition, background)
cfg_steps.jpg    one prompt and seed across guidance scales and base-step counts
stages.jpg       64x64 base output, its bicubic x4 upsampling, and the upsampler output
sweep.pdf        CLIP score vs FID over guidance scales, if <sweep>/results.jsonl exists
"""
import argparse
import csv
import json
import os
import random
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from src.model import Pipeline  # noqa: E402

PROMPTS = [
    "a single red rose on a black background",
    "a field of sunflowers under a blue sky",
    "a white water lily floating on a dark pond",
    "a bouquet of pink tulips in a glass vase",
    "a bee on a purple lavender flower",
    "blue hydrangea flowers with green leaves",
    "a yellow daffodil in the snow",
    "an orange poppy in a green meadow",
    "cherry blossoms on a branch against the sky",
    "a white daisy with a yellow center",
    "a purple orchid with white spots",
    "two pink cosmos flowers in the sun",
]


def grid(ax_rows, imgs, titles=None, fs=5.5, wrap=26):
    for k, ax in enumerate(ax_rows):
        ax.imshow(imgs[k])
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if titles:
            t = titles[k]
            words, lines, cur = t.split(), [], ""
            for w in words:
                if len(cur) + len(w) + 1 > wrap:
                    lines.append(cur)
                    cur = w
                else:
                    cur = (cur + " " + w).strip()
            lines.append(cur)
            ax.set_title("\n".join(lines[:3]), fontsize=fs, pad=1.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data/flowers/final"))
    ap.add_argument("--ckpt", default=os.path.join(REPO, "checkpoints/final.pt"))
    ap.add_argument("--sweep", default=os.path.join(REPO, "runs/flowers/sweep"))
    ap.add_argument("--out", default=os.path.join(REPO, "report/figures"))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    want = lambda n: not a.only or n in a.only  # noqa: E731
    pipe = Pipeline.load(a.ckpt, torch.device("cuda"), torch.bfloat16)
    dflt = {**dict(base_steps=30, cfg=7.0, sr_steps=16, aug_level=0.1), **pipe.defaults}  # the shipped sampler

    if want("real_vs_gen"):
        with open(os.path.join(a.data, "test_prompts.csv"), newline="") as f:
            rows = [(int(r["id"]), r["prompt"]) for r in csv.DictReader(f)]
        real = np.load(os.path.join(a.data, "test_256.npy"), mmap_mode="r")
        pick = random.Random(0).sample(range(len(rows)), 6)
        gen = pipe.generate([rows[i][1] for i in pick], seed=1, **dflt)
        fig, ax = plt.subplots(2, 6, figsize=(6 * 1.15, 2 * 1.32))
        grid(ax[0], [real[i] for i in pick], [rows[i][1] for i in pick])
        grid(ax[1], gen)
        ax[0, 0].set_ylabel("real", fontsize=7), ax[1, 0].set_ylabel("generated", fontsize=7)
        plt.subplots_adjust(wspace=0.04, hspace=0.04, left=0.04, right=0.995, top=0.86, bottom=0.01)
        fig.savefig(os.path.join(a.out, "real_vs_gen.jpg"), dpi=300, pil_kwargs={"quality": 90})
        plt.close(fig)

    if want("prompts"):
        gen = np.concatenate([pipe.generate(PROMPTS[s:s + 6], seed=s, **dflt) for s in (0, 6)])
        fig, ax = plt.subplots(2, 6, figsize=(6 * 1.15, 2 * 1.4))
        grid(ax[0], gen[:6], PROMPTS[:6]), grid(ax[1], gen[6:], PROMPTS[6:])
        plt.subplots_adjust(wspace=0.04, hspace=0.3, left=0.005, right=0.995, top=0.9, bottom=0.01)
        fig.savefig(os.path.join(a.out, "prompts.jpg"), dpi=300, pil_kwargs={"quality": 90})
        plt.close(fig)

    if want("cfg_steps"):
        p = "a pink lotus flower with a yellow center on a pond"
        cfgs, steps = [1, 2, 4, 7], [5, 10, 30, 50]
        r1 = np.concatenate([pipe.generate([p], seed=3, **{**dflt, "cfg": c}) for c in cfgs])
        r2 = np.concatenate([pipe.generate([p], seed=3, **{**dflt, "base_steps": s}) for s in steps])
        fig, ax = plt.subplots(2, 4, figsize=(4 * 1.2, 2 * 1.32))
        grid(ax[0], r1, [f"$w$={c}" for c in cfgs], fs=7), grid(ax[1], r2, [f"{s} steps" for s in steps], fs=7)
        plt.subplots_adjust(wspace=0.04, hspace=0.18, left=0.005, right=0.995, top=0.93, bottom=0.01)
        fig.savefig(os.path.join(a.out, "cfg_steps.jpg"), dpi=300, pil_kwargs={"quality": 90})
        plt.close(fig)

    if want("stages"):
        ps = ["a red tulip with green leaves", "a cluster of small white flowers", "a yellow sunflower close-up"]
        sr = pipe.sr
        pipe.sr = None
        low = pipe.generate(ps, seed=5, **{**dflt, "out_size": 64})
        pipe.sr = sr
        full = pipe.generate(ps, seed=5, **dflt)  # same seed -> same base sample
        bic = F.interpolate(torch.from_numpy(low).permute(0, 3, 1, 2).float(), size=256, mode="bicubic")
        bic = bic.clamp(0, 255).round().byte().permute(0, 2, 3, 1).numpy()
        low_n = np.repeat(np.repeat(low, 4, 1), 4, 2)
        imgs, titles = [], []
        for k in range(len(ps)):
            imgs += [low_n[k], bic[k], full[k]]
            titles += ["base $64^2$", "bicubic $256^2$", "upsampler $256^2$"]
        fig, ax = plt.subplots(1, 9, figsize=(9 * 1.0, 1.15))
        grid(ax, imgs, titles, fs=5.5)
        plt.subplots_adjust(wspace=0.04, left=0.003, right=0.997, top=0.86, bottom=0.01)
        fig.savefig(os.path.join(a.out, "stages.jpg"), dpi=300, pil_kwargs={"quality": 92})
        plt.close(fig)

    res = os.path.join(a.sweep, "results.jsonl")
    if want("sweep") and os.path.exists(res):
        R = {r["name"]: r for r in map(json.loads, open(res))}
        pts = sorted([r for r in R.values() if r["name"] == "default" or re.fullmatch(r"cfg\d+", r["name"])],
                     key=lambda r: r["cfg"])
        if len(pts) >= 2:
            fig, ax = plt.subplots(figsize=(3.3, 2.2))
            ax.plot([r["fid"] for r in pts], [r["clip_score"] for r in pts], "o-", color="#3a6ea5", ms=4)
            for r in pts:
                ax.annotate(f"$w$={r['cfg']:g}", (r["fid"], r["clip_score"]), fontsize=7,
                            xytext=(4, -3), textcoords="offset points")
            ref = pts[0]["clip_score_real_images"]
            ax.axhline(ref, color="0.5", ls="--", lw=0.8)
            ax.text(ax.get_xlim()[1], ref, "real images", fontsize=6.5, ha="right", va="bottom", color="0.4")
            ax.set_xlabel("FID (lower is better)", fontsize=8)
            ax.set_ylabel("CLIP score", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25, lw=0.5)
            fig.tight_layout(pad=0.3)
            fig.savefig(os.path.join(a.out, "sweep.pdf"))
            plt.close(fig)


if __name__ == "__main__":
    main()
