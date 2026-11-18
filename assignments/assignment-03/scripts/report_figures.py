"""Figures for the data-curation section of the report (written to report/figures/).

    python scripts/report_figures.py --domain flowers

filter_examples.jpg  random images per CLIP-stage outcome (kept / off-domain / low aesthetic / near-duplicate)
caption_examples.jpg random final images; their captions are printed for report/sec/3_data.tex
Samples are drawn with a fixed seed, not hand-picked.
"""
import argparse
import json
import os
import random
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from data_pipeline.common import domain_dir, read_jsonl  # noqa: E402


def square(path, size=256):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="flowers")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(REPO, "report", "figures"))
    a = ap.parse_args()
    base = domain_dir(a.domain)
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)

    scores = read_jsonl(base / "clip" / "scores.jsonl")
    rows = [("kept", "kept"), ("off_domain", "off-domain"), ("low_aesthetic", "low aesthetic"),
            ("near_duplicate", "near-duplicate")]
    fig, axes = plt.subplots(len(rows), a.cols, figsize=(a.cols * 1.15, len(rows) * 1.32))
    for r, (reason, label) in enumerate(rows):
        pool = [s for s in scores if s["reason"] == reason]
        for c, s in enumerate(rng.sample(pool, a.cols)):
            ax = axes[r, c]
            ax.imshow(square(base / s["path"]))
            ax.set_xticks([]), ax.set_yticks([])
            if reason == "off_domain":
                note = s["top_negative"].replace("a photo of ", "").replace("a close-up photo of ", "")
                note = note.replace("a ", "", 1) if note.startswith("a ") else note
            elif reason == "low_aesthetic":
                note = f"aesthetic {s['aesthetic']:.1f}"
            else:
                note = f"p={s['p_domain']:.2f}, a={s['aesthetic']:.1f}"
            ax.set_title(note[:24], fontsize=5.2, pad=1.5)
            if c == 0:
                ax.set_ylabel(label, fontsize=7)
    plt.subplots_adjust(wspace=0.04, hspace=0.32, left=0.05, right=0.995, top=0.97, bottom=0.01)
    fig.savefig(os.path.join(a.out, "filter_examples.jpg"), dpi=300, pil_kwargs={"quality": 88})
    plt.close(fig)

    final = read_jsonl(base / "dataset.jsonl")
    pick = rng.sample(final, a.cols)
    fig, axes = plt.subplots(1, a.cols, figsize=(a.cols * 1.15, 1.25))
    for k, (ax, r) in enumerate(zip(axes, pick)):
        ax.imshow(square(base / r["path"]))
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"({chr(97 + k)}) {r['source']}", fontsize=6.5, pad=1.5)
    plt.subplots_adjust(wspace=0.04, left=0.005, right=0.995, top=0.86, bottom=0.01)
    fig.savefig(os.path.join(a.out, "caption_examples.jpg"), dpi=300, pil_kwargs={"quality": 88})
    plt.close(fig)
    meta = [{"id": chr(97 + k), "uid": r["uid"], "source": r["source"], "short": r["short"], "long": r["long"],
             "clip_short": r["clip_short"]} for k, r in enumerate(pick)]
    with open(os.path.join(a.out, "caption_examples.json"), "w") as f:
        json.dump(meta, f, indent=1)
    for m in meta:
        print(f"({m['id']}) [{m['source']}, CLIP {m['clip_short']:.3f}] S: {m['short']}\n    L: {m['long']}")


if __name__ == "__main__":
    main()
