"""Stage 6: check captions against their images and assemble the final dataset list.

    python -m data_pipeline.caption_check --domain flowers [--min-cos 0.18]

For every captioned image: clean the captions, compute the CLIP ViT-L/14 cosine between the image
(cached embedding from clip_filter) and each caption, and drop pairs where the short caption is
missing, too short or too long, or matches its image worse than `--min-cos`.
Writes data/<domain>/dataset.jsonl (the final image-caption pairs with provenance and scores).
"""
import argparse
import json
import re
from collections import Counter

import numpy as np

from .common import domain_dir, read_jsonl, write_jsonl

META_WORDS = re.compile(r"\b(photo|photograph|image|picture|camera|watermark|caption)\b", re.I)


def clean(s):
    s = (s or "").strip().strip('"').strip()
    s = re.sub(r"\s+", " ", s)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--min-cos", type=float, default=0.18)
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--max-words", type=int, default=20)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import torch
    from .clip_filter import embed_texts
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    base = domain_dir(a.domain)
    curated = {r["uid"]: r for r in read_jsonl(base / "curated.jsonl")}
    caps = {}
    for c in read_jsonl(base / "captions.jsonl"):
        caps[c["uid"]] = c
    uids = json.loads((base / "clip" / "image_uids.json").read_text())
    emb_all = np.load(base / "clip" / "image_emb.npy")
    row_of = {u: i for i, u in enumerate(uids)}

    rows, drop = [], Counter()
    for uid, r in curated.items():
        c = caps.get(uid)
        if c is None:
            drop["not_captioned"] += 1
            continue
        short, long = clean(c.get("short")), clean(c.get("long"))
        n = len(short.split())
        if not short:
            drop["unparsed"] += 1
            continue
        if not a.min_words <= n <= a.max_words:
            drop["short_length"] += 1
            continue
        rows.append({**r, "short": short, "long": long or short, "caption_model": c.get("model")})

    print(f"scoring {len(rows)} caption pairs with CLIP on {device}", flush=True)
    img = np.stack([emb_all[row_of[r["uid"]]] for r in rows]).astype(np.float32) if rows else np.zeros((0, 768))
    cs, cl = [], []
    for s in range(0, len(rows), 1024):
        part = rows[s:s + 1024]
        cs.append(embed_texts([r["short"] for r in part], device))
        cl.append(embed_texts([r["long"] for r in part], device))
    if rows:
        cs, cl = np.concatenate(cs), np.concatenate(cl)
        cos_s, cos_l = (img * cs).sum(1), (img * cl).sum(1)
    final = []
    for i, r in enumerate(rows):
        r["clip_short"], r["clip_long"] = round(float(cos_s[i]), 4), round(float(cos_l[i]), 4)
        if r["clip_short"] < a.min_cos:
            drop["low_clip"] += 1
            continue
        final.append(r)
    write_jsonl(base / "dataset.jsonl", final)

    print(f"{len(curated)} curated -> {len(final)} in dataset.jsonl; dropped {dict(drop)}")
    if final:
        sc = np.array([r["clip_short"] for r in final])
        lens = np.array([len(r["short"].split()) for r in final])
        vocab = Counter(w for r in final for w in re.findall(r"[a-z']+", r["short"].lower()))
        print("short-caption CLIP cosine percentiles 5/50/95:", np.percentile(sc, [5, 50, 95]).round(3))
        print("short-caption words mean/min/max:", lens.mean().round(1), lens.min(), lens.max())
        print("short-caption vocabulary:", len(vocab), "words; top:", [w for w, _ in vocab.most_common(25)])
        print("short captions mentioning photo/image/camera:", sum(bool(META_WORDS.search(r["short"])) for r in final))


if __name__ == "__main__":
    main()
