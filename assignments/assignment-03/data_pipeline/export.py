"""Stage 7: split, export training arrays, and write the statistics/funnel used in the report.

    python -m data_pipeline.export --domain flowers [--sizes 64,128,256 --n-test 1000]

Outputs in data/<domain>/final/:
  train_<S>.npy, test_<S>.npy   uint8 [N, S, S, 3] centre-cropped squares (memory-mappable)
  train.jsonl, test.jsonl       one record per array row: uid, captions, source, licence, author, url
  test_prompts.csv              held-out short captions in the evaluators' "id,prompt" format, so
                                test.py can be run on it exactly as the graders will run it
  stats.json, funnel.md         counts at every stage (per source) + caption statistics
The test split is held out from training and is the real-image reference set for FID / CLIP score.
"""
import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from .common import domain_dir, read_jsonl, write_jsonl


def square_crops(args):
    path, sizes = args
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return [np.asarray(im.resize((z, z), Image.BICUBIC, reducing_gap=3.0)) for z in sizes]


def funnel(base):
    """Per-source counts after every stage."""
    stages = defaultdict(Counter)
    for f in sorted((base / "candidates").glob("*.jsonl")):
        stages["1 candidates"][f.stem] = len(read_jsonl(f))
    latest = {}
    for r in read_jsonl(base / "downloaded.jsonl"):
        latest[r["uid"]] = r
    fails = Counter()
    for r in latest.values():
        stages["2 attempted"][r["source"]] += 1
        if r["status"] == "ok":
            stages["3 downloaded + basic checks"][r["source"]] += 1
        else:
            fails[r["status"]] += 1
    for r in read_jsonl(base / "dedup.jsonl"):
        if r["dup_of"] is None:
            stages["4 after pHash dedup"][r["source"]] += 1
    reasons = Counter()
    for r in read_jsonl(base / "clip" / "scores.jsonl"):
        reasons[r["reason"]] += 1
        if r["reason"] == "kept":
            stages["5 after CLIP domain/aesthetic/near-dup"][r["source"]] += 1
    for r in read_jsonl(base / "dataset.jsonl"):
        stages["6 after caption check (final)"][r["source"]] += 1
    return stages, fails, reasons


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--sizes", default="64,128,256")
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    sizes = [int(s) for s in a.sizes.split(",")]
    base = domain_dir(a.domain)
    out = base / "final"
    out.mkdir(exist_ok=True)

    rows = read_jsonl(base / "dataset.jsonl")
    rng = random.Random(0)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_test = min(a.n_test, len(rows) // 5)
    splits = {"test": sorted(idx[:n_test]), "train": sorted(idx[n_test:])}

    for split, ids in splits.items():
        recs = []
        for k, i in enumerate(ids):
            r = rows[i]
            recs.append({"index": k, "uid": r["uid"], "captions": [r["short"], r["long"]], "source": r["source"],
                         "license": r.get("license"), "author": r.get("author"), "page_url": r.get("page_url"),
                         "aesthetic": r.get("aesthetic"), "clip_short": r.get("clip_short")})
        write_jsonl(out / f"{split}.jsonl", recs)
        arrays = {z: np.lib.format.open_memmap(out / f"{split}_{z}.npy", mode="w+", dtype=np.uint8,
                                               shape=(len(ids), z, z, 3)) for z in sizes}
        with ProcessPoolExecutor(a.workers) as ex:
            jobs = [(str(base / rows[i]["path"]), sizes) for i in ids]
            for k, crops in enumerate(ex.map(square_crops, jobs, chunksize=32)):
                for z, c in zip(sizes, crops):
                    arrays[z][k] = c
        for arr in arrays.values():
            arr.flush()
        print(f"{split}: {len(ids)} images -> {[f'{split}_{z}.npy' for z in sizes]}", flush=True)

    with open(out / "test_prompts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "prompt"])
        for k, i in enumerate(splits["test"]):
            w.writerow([k, rows[i]["short"]])

    stages, fails, reasons = funnel(base)
    sources = sorted({s for c in stages.values() for s in c})
    lines = [f"# Data funnel: {a.domain}", "", "| stage | " + " | ".join(sources) + " | total |",
             "|---|" + "---|" * (len(sources) + 1)]
    for st in sorted(stages):
        c = stages[st]
        lines.append(f"| {st} | " + " | ".join(str(c.get(s, 0)) for s in sources) + f" | {sum(c.values())} |")
    lines += ["", f"Download rejections: {dict(fails.most_common())}",
              f"CLIP stage outcomes: {dict(reasons.most_common())}"]
    short = [r["short"] for r in rows]
    vocab = Counter(w for s in short for w in re.findall(r"[a-z']+", s.lower()))
    stats = {
        "domain": a.domain, "n_train": len(splits["train"]), "n_test": len(splits["test"]), "sizes": sizes,
        "funnel": {k: dict(v) for k, v in sorted(stages.items())},
        "download_rejections": dict(fails), "clip_outcomes": dict(reasons),
        "short_caption_words_mean": float(np.mean([len(s.split()) for s in short])) if short else 0,
        "long_caption_words_mean": float(np.mean([len(r["long"].split()) for r in rows])) if rows else 0,
        "vocab_size_short": len(vocab), "top_words_short": vocab.most_common(100),
        "licenses": Counter(r.get("license") for r in rows).most_common(),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    (out / "funnel.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
