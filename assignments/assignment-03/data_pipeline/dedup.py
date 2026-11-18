"""Stage 3: remove exact and near-exact duplicates with a 64-bit perceptual hash (pHash).

    python -m data_pipeline.dedup --domain flowers [--max-hamming 6]

The same photo often appears in several sources (Open Images images are Flickr photos that are
also on Wikimedia; iNaturalist users upload the same shot twice). Images whose pHashes differ in at
most `--max-hamming` bits are grouped; the largest stored image of each group is kept.
Looser near-duplicates (crops, edits) are caught later with CLIP embeddings in clip_filter.
Writes data/<domain>/dedup.jsonl: every downloaded image with `dup_of` (null = kept) and its hash.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy.fft import dct

from .common import domain_dir, read_jsonl, write_jsonl

SOURCE_PRIORITY = {"inat": 0, "unsplash": 1, "wikimedia": 2, "openimages": 3}


def phash(path):
    """Classic pHash: 32x32 grey -> 2-D DCT -> top-left 8x8 (minus DC) vs its median."""
    try:
        g = np.asarray(Image.open(path).convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    except Exception:
        return None
    c = dct(dct(g, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8].flatten()
    bits = c > np.median(c[1:])
    return int(np.packbits(bits).view(">u8")[0])


def popcount64(x):
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    return int((x * 0x0101010101010101) & 0xFFFFFFFFFFFFFFFF) >> 56


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--max-hamming", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    base = domain_dir(a.domain)
    latest = {}
    for r in read_jsonl(base / "downloaded.jsonl"):
        latest[r["uid"]] = r  # a retried download overrides the earlier failure
    rows = [r for r in latest.values() if r["status"] == "ok"]
    print(f"hashing {len(rows)} images", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        hashes = list(ex.map(phash, [base / r["path"] for r in rows], chunksize=64))

    # Order = preference: higher stored resolution, then source priority.
    order = sorted(range(len(rows)), key=lambda i: (-(rows[i]["width"] * rows[i]["height"]),
                                                    SOURCE_PRIORITY.get(rows[i]["source"], 9)))
    # LSH: split the 64 bits into (max_hamming + 1) bands; two hashes within the distance must agree
    # exactly on at least one band (pigeonhole), so only same-band pairs need checking.
    nb = a.max_hamming + 1
    edges = [int(e) for e in np.linspace(0, 64, nb + 1)]  # Python ints: hashes exceed int64
    buckets = [defaultdict(list) for _ in range(nb)]
    kept, dup_of = [], {}
    for i in order:
        h = hashes[i]
        if h is None:
            dup_of[i] = "unreadable"
            continue
        bands = [(h >> (64 - edges[b + 1])) & ((1 << (edges[b + 1] - edges[b])) - 1) for b in range(nb)]
        match = None
        for b, key in enumerate(bands):
            for j in buckets[b].get(key, ()):
                if popcount64(h ^ hashes[j]) <= a.max_hamming:
                    match = j
                    break
            if match is not None:
                break
        if match is not None:
            dup_of[i] = rows[match]["uid"]
            continue
        kept.append(i)
        for b, key in enumerate(bands):
            buckets[b][key].append(i)

    out = []
    for i, r in enumerate(rows):
        out.append({**r, "phash": None if hashes[i] is None else f"{hashes[i]:016x}", "dup_of": dup_of.get(i)})
    write_jsonl(base / "dedup.jsonl", out)
    print(f"kept {len(kept)} / {len(rows)}  (duplicates removed: {len(rows) - len(kept)})")


if __name__ == "__main__":
    main()
