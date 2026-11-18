"""Stage 2: download candidates, apply basic checks, store resized JPEGs.

    python -m data_pipeline.download --domain flowers [--max-per-source inat=30000,wikimedia=12000]

For every candidate: fetch -> decode -> EXIF-rotate -> RGB -> basic filters (short side, aspect ratio)
-> resize so the short side is `--store-side` px -> data/<domain>/images/<source>/<key>.jpg.
One line per attempt goes to data/<domain>/downloaded.jsonl (status "ok" or the rejection reason),
so the stage resumes where it stopped and the counts feed the funnel table in the report.
"""
import argparse
import io
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

import numpy as np
import requests
from PIL import Image, ImageOps

from .common import JsonlAppender, domain_dir, http_session, image_key, read_jsonl

Image.MAX_IMAGE_PIXELS = 200_000_000
# Parallel connections per host; Wikimedia asks bots to keep it low.
HOST_LIMITS = {"wikimedia.org": 4, "inaturalist": 16, "unsplash.com": 8, "open-images-dataset": 16}
_local = threading.local()
_sems = {}


def host_sem(url):
    host = urlparse(url).netloc
    key = next((k for k in HOST_LIMITS if k in host), host)
    if key not in _sems:
        _sems[key] = threading.Semaphore(HOST_LIMITS.get(key, 8))
    return _sems[key]


def fetch(url, tries=4):
    s = getattr(_local, "s", None) or http_session()
    _local.s = s
    for attempt in range(tries):
        try:
            with host_sem(url):
                r = s.get(url, timeout=45)
            if r.status_code == 200:
                return r.content, None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(float(r.headers.get("Retry-After", 0) or 0) or 3 * 2 ** attempt, 60))
                continue
            return None, f"http_{r.status_code}"
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(3 * 2 ** attempt)
    return None, "http_retries"


def process(cand, out_dir, args):
    rec = {"uid": cand["uid"], "source": cand["source"]}
    data, err = fetch(cand["url"])
    if err:
        return {**rec, "status": err}
    try:
        im = Image.open(io.BytesIO(data))
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("RGB")
    except Exception:
        return {**rec, "status": "decode_error"}
    w, h = im.size
    rec.update(width=w, height=h)
    if min(w, h) < args.min_side:
        return {**rec, "status": "too_small"}
    if max(w, h) / min(w, h) > args.max_aspect:
        return {**rec, "status": "bad_aspect"}
    small = np.asarray(im.resize((64, 64)), dtype=np.int16)
    chroma = float(np.abs(small - small.mean(axis=2, keepdims=True)).mean())
    if float(small.std()) < 8:
        return {**rec, "status": "flat_image"}  # blank / near-uniform frames
    scale = args.store_side / min(w, h)
    if scale < 1:
        im = im.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    path = out_dir / cand["source"] / f"{image_key(cand['uid'])}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "JPEG", quality=92)
    return {**rec, "status": "ok", "path": str(path.relative_to(out_dir.parent)),
            "stored_size": list(im.size), "grayscale": chroma < 2.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--max-per-source", default="", help="e.g. inat=30000,wikimedia=12000")
    ap.add_argument("--min-side", type=int, default=384)
    ap.add_argument("--max-aspect", type=float, default=2.0)
    ap.add_argument("--store-side", type=int, default=512, help="short side of stored JPEGs")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--retry-failed", action="store_true", help="retry earlier network failures")
    a = ap.parse_args()

    caps = {k: int(v) for k, v in (kv.split("=") for kv in a.max_per_source.split(",") if kv)}
    cand_dir = domain_dir(a.domain, "candidates")
    cands = []
    for f in sorted(cand_dir.glob("*.jsonl")):
        rows = read_jsonl(f)
        random.Random(0).shuffle(rows)
        cap = caps.get(f.stem)
        cands.extend(rows[:cap] if cap else rows)
    log_path = domain_dir(a.domain, "downloaded.jsonl")
    done = {}
    for r in read_jsonl(log_path):
        done[r["uid"]] = r["status"]
    network_fail = lambda s: s.startswith("http_")  # noqa: E731
    todo = [c for c in cands if c["uid"] not in done or (a.retry_failed and network_fail(done[c["uid"]]))]
    print(f"{len(cands)} candidates, {len(cands) - len(todo)} already done, {len(todo)} to fetch", flush=True)

    out_dir = domain_dir(a.domain, "images")
    log = JsonlAppender(log_path)
    stats, t0 = Counter(), time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(process, c, out_dir, a) for c in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result()
            except Exception as e:  # never let one bad file stop the run
                r = {"uid": "?", "status": f"error_{type(e).__name__}"}
            if r["uid"] != "?":
                log.write(r)
            stats[r["status"]] += 1
            if i % 500 == 0 or i == len(todo):
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(todo)} ({rate:.1f}/s) {dict(stats.most_common(6))}", flush=True)
    log.close()
    print("done:", dict(stats))


if __name__ == "__main__":
    main()
