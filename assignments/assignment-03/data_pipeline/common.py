"""Shared helpers: data paths, JSONL I/O, a polite HTTP session."""
import hashlib
import json
import os
import time
from pathlib import Path

import requests

DATA_ROOT = Path(os.environ.get("T2I_DATA", Path(__file__).resolve().parent.parent / "data"))
# Wikimedia and iNaturalist ask API clients to identify themselves. Set T2I_CONTACT to a URL or
# e-mail you are happy to share (e.g. your repository URL) when running the full collection.
USER_AGENT = "GNR650-T2I-dataset/0.1 (course project; contact: {})".format(
    os.environ.get("T2I_CONTACT", "not given"))


def domain_dir(domain, *parts):
    p = DATA_ROOT / domain
    for part in parts:
        p = p / part
    return p


def sources_dir(*parts):
    """Cache for raw source files shared by all domains (Unsplash zip, Open Images CSV subsets)."""
    p = DATA_ROOT / "_sources"
    for part in parts:
        p = p / part
    return p


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


class JsonlAppender:
    """Append-only writer so long stages can resume after a crash."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a", encoding="utf-8")

    def write(self, row):
        self.f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def image_key(uid):
    return hashlib.sha1(uid.encode()).hexdigest()[:16]


def http_session():
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def get_json(session, url, params=None, tries=5, min_interval=0.0, _last=[0.0]):
    """GET with retries/backoff; `min_interval` spaces out calls to rate-limited APIs."""
    for attempt in range(tries):
        wait = min_interval - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            r = session.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                delay = float(r.headers.get("Retry-After", 0) or 0) or 5 * 2 ** attempt
                print(f"  HTTP {r.status_code}, retrying in {delay:.0f}s", flush=True)
                time.sleep(min(delay, 120))
                continue
            r.raise_for_status()
        except (requests.ConnectionError, requests.Timeout) as e:
            print(f"  {type(e).__name__}, retrying", flush=True)
            time.sleep(5 * 2 ** attempt)
    raise RuntimeError(f"giving up on {url} {params}")
