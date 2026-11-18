"""Stage 4 (GPU): CLIP domain filter + aesthetic filter + semantic near-duplicate removal.

    python -m data_pipeline.clip_filter --domain flowers [--min-domain 0.5 --min-aesthetic 4.5]

1. Embeds every image kept by dedup with CLIP ViT-L/14 (OpenAI weights) -> data/<domain>/clip/
   (cached: re-running with new thresholds takes seconds and needs no GPU).
2. Domain score = probability mass CLIP puts on the domain's positive prompts against its negative
   prompts (domains.py). The best-scoring negative is recorded as the rejection reason.
3. Aesthetic score = LAION "improved aesthetic predictor" (a linear-MSE head on the same embedding,
   scale roughly 1-10).
4. Near-duplicates: among images that pass 2-3, any pair with cosine >= --dup-cos keeps the one with
   the higher aesthetic score.
Writes data/<domain>/clip/scores.jsonl (all images, with reasons) and data/<domain>/curated.jsonl.
"""
import argparse
import functools
import json
import os
import urllib.request
from collections import Counter

import numpy as np

from .common import DATA_ROOT, domain_dir, read_jsonl, write_jsonl
from .domains import get_domain

CLIP_ARCH, CLIP_WEIGHTS = "ViT-L-14", "openai"
# Original repository first; the Hugging Face mirror is used when GitHub's file host is unreachable.
AESTHETIC_URLS = [
    "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac+logos+ava1-l14-linearMSE.pth",
    "https://huggingface.co/camenduru/improved-aesthetic-predictor/resolve/main/sac+logos+ava1-l14-linearMSE.pth",
]


@functools.lru_cache(maxsize=2)
def load_clip(device):
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(CLIP_ARCH, pretrained=CLIP_WEIGHTS,
                                                                 device=device)
    model.eval()
    return model, preprocess, open_clip.get_tokenizer(CLIP_ARCH)


class _Images:
    def __init__(self, paths, preprocess):
        self.paths, self.preprocess = paths, preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        return self.preprocess(Image.open(self.paths[i]).convert("RGB"))


def embed_images(paths, device, batch, workers):
    import torch
    model, preprocess, _ = load_clip(device)
    dl = torch.utils.data.DataLoader(_Images(paths, preprocess), batch_size=batch, num_workers=workers)
    out = []
    with torch.no_grad(), torch.autocast(device_type=device.split(":")[0], enabled=device != "cpu"):
        for i, x in enumerate(dl):
            e = model.encode_image(x.to(device))
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy().astype(np.float16))
            if i % 20 == 0:
                print(f"  embedded {min((i + 1) * batch, len(paths))}/{len(paths)}", flush=True)
    return np.concatenate(out) if out else np.zeros((0, 768), np.float16)


def embed_texts(texts, device):
    import torch
    model, _, tok = load_clip(device)
    with torch.no_grad():
        t = model.encode_text(tok(texts).to(device)).float()
    return torch.nn.functional.normalize(t, dim=-1).cpu().numpy()


def aesthetic_scores(emb):
    import torch
    from torch import nn
    path = DATA_ROOT / "_models" / "sac+logos+ava1-l14-linearMSE.pth"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        for url in AESTHETIC_URLS:
            try:
                urllib.request.urlretrieve(url, tmp)
                tmp.replace(path)
                print(f"aesthetic head downloaded from {url}", flush=True)
                break
            except OSError as e:
                print(f"  could not fetch {url}: {e}", flush=True)
        else:
            raise SystemExit(f"aesthetic head unavailable; download it manually to {path}")
    layers = nn.Sequential(nn.Linear(768, 1024), nn.Dropout(0.2), nn.Linear(1024, 128), nn.Dropout(0.2),
                           nn.Linear(128, 64), nn.Dropout(0.1), nn.Linear(64, 16), nn.Linear(16, 1))
    sd = torch.load(path, map_location="cpu")
    layers.load_state_dict({k.removeprefix("layers."): v for k, v in sd.items()})
    layers.eval()
    with torch.no_grad():
        return layers(torch.from_numpy(emb.astype(np.float32))).squeeze(1).numpy()


def near_duplicate_pairs(emb, thr, device):
    """All (i, j) with j < i and cosine >= thr, computed in blocks."""
    import torch
    x = torch.from_numpy(emb.astype(np.float32)).to(device)
    pairs, bs = [], 4096
    for s in range(0, len(x), bs):
        sim = x[s:s + bs] @ x[: s + bs].T
        ii, jj = torch.nonzero(sim >= thr, as_tuple=True)
        ii = ii + s
        m = jj < ii
        pairs.extend(zip(ii[m].tolist(), jj[m].tolist()))
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--min-domain", type=float, default=0.5)
    ap.add_argument("--min-aesthetic", type=float, default=4.5)
    ap.add_argument("--dup-cos", type=float, default=0.95)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--gpu-mem-frac", type=float, default=0, help="cap this process's share of GPU memory")
    a = ap.parse_args()

    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a.gpu_mem_frac and device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(a.gpu_mem_frac)
    dom = get_domain(a.domain)
    base = domain_dir(a.domain)
    rows = [r for r in read_jsonl(base / "dedup.jsonl") if r["dup_of"] is None]
    uids = [r["uid"] for r in rows]

    cdir = base / "clip"
    cdir.mkdir(exist_ok=True)
    emb_path, idx_path = cdir / "image_emb.npy", cdir / "image_uids.json"
    cached_uids = json.loads(idx_path.read_text()) if idx_path.exists() else []
    cache = dict(zip(cached_uids, np.load(emb_path))) if cached_uids else {}
    todo = [r for r in rows if r["uid"] not in cache]
    if todo:
        print(f"embedding {len(todo)} images on {device} ({len(cache)} cached)", flush=True)
        new = embed_images([str(base / r["path"]) for r in todo], device, a.batch, a.workers)
        cache.update(zip([r["uid"] for r in todo], new))
        all_uids = list(cache)
        np.save(emb_path, np.stack([cache[u] for u in all_uids]))
        idx_path.write_text(json.dumps(all_uids))
    emb = np.stack([cache[u] for u in uids]) if uids else np.zeros((0, 768), np.float16)

    pos, neg = dom["clip"]["positive"], dom["clip"]["negative"]
    txt = embed_texts(pos + neg, device)
    logits = 100.0 * emb.astype(np.float32) @ txt.T
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    p_dom = prob[:, : len(pos)].sum(1)
    top_neg = np.array(neg)[prob[:, len(pos):].argmax(1)] if len(rows) else np.array([])
    aes = aesthetic_scores(emb)

    ok = (p_dom >= a.min_domain) & (aes >= a.min_aesthetic)
    reason = np.where(p_dom < a.min_domain, "off_domain", np.where(aes < a.min_aesthetic, "low_aesthetic", ""))
    reason = reason.astype(object)
    # Semantic near-duplicates among survivors: keep the more aesthetic image.
    surv = np.flatnonzero(ok)
    surv = surv[np.argsort(-aes[surv])]
    kept_flag = np.zeros(len(rows), bool)
    if len(surv):
        pairs = near_duplicate_pairs(emb[surv], a.dup_cos, device)
        earlier = {}
        for i, j in pairs:
            earlier.setdefault(i, []).append(j)
        for k, idx in enumerate(surv):
            dup = next((surv[j] for j in earlier.get(k, []) if kept_flag[surv[j]]), None)
            if dup is None:
                kept_flag[idx] = True
            else:
                reason[idx] = "near_duplicate"
                rows[idx]["near_dup_of"] = rows[dup]["uid"]

    cands = {}
    for f in (base / "candidates").glob("*.jsonl"):
        for c in read_jsonl(f):
            cands[c["uid"]] = c
    scores, curated = [], []
    for i, r in enumerate(rows):
        s = {"uid": r["uid"], "source": r["source"], "path": r["path"], "p_domain": round(float(p_dom[i]), 4),
             "top_negative": str(top_neg[i]), "aesthetic": round(float(aes[i]), 3),
             "reason": reason[i] or "kept", "near_dup_of": r.get("near_dup_of")}
        scores.append(s)
        if kept_flag[i]:
            c = cands.get(r["uid"], {})
            curated.append({**{k: c.get(k) for k in ("url", "license", "author", "page_url", "title", "text",
                                                       "query", "meta")},
                            **s, "grayscale": r.get("grayscale"), "stored_size": r.get("stored_size")})
    write_jsonl(cdir / "scores.jsonl", scores)
    write_jsonl(base / "curated.jsonl", curated)

    print(f"\n{len(rows)} images -> {len(curated)} kept "
          f"(min_domain={a.min_domain}, min_aesthetic={a.min_aesthetic}, dup_cos={a.dup_cos})")
    print("reasons:", dict(Counter(s["reason"] for s in scores)))
    off = Counter(s["top_negative"] for s in scores if s["reason"] == "off_domain")
    print("off-domain, by closest negative prompt:", dict(off.most_common(10)))
    if len(rows):
        print("aesthetic percentiles 10/25/50/75/90:", np.percentile(aes, [10, 25, 50, 75, 90]).round(2))
        print("p_domain percentiles 10/25/50/75/90:", np.percentile(p_dom, [10, 25, 50, 75, 90]).round(3))
    print("kept per source:", dict(Counter(c["source"] for c in curated)))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
