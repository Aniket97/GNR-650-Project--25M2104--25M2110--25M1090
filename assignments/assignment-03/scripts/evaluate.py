"""FID / KID / Inception Score / CLIP score of generated images against the held-out test split.

    python test.py --test-prompts $PWD/data/flowers/final/test_prompts.csv --output-dir $PWD/runs/eval/gen
    python scripts/evaluate.py --gen-dir runs/eval/gen --data data/flowers/final [--out runs/eval/metrics.json]

Real reference = test_256.npy (images never used for training); prompts = test_prompts.csv (their captions).
FID/KID/IS use the torch-fidelity Inception-v3 weights through torchmetrics; CLIP score uses
OpenAI CLIP ViT-L/14 via open_clip (mean of max(100 * cosine, 0), as in torchmetrics). The CLIP score of the real test images with
their own captions is reported as a reference ceiling. Needs: pip install torchmetrics torch-fidelity open_clip_torch
(evaluation only; not part of the submission's runtime).
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--data", required=True, help="final/ directory of the curation pipeline")
    ap.add_argument("--clip-model", default="ViT-L-14:openai", help="open_clip <arch>:<pretrained>")
    ap.add_argument("--bs", type=int, default=50)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.inception import InceptionScore
    from torchmetrics.image.kid import KernelInceptionDistance

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(a.data, "test_prompts.csv"), newline="") as f:
        rows = [(r["id"], r["prompt"]) for r in csv.DictReader(f)]
    real = np.load(os.path.join(a.data, "test_256.npy"), mmap_mode="r")
    assert len(real) == len(rows), "test_256.npy and test_prompts.csv disagree"
    paths = [os.path.join(a.gen_dir, f"image_{i}.png") for i, _ in rows]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"{len(missing)} generated images missing, e.g. {missing[0]}")

    fid = FrechetInceptionDistance(feature=2048).to(dev)
    kid = KernelInceptionDistance(subset_size=min(500, len(rows) // 2)).to(dev)
    isc = InceptionScore().to(dev)
    import open_clip
    arch, pre = a.clip_model.split(":")
    cmodel, _, cprep = open_clip.create_model_and_transforms(arch, pretrained=pre, device=dev)
    cmodel.eval()
    ctok = open_clip.get_tokenizer(arch)
    clip_scores = {"gen": [], "real": []}

    @torch.no_grad()
    def clip_score(imgs_uint8, prompts):
        x = torch.stack([cprep(Image.fromarray(im)) for im in imgs_uint8]).to(dev)
        fi = torch.nn.functional.normalize(cmodel.encode_image(x).float(), dim=-1)
        ft = torch.nn.functional.normalize(cmodel.encode_text(ctok(prompts).to(dev)).float(), dim=-1)
        return (100 * (fi * ft).sum(-1)).clamp(min=0).cpu().tolist()

    def to_t(arr):  # uint8 [B,H,W,3] -> uint8 [B,3,H,W]
        return torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).to(dev)

    for s in range(0, len(rows), a.bs):
        prompts = [p for _, p in rows[s:s + a.bs]]
        g_np = np.stack([np.asarray(Image.open(p).convert("RGB").resize((256, 256), Image.BICUBIC))
                         for p in paths[s:s + a.bs]])
        r_np = np.ascontiguousarray(real[s:s + a.bs])
        g, r = to_t(g_np), to_t(r_np)
        fid.update(r, real=True), fid.update(g, real=False)
        kid.update(r, real=True), kid.update(g, real=False)
        isc.update(g)
        clip_scores["gen"] += clip_score(g_np, prompts)
        clip_scores["real"] += clip_score(r_np, prompts)
    kid_m, kid_s = kid.compute()
    is_m, is_s = isc.compute()
    res = {"n": len(rows), "fid": fid.compute().item(), "kid_x1000": 1000 * kid_m.item(),
           "kid_std_x1000": 1000 * kid_s.item(), "inception_score": is_m.item(), "inception_score_std": is_s.item(),
           "clip_score": float(np.mean(clip_scores["gen"])), "clip_score_real_images": float(np.mean(clip_scores["real"])),
           "clip_model": a.clip_model, "gen_dir": os.path.abspath(a.gen_dir)}
    print(json.dumps(res, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
