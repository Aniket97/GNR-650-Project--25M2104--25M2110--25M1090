"""Pack the EMA weights of both trained stages into the submission checkpoint (fp16).

    python scripts/export_bundle.py --base runs/base/last.pt --sr runs/sr/last.pt --out checkpoints/final.pt \
        [--base-steps 30 --cfg 7.0 --sr-steps 16 --aug-level 0.1]

Refuses to write a bundle with 50M parameters or more (assignment limit).
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import BaseModel, Upsampler, count_params  # noqa: E402

LIMIT = 50_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--sr", default=None, help="omit to ship the base model only (bicubic upscaling)")
    ap.add_argument("--out", default="checkpoints/final.pt")
    ap.add_argument("--base-steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=7.0)
    ap.add_argument("--sr-steps", type=int, default=16)
    ap.add_argument("--aug-level", type=float, default=0.1)
    a = ap.parse_args()

    b = torch.load(a.base, map_location="cpu", weights_only=False)
    base = BaseModel(**b["config"])
    base.load_state_dict(b["ema"])
    n = count_params(base)
    bundle = {"tokenizer": b["tokenizer"], "base_config": b["config"],
              "base": {k: v.half() for k, v in base.state_dict().items()},
              "base_step": b["step"], "sr": None, "sr_config": None,
              "sampling": dict(base_steps=a.base_steps, cfg=a.cfg, sr_steps=a.sr_steps, aug_level=a.aug_level)}
    if a.sr:
        s = torch.load(a.sr, map_location="cpu", weights_only=False)
        sr = Upsampler(**s["config"])
        sr.load_state_dict(s["ema"])
        n += count_params(sr)
        bundle.update(sr={k: v.half() for k, v in sr.state_dict().items()}, sr_config=s["config"], sr_step=s["step"])
    bundle["n_params"] = n
    print(f"total parameters: {n:,} ({n / 1e6:.2f}M)")
    if n >= LIMIT:
        sys.exit("ERROR: 50M parameter limit exceeded; bundle not written")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(bundle, a.out)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
