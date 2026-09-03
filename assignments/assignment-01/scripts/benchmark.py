#!/usr/bin/env python
"""Benchmark the ViT model to measure its inference speed and throughput.

Unlike `test.py`, where the timing is affected by loading and decoding PNG images from disk, this script runs the model on random tensors that are already stored in memory. This makes the results mainly reflect the actual model computation, which is more suitable for the CC2 scaling table.

The benchmark reports:

* Number of model parameters
* MACs and FLOPs per image
* Inference latency at batch size 1, including mean, p50, and p90 time in milliseconds per image
* Throughput in images per second using a batch size of 64

The script automatically uses CuPy on the GPU when available. Otherwise, it falls back to NumPy on the CPU.

Usage examples:

```
python scripts/benchmark.py --config configs/reg96.json

python scripts/benchmark.py --checkpoint checkpoints/vit_reg96.npz

python scripts/benchmark.py --all-checkpoints --out report/benchmark.csv
```

"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from vit import VisionTransformer, flops, backend_name  # noqa: E402
from vit.backend import xp, to_host, using_gpu  # noqa: E402


def _sync(a):
    """Force any queued GPU work to finish (no-op on NumPy)."""
    to_host(a if np.ndim(a) else xp.asarray(a))


def build_model(config=None, checkpoint=None, num_classes=100, fused_qkv=None):
    if checkpoint:
        npz = np.load(checkpoint, allow_pickle=False)
        cfg = json.loads(str(npz["__meta__model_config"]))
        if fused_qkv is not None:
            cfg["fused_qkv"] = fused_qkv          # checkpoint loads into either layout
        model = VisionTransformer(**cfg)
        model.load_state_dict({k: npz[k] for k in npz.files if not k.startswith("__meta__")})
        name = os.path.splitext(os.path.basename(checkpoint))[0]
    else:
        with open(config) as f:
            cfg = json.load(f)["model"]
        cfg = dict(cfg)
        cfg.setdefault("num_classes", num_classes)
        if fused_qkv is not None:
            cfg["fused_qkv"] = fused_qkv
        model = VisionTransformer(**cfg)
        name = os.path.splitext(os.path.basename(config))[0]
    if fused_qkv:
        name += "+fused"
    model.eval()
    return model, model.config, name


def bench(model, cfg, lat_iters=200, lat_warmup=20, thr_iters=50, thr_warmup=5, thr_bs=64):
    C, S = cfg["in_channels"], cfg["image_size"]
    rng = np.random.RandomState(0)

    # latency @ batch 1
    x1 = xp.asarray(rng.randn(1, C, S, S).astype(np.float32))
    for _ in range(lat_warmup):
        _sync(model.forward(x1))
    lat = []
    for _ in range(lat_iters):
        t0 = time.perf_counter()
        _sync(model.forward(x1))
        lat.append((time.perf_counter() - t0) * 1000.0)
    lat = np.array(lat)

    # throughput @ batch thr_bs
    xb = xp.asarray(rng.randn(thr_bs, C, S, S).astype(np.float32))
    for _ in range(thr_warmup):
        _sync(model.forward(xb))
    t0 = time.perf_counter()
    for _ in range(thr_iters):
        out = model.forward(xb)
    _sync(out)
    dt = time.perf_counter() - t0
    throughput = thr_bs * thr_iters / dt

    return {
        "latency_ms_mean": float(lat.mean()),
        "latency_ms_p50": float(np.percentile(lat, 50)),
        "latency_ms_p90": float(np.percentile(lat, 90)),
        "throughput_img_s": float(throughput),
    }


def row_for(model, cfg, name, bench_kw=None):
    m = flops.count_macs(cfg, batch_size=1)
    b = bench(model, cfg, **(bench_kw or {}))
    return {
        "name": name,
        "image_size": cfg["image_size"],
        "patch_size": cfg["patch_size"],
        "depth": cfg["depth"],
        "embed_dim": cfg["embed_dim"],
        "num_heads": cfg["num_heads"],
        "params": model.num_parameters(),
        "macs_per_img": m["macs_per_sample"],
        "flops_per_img": m["flops_per_sample"],
        **b,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--config")
    g.add_argument("--checkpoint")
    g.add_argument("--all-checkpoints", action="store_true",
                   help="benchmark every checkpoints/*.npz")
    p.add_argument("--num-classes", type=int, default=100)
    p.add_argument("--out", default=None, help="also append the row(s) to this CSV")
    p.add_argument("--quick", action="store_true",
                   help="few iterations (smoke test / slow CPU); numbers are rough")
    p.add_argument("--fused-qkv", dest="fused_qkv", action="store_true",
                   help="build with the fused Q/K/V projection (B1 optimisation); "
                        "checkpoints load into either layout")
    p.add_argument("--both", action="store_true",
                   help="benchmark each target twice: baseline and --fused-qkv")
    args = p.parse_args()

    print(f"Array backend: {backend_name()}  (GPU: {using_gpu()})", flush=True)
    bench_kw = dict(lat_iters=8, lat_warmup=2, thr_iters=3, thr_warmup=1) if args.quick else {}

    targets = []
    if args.all_checkpoints:
        targets = sorted(glob.glob(os.path.join(_ROOT, "checkpoints", "*.npz")))
        if not targets:
            print("no checkpoints/*.npz found"); return
        items = [("checkpoint", t) for t in targets]
    elif args.checkpoint:
        items = [("checkpoint", args.checkpoint)]
    else:
        items = [("config", args.config)]

    if args.both:
        fused_variants = [False, True]
    else:
        fused_variants = [True] if args.fused_qkv else [None]

    rows = []
    for kind, path in items:
      for fq in fused_variants:
        model, cfg, name = build_model(**{kind: path}, num_classes=args.num_classes,
                                       fused_qkv=fq)
        r = row_for(model, cfg, name, bench_kw)
        r["fused_qkv"] = bool(cfg.get("fused_qkv"))
        rows.append(r)
        print(
            f"\n{name}: {cfg['image_size']}px p{cfg['patch_size']} depth{cfg['depth']} "
            f"dim{cfg['embed_dim']} heads{cfg['num_heads']}\n"
            f"  params {r['params']:,}  MACs/img {r['macs_per_img']:,}  FLOPs/img {r['flops_per_img']:,}\n"
            f"  latency  {r['latency_ms_mean']:.3f} ms  (p50 {r['latency_ms_p50']:.3f} / p90 {r['latency_ms_p90']:.3f})\n"
            f"  throughput {r['throughput_img_s']:.1f} img/s  @ batch 64"
        )

    if args.out:
        import csv
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        exists = os.path.exists(args.out)
        with open(args.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if not exists:
                w.writeheader()
            w.writerows(rows)
        print(f"\nappended {len(rows)} row(s) to {args.out}")


if __name__ == "__main__":
    main()
