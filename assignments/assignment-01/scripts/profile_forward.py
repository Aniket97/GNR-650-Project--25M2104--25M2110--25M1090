#!/usr/bin/env python
"""Per-component timing of one transformer block's forward pass (bonus B1).

Times each sub-operation (LayerNorm, Q/K/V projection, head reshape+copy,
QK^T, softmax, A@V, merge+copy, out projection, GELU, the two MLP matmuls)
in isolation, at batch 1 and batch 64, on the active backend. Shows where
the wall time goes and how much the fused-QKV path removes.

    python scripts/profile_forward.py --config configs/reg96.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from vit.backend import xp, to_host, backend_name, using_gpu  # noqa: E402
from vit.layers import LayerNorm, Linear, GELU  # noqa: E402
from vit.attention import MultiHeadSelfAttention  # noqa: E402


def sync():
    to_host(xp.zeros(1))


def timeit(fn, iters, warmup):
    for _ in range(warmup):
        fn(); sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return (time.perf_counter() - t0) / iters * 1000.0   # ms/iter


def profile(cfg, batch, iters, warmup):
    D = cfg["embed_dim"]; H = cfg["num_heads"]; hd = D // H
    grid = cfg["image_size"] // cfg["patch_size"]
    N = grid * grid + 1
    hidden = int(D * cfg["mlp_ratio"])
    rng = np.random.RandomState(0)
    x = xp.asarray(rng.randn(batch, N, D).astype(np.float32))

    ln = LayerNorm(D)
    q_proj, k_proj, v_proj = Linear(D, D), Linear(D, D), Linear(D, D)
    qkv = Linear(D, 3 * D)
    out_proj = Linear(D, D)
    fc1, act, fc2 = Linear(D, hidden), GELU(), Linear(hidden, D)
    scale = hd ** -0.5

    h = ln.forward(x)

    def split(t):
        return xp.ascontiguousarray(t.reshape(batch, N, H, hd).transpose(0, 2, 1, 3))
    q = split(q_proj.forward(h)); k = split(k_proj.forward(h)); v = split(v_proj.forward(h))
    scores = xp.matmul(q, k.swapaxes(-1, -2)) * scale
    e = xp.exp(scores - scores.max(-1, keepdims=True)); A = e / e.sum(-1, keepdims=True)
    O = xp.matmul(A, v)

    ops = {
        "LayerNorm": lambda: ln.forward(x),
        "Q proj (1 of 3)": lambda: q_proj.forward(h),
        "Q,K,V proj (3 separate)": lambda: (q_proj.forward(h), k_proj.forward(h), v_proj.forward(h)),
        "QKV proj (1 fused)": lambda: qkv.forward(h),
        "split_heads x3 (+copy)": lambda: (split(q_proj.forward(h)), split(k_proj.forward(h)), split(v_proj.forward(h))),
        "QK^T scores": lambda: xp.matmul(q, k.swapaxes(-1, -2)) * scale,
        "softmax": lambda: (lambda z: xp.exp(z - z.max(-1, keepdims=True)))(scores),
        "A @ V": lambda: xp.matmul(A, v),
        "merge_heads (+copy)": lambda: xp.ascontiguousarray(O.transpose(0, 2, 1, 3).reshape(batch, N, D)),
        "out proj": lambda: out_proj.forward(h),
        "MLP fc1 (D->hidden)": lambda: fc1.forward(h),
        "GELU": lambda: act.forward(fc1.forward(h)),
        "MLP fc2 (hidden->D)": lambda: fc2.forward(act.forward(fc1.forward(h))),
    }
    return {name: timeit(fn, iters, warmup) for name, fn in ops.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/reg96.json")
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    args = p.parse_args()

    cfg = json.load(open(args.config))["model"]
    cfg.setdefault("num_classes", 100)
    print(f"Array backend: {backend_name()}  (GPU: {using_gpu()})")
    print(f"config: {os.path.basename(args.config)}  D={cfg['embed_dim']} "
          f"H={cfg['num_heads']} mlp_ratio={cfg['mlp_ratio']}\n")

    for batch in (1, 64):
        r = profile(cfg, batch, args.iters, args.warmup)
        print(f"=== batch {batch} — ms per op (one block) ===")
        for name, ms in r.items():
            print(f"  {name:26s} {ms:8.4f}")
        full6 = 6 * (r["LayerNorm"] * 2 + r["Q,K,V proj (3 separate)"] + r["split_heads x3 (+copy)"]
                     + r["QK^T scores"] + r["softmax"] + r["A @ V"] + r["merge_heads (+copy)"]
                     + r["out proj"] + r["MLP fc2 (hidden->D)"])
        saved = 6 * ((r["Q,K,V proj (3 separate)"] - r["QKV proj (1 fused)"])
                     + r["split_heads x3 (+copy)"] * 0.5 + r["merge_heads (+copy)"])
        print(f"  ~6-block sum (unfused, approx): {full6:.3f} ms;  fused-QKV removes ~{saved:.3f} ms\n")


if __name__ == "__main__":
    main()
