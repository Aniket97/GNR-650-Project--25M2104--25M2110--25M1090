"""Baseline for Core Component 2: same ResNet backbone + linear head trained END-TO-END from scratch on the
noisy labelled set, same 5-fold protocol / same GPU augmentation family. Uses MSP for the unknown class."""
import argparse, os, sys, json
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.resnet import build_backbone
from src.aug import random_resized_crop, color_jitter, normalize, to_float

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="cache"); ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--backbone", default="resnet18"); ap.add_argument("--size", type=int, default=128)
a = ap.parse_args()
dev = "cuda"; C = 50
xl = torch.from_numpy(np.load(os.path.join(a.cache, "lab_x.npy"))).to(dev)
y = torch.from_numpy(np.load(os.path.join(a.cache, "lab_y.npy"))).to(dev)


def prep(xb, train):
    x = to_float(xb)
    if train:
        x = color_jitter(random_resized_crop(x, a.size, (0.35, 1.0)), p=0.5)
    else:
        x = F.interpolate(x, size=(a.size, a.size), mode="bilinear", antialias=True, align_corners=False)
    return normalize(x)


g = torch.Generator().manual_seed(0)
fold = torch.zeros(len(y), dtype=torch.long)
for c in range(C):
    ii = torch.nonzero(y.cpu() == c).squeeze(1); ii = ii[torch.randperm(len(ii), generator=g)]
    fold[ii] = torch.arange(len(ii)) % 5
fold = fold.to(dev)
accs = []
for k in range(5):
    tr, te = torch.nonzero(fold != k).squeeze(1), torch.nonzero(fold == k).squeeze(1)
    torch.manual_seed(k)
    bb = build_backbone(a.backbone).to(dev); head = nn.Linear(bb.out_dim, C).to(dev)
    params = list(bb.parameters()) + list(head.parameters())
    opt = torch.optim.SGD(params, lr=0.05, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = a.epochs * (len(tr) // a.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=steps)
    for ep in range(a.epochs):
        bb.train(); head.train()
        perm = tr[torch.randperm(len(tr), device=dev)]
        for i in range(len(tr) // a.bs):
            idx = perm[i * a.bs:(i + 1) * a.bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(head(bb(prep(xl[idx], True))).float(), y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    bb.eval(); head.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = head(bb(prep(xl[te], False))).float().argmax(1)
    accs.append((pred == y[te]).float().mean().item())
    print(f"fold {k}: acc {accs[-1]:.4f}", flush=True)
r = {"cv_acc_noisy_val": float(np.mean(accs)), "folds": accs, "epochs": a.epochs, "backbone": a.backbone}
print(r); os.makedirs(a.out, exist_ok=True); json.dump(r, open(os.path.join(a.out, "baseline.json"), "w"), indent=1)
