#!/usr/bin/env python
"""Analyze the trained ViT model and generate useful insights for bonus B5.

The analysis uses the checkpoint at `checkpoints/vit_reg96.npz` by default, or a checkpoint provided using `--checkpoint`.

It includes:

1. Mean attention distance across transformer layers and individual attention heads
2. Attention entropy across different layers
3. [CLS] token attention maps for a few validation images
4. Cosine similarity between positional embeddings
5. Per-class validation accuracy, along with the most difficult classes and common confusions when `--full-eval` is used

All generated figures are saved in `report/figures/` with names starting with `analysis_`, and a short summary of the results is written to `report/analysis.md`.

The analysis uses the same stratified validation split and random seed that were used during training.
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
from vit import VisionTransformer  # noqa: E402
from vit.backend import to_host, backend_name  # noqa: E402
from data import ImageFolderDataset, DataLoader, stratified_split  # noqa: E402

FIG = os.path.join(_ROOT, "report", "figures")


def load_model(ckpt):
    npz = np.load(ckpt, allow_pickle=False)
    cfg = json.loads(str(npz["__meta__model_config"]))
    classes = json.loads(str(npz["__meta__classes"]))
    normalize = str(npz["__meta__normalize"]) if "__meta__normalize" in npz else "imagenet"
    m = VisionTransformer(**cfg)
    m.load_state_dict({k: npz[k] for k in npz.files if not k.startswith("__meta__")})
    m.eval()
    return m, cfg, classes, normalize


def grid_coords(g):
    ys, xs = np.divmod(np.arange(g * g), g)
    return np.stack([ys, xs], 1).astype(np.float32)          # (g*g, 2)


def collect_attn(model):
    """attn_probs per block from the last forward: list of (B,H,N,N)."""
    return [to_host(blk.attn._cache[3]) for blk in model.blocks]


def attn_distance_entropy(model, cfg, imgs):
    g = cfg["image_size"] // cfg["patch_size"]
    coords = grid_coords(g)
    D = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1))  # (P,P) patch-patch dist
    model.forward(imgs)
    per_layer_dist, per_layer_ent, per_head_dist = [], [], []
    for A in collect_attn(model):                     # (B,H,N,N), token 0 = CLS
        Ap = A[:, :, 1:, 1:]                          # patch->patch only
        Ap = Ap / np.clip(Ap.sum(-1, keepdims=True), 1e-9, None)
        dist = (Ap * D[None, None]).sum(-1)           # (B,H,P) expected attended distance
        ent = -(Ap * np.log(np.clip(Ap, 1e-12, None))).sum(-1)  # (B,H,P)
        per_layer_dist.append(dist.mean())
        per_layer_ent.append(ent.mean())
        per_head_dist.append(dist.mean(axis=(0, 2)))  # (H,)
    return np.array(per_layer_dist), np.array(per_layer_ent), np.stack(per_head_dist)


def plot_dist_entropy(dist, ent, head_dist):
    L = len(dist)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(range(1, L + 1), dist, "o-", label="layer mean")
    for h in range(head_dist.shape[1]):
        ax[0].plot(range(1, L + 1), head_dist[:, h], ".", alpha=.35)
    ax[0].set(xlabel="layer", ylabel="mean attention distance (patch units)",
              title="Attention distance vs depth")
    ax[0].grid(alpha=.3); ax[0].legend()
    ax[1].plot(range(1, L + 1), ent, "s-")
    ax[1].set(xlabel="layer", ylabel="mean attention entropy (nats)",
              title="Attention entropy vs depth")
    ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "analysis_attn_distance_entropy.png"), dpi=120)
    plt.close(fig)


def plot_cls_maps(model, cfg, imgs, normalize, n=6):
    g = cfg["image_size"] // cfg["patch_size"]
    model.forward(imgs[:n])
    A = collect_attn(model)[-1]                      # last layer (B,H,N,N)
    cls = A[:, :, 0, 1:].mean(1)                     # (n, P) CLS->patches, head-averaged
    mean = np.array([0.485, 0.456, 0.406]); std = np.array([0.229, 0.224, 0.225])
    fig, ax = plt.subplots(2, n, figsize=(2.2 * n, 4.6))
    for i in range(n):
        im = to_host(imgs[i]).transpose(1, 2, 0)
        if normalize == "imagenet":
            im = im * std + mean
        im = np.clip(im, 0, 1)
        heat = cls[i].reshape(g, g)
        heat = np.kron(heat, np.ones((cfg["patch_size"], cfg["patch_size"])))
        ax[0, i].imshow(im); ax[0, i].axis("off")
        ax[1, i].imshow(im); ax[1, i].imshow(heat, cmap="jet", alpha=.5); ax[1, i].axis("off")
    ax[0, 0].set_ylabel("input"); ax[1, 0].set_ylabel("CLS attn")
    fig.suptitle("Last-layer [CLS] attention")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "analysis_cls_attention.png"), dpi=120)
    plt.close(fig)


def plot_pos_embed(model):
    pe = to_host(model.pos_embed.data)[0, 1:]        # (P, D) drop CLS pos
    pe = pe / np.clip(np.linalg.norm(pe, axis=1, keepdims=True), 1e-9, None)
    S = pe @ pe.T
    g = int(round(np.sqrt(len(pe))))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    im0 = ax[0].imshow(S, cmap="viridis"); fig.colorbar(im0, ax=ax[0])
    ax[0].set(title=f"Positional-embedding cosine similarity ({len(pe)}x{len(pe)})")
    ax[1].imshow(S[g * g // 2 + g // 2].reshape(g, g), cmap="viridis")
    ax[1].set(title="similarity to the centre position")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "analysis_pos_embed.png"), dpi=120)
    plt.close(fig)


def per_class_eval(model, cfg, classes, normalize, data_path, batch=64, workers=8):
    ds = ImageFolderDataset(data_path, cfg["image_size"], normalize=normalize, cache=False)
    labels = ds.labels()
    _, val_idx = stratified_split(labels, 0.1, seed=0)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, indices=val_idx, num_workers=workers)
    C = len(classes)
    conf = np.zeros((C, C), dtype=np.int64)
    for imgs, y in loader:
        pred = to_host(model.forward(imgs).argmax(1))
        for t, p in zip(y, pred):
            conf[t, p] += 1
    per_class = conf.diagonal() / np.clip(conf.sum(1), 1, None)
    order = np.argsort(per_class)
    off = conf.copy(); np.fill_diagonal(off, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(off, axis=None)[::-1][:8], off.shape))[0]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(C), np.sort(per_class))
    ax.set(xlabel="class (sorted)", ylabel="val accuracy", title="Per-class validation accuracy")
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "analysis_per_class_acc.png"), dpi=120)
    plt.close(fig)
    lines = [f"overall val acc: {per_class.mean():.4f} (macro), {conf.diagonal().sum()/conf.sum():.4f} (micro)",
             "", "hardest 8 classes:"]
    for i in order[:8]:
        lines.append(f"  {classes[i]}  acc {per_class[i]:.3f}  (n={conf[i].sum()})")
    lines += ["", "most-confused pairs (true -> predicted):"]
    for t, p in pairs:
        lines.append(f"  {classes[t]} -> {classes[p]}  ({off[t, p]}x)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(_ROOT, "checkpoints", "vit_reg96.npz"))
    ap.add_argument("--data-path", default=os.path.join(_ROOT, "data", "train"))
    ap.add_argument("--n-images", type=int, default=64)
    ap.add_argument("--full-eval", action="store_true", help="per-class val accuracy (slower)")
    args = ap.parse_args()

    os.makedirs(FIG, exist_ok=True)
    print("backend:", backend_name())
    model, cfg, classes, normalize = load_model(args.checkpoint)

    ds = ImageFolderDataset(args.data_path, cfg["image_size"], normalize=normalize, cache=False)
    _, val_idx = stratified_split(ds.labels(), 0.1, seed=0)
    sample = np.stack([ds[i][0] for i in val_idx[:args.n_images]])
    from vit.backend import to_device
    sample = to_device(sample, dtype=np.float32)

    dist, ent, head_dist = attn_distance_entropy(model, cfg, sample)
    plot_dist_entropy(dist, ent, head_dist)
    plot_cls_maps(model, cfg, sample, normalize)
    plot_pos_embed(model)

    md = ["# Model analysis (B5)\n",
          f"Checkpoint: `{os.path.basename(args.checkpoint)}`  ({cfg['depth']} layers, "
          f"{cfg['num_heads']} heads, D={cfg['embed_dim']}, {cfg['image_size']}px)\n",
          "## Attention distance / entropy vs depth",
          "`report/figures/analysis_attn_distance_entropy.png`\n",
          "| layer | mean attn distance | mean entropy |", "|---|---|---|"]
    for i, (d, e) in enumerate(zip(dist, ent), 1):
        md.append(f"| {i} | {d:.3f} | {e:.3f} |")
    md += ["", "## [CLS] attention maps", "`report/figures/analysis_cls_attention.png`\n",
           "## Positional-embedding structure", "`report/figures/analysis_pos_embed.png`\n"]

    if args.full_eval:
        md += ["## Per-class validation accuracy",
               "`report/figures/analysis_per_class_acc.png`\n", "```",
               per_class_eval(model, cfg, classes, normalize, args.data_path), "```"]

    with open(os.path.join(_ROOT, "report", "analysis.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("wrote report/analysis.md and report/figures/analysis_*.png")


if __name__ == "__main__":
    main()
