#!/usr/bin/env python
"""Generate the report figures from checkpoints/*_history.json.

Writes PNGs to report/figures/:
  curves_<run>.png          train/val loss + accuracy vs epoch (every run)
  cc2_acc_vs_params.png      best val acc vs #params
  cc2_acc_vs_flops.png       best val acc vs FLOPs/img
  cc2_acc_vs_latency.png     best val acc vs measured latency (needs report/benchmark.csv)
  cc2_efficiency.png         val acc per GFLOP (bar)
  cc3_acc_vs_fraction.png    best val acc vs data fraction, uniform vs non-uniform
  cc3_scaling_law.png        log-log val error vs N_train + power-law fit (exponent)
"""
import csv
import glob
import json
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS)
sys.path.insert(0, os.path.join(_ROOT, "src"))
from vit import VisionTransformer, flops  # noqa: E402

CKPT = os.path.join(_ROOT, "checkpoints")
FIG = os.path.join(_ROOT, "report", "figures")


def _guess_cfg(name):
    base = name[4:] if name.startswith("vit_") else name
    p = os.path.join(_ROOT, "configs", f"{base}.json")
    if os.path.exists(p):
        mc = dict(json.load(open(p))["model"]); mc.setdefault("num_classes", 100)
        return mc
    return None


def load():
    runs = {}
    for path in sorted(glob.glob(os.path.join(CKPT, "*_history.json"))):
        h = json.load(open(path))
        name = os.path.basename(path).replace("_history.json", "")
        cfg = h.get("model_config") or _guess_cfg(name) or {}
        params = h.get("params")
        macs = h.get("macs_per_sample")
        flps = h.get("flops_per_sample")
        if cfg and flps is None:
            m = flops.count_macs(cfg, 1)
            macs, flps = m["macs_per_sample"], m["flops_per_sample"]
            params = params or VisionTransformer(**cfg).num_parameters()
        va = h.get("val_acc", [])
        h.update(name=name, cfg=cfg, params=params, macs=macs, flops=flps,
                 best_val=h.get("best_val_acc", max(va) if va else None))
        runs[name] = h
    return runs


def curves(h):
    ep = np.arange(1, len(h["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, h["train_loss"], label="train")
    ax[0].plot(ep, h["val_loss"], label="val")
    ax[0].set(title=f"{h['name']} — loss", xlabel="epoch", ylabel="loss")
    ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, h["train_acc"], label="train")
    ax[1].plot(ep, h["val_acc"], label="val")
    ax[1].set(title=f"{h['name']} — accuracy", xlabel="epoch", ylabel="accuracy")
    ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"curves_{h['name']}.png"), dpi=120)
    plt.close(fig)


def scatter(runs, xkey, xlabel, fname, logx=False):
    pts = [(r[xkey], r["best_val"], r["name"]) for r in runs if r.get(xkey) and r.get("best_val")]
    if len(pts) < 2:
        return
    pts.sort()
    xs, ys, ns = zip(*pts)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, ys, "o-")
    for x, y, n in pts:
        ax.annotate(n.replace("cc2_", "").replace("vit_", ""), (x, y),
                    textcoords="offset points", xytext=(4, 4), fontsize=8)
    if logx:
        ax.set_xscale("log")
    ax.set(xlabel=xlabel, ylabel="best val accuracy", title=f"CC2: val acc vs {xlabel}")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fname), dpi=120); plt.close(fig)


def cc2_plots(runs):
    grp = [r for r in runs.values() if r["name"].startswith("cc2_")]
    if "vit_reg96" in runs:
        grp = grp + [dict(runs["vit_reg96"], name="reg96")]
    if not grp:
        return
    scatter(grp, "params", "# parameters", "cc2_acc_vs_params.png", logx=True)
    scatter(grp, "flops", "FLOPs / image", "cc2_acc_vs_flops.png", logx=True)

    # latency from benchmark.csv if available
    csvp = os.path.join(_ROOT, "report", "benchmark.csv")
    if os.path.exists(csvp):
        lat = {row["name"]: float(row["latency_ms_mean"]) for row in csv.DictReader(open(csvp))}
        for r in grp:
            key = r["name"] if r["name"] in lat else ("vit_reg96" if r["name"] == "reg96" else None)
            r["latency_ms"] = lat.get(key)
        scatter(grp, "latency_ms", "latency (ms/img)", "cc2_acc_vs_latency.png")

    eff = [(r["name"].replace("cc2_", ""), r["best_val"] / (r["flops"] / 1e9))
           for r in grp if r.get("flops") and r.get("best_val")]
    if eff:
        eff.sort(key=lambda t: -t[1])
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar([e[0] for e in eff], [e[1] for e in eff])
        ax.set(ylabel="val acc per GFLOP", title="CC2: accuracy-efficiency")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=.3, axis="y")
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "cc2_efficiency.png"), dpi=120); plt.close(fig)


def cc3_plots(runs):
    grp = [r for r in runs.values() if r["name"].startswith("cc3_")]
    # budget-matched 100% / uniform point: cc2_centre (reg96 config, full data,
    # same 30-epoch cap as the CC3 runs). vit_reg96 (48 epochs) is off-budget.
    if "cc2_centre" in runs:
        r = dict(runs["cc2_centre"]); r["fraction"] = 1.0; r["sampling"] = "uniform"
        grp = grp + [r]
    if not grp:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for samp, mk in (("uniform", "o-"), ("nonuniform", "s--")):
        pts = sorted((r["fraction"], r["best_val"]) for r in grp
                     if r.get("sampling") == samp and r.get("best_val"))
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, mk, label=samp)
    if "vit_reg96" in runs:  # off-budget reference
        ax.plot([1.0], [runs["vit_reg96"]["best_val"]], "*", ms=12,
                label="reg96 (48 ep, submitted)")
    ax.set_xscale("log")
    ax.set(xlabel="training-data fraction", ylabel="best val accuracy",
           title="CC3: data scaling (30-epoch budget)")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "cc3_acc_vs_fraction.png"), dpi=120); plt.close(fig)

    # power-law fit on the uniform arm: err = a * N^(-b)
    pts = sorted((r.get("n_train"), 1.0 - r["best_val"]) for r in grp
                 if r.get("sampling") == "uniform" and r.get("n_train") and r.get("best_val"))
    if len(pts) >= 3:
        N = np.array([p[0] for p in pts], float)
        E = np.array([p[1] for p in pts], float)
        b, loga = np.polyfit(np.log(N), np.log(E), 1)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.loglog(N, E, "o", label="val error")
        xs = np.linspace(N.min(), N.max(), 50)
        ax.loglog(xs, np.exp(loga) * xs ** b, "-",
                  label=f"fit: err ∝ N^{b:.3f}")
        ax.set(xlabel="# training images", ylabel="val error (1 − acc)",
               title="CC3: empirical scaling law (uniform)")
        ax.legend(); ax.grid(alpha=.3, which="both")
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "cc3_scaling_law.png"), dpi=120); plt.close(fig)
        print(f"CC3 scaling-law exponent (val error ∝ N^b): b = {b:.3f}")


def bonus_plots(runs):
    """B2 accuracy-vs-FLOPs Pareto: bonus_* + cc2_* + reg96 at the matched
    30-epoch budget (reg96's own 48-epoch point shown as a reference star)."""
    pts = []
    for r in runs.values():
        n = r["name"]
        if n.startswith("bonus_") or n == "cc2_centre" or n.startswith("cc2_"):
            if r.get("flops") and r.get("best_val"):
                pts.append((r["flops"] / 1e9, r["best_val"], n.replace("cc2_", "").replace("bonus_", "")))
    if len(pts) < 3:
        return
    pts.sort()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    ax.scatter(xs, ys, s=40, zorder=3)
    for x, y, nm in pts:
        ax.annotate(nm, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    # Pareto front (max accuracy at <= FLOPs)
    front, best = [], -1
    for x, y, nm in pts:
        if y > best:
            front.append((x, y)); best = y
    ax.plot([p[0] for p in front], [p[1] for p in front], "r--", lw=1.5, label="Pareto front")
    if "vit_reg96" in runs:
        ax.scatter([runs["vit_reg96"]["flops"] / 1e9], [runs["vit_reg96"]["best_val"]],
                   marker="*", s=220, c="gold", edgecolors="k", zorder=4,
                   label="reg96 (48 ep, submitted)")
    ax.set(xlabel="FLOPs / image (G)", ylabel="best val accuracy",
           title="B2: accuracy vs compute (30-epoch budget)")
    ax.set_xscale("log"); ax.grid(alpha=.3, which="both"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "bonus_pareto.png"), dpi=120); plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    runs = load()
    for h in runs.values():
        if h.get("train_loss"):
            curves(h)
    cc2_plots(runs)
    cc3_plots(runs)
    bonus_plots(runs)
    print(f"figures -> {FIG}  ({len(os.listdir(FIG))} files)")


if __name__ == "__main__":
    main()
