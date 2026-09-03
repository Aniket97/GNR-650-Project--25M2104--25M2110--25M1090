#!/usr/bin/env python
"""Train the from-scratch Vision Transformer on an ImageFolder-style
training directory.

Usage:
    python train.py --data-path <path/to/train_dir> [--config configs/baseline.json]
                     [--output checkpoints/vit_baseline.npz] [--fraction 1.0]
                     [--sampling uniform|nonuniform]

Every layer's forward pass and hand-derived backward pass (see src/vit/*.py)
is written against a NumPy-compatible array API; src/vit/backend.py selects
CuPy (GPU) when it's actually usable on this machine and falls back to
NumPy (CPU) otherwise -- see that module's docstring. Set
VIT_DISABLE_CUPY=1 to force CPU.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from vit import VisionTransformer, softmax_cross_entropy, AdamW, flops, backend_name  # noqa: E402
from data import (  # noqa: E402
    ImageFolderDataset,
    DataLoader,
    stratified_split,
    subsample_uniform,
    subsample_nonuniform,
    make_train_transform,
    make_eval_transform,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train ViT-from-scratch")
    p.add_argument("--data-path", required=True, help="Root of training ImageFolder directory")
    p.add_argument("--config", default="configs/baseline.json")
    p.add_argument("--output", default="checkpoints/vit_baseline.npz")
    p.add_argument("--epochs", type=int, default=None, help="Override config epochs")
    p.add_argument("--fraction", type=float, default=1.0, help="Fraction of training data to use (data-scaling experiments)")
    p.add_argument("--sampling", choices=["uniform", "nonuniform"], default="uniform")
    p.add_argument("--history-out", default=None, help="Where to write per-epoch metrics as JSON")
    p.add_argument("--no-cache", action="store_true",
                   help="Disable the in-RAM image cache (decode lazily every epoch instead)")
    p.add_argument("--log-every", type=int, default=50,
                   help="Print an intra-epoch progress line every N steps (0 to disable)")
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                   help="Override a config entry, e.g. --override model.depth=8 "
                        "--override train.lr=1e-4 (repeatable; value parsed as JSON, "
                        "falling back to string). Handy for the CC2 scaling sweep.")
    return p.parse_args()


def apply_overrides(cfg, overrides):
    """Apply `section.key=value` (or `key=value` at top level) strings onto cfg in place."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--override expects KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
        print(f"  override: {key} = {value!r}")
    return cfg


def lr_at(step, steps_per_epoch, warmup_epochs, total_epochs, base_lr):
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * base_lr * (1 + np.cos(np.pi * progress))


def run_epoch(model, loader, optimizer, label_smoothing, train=True, lr_schedule=None,
              step_offset=0, log_every=0, tag=""):
    if train:
        model.train()
    else:
        model.eval()

    n_steps = len(loader)
    total_loss, total_acc, n_batches, n_samples = 0.0, 0.0, 0, 0
    t0 = time.time()
    for i, (imgs, labels) in enumerate(loader):
        logits = model.forward(imgs)
        loss, dlogits, acc = softmax_cross_entropy(logits, labels, label_smoothing)

        if train:
            if lr_schedule is not None:
                optimizer.set_lr(lr_schedule(step_offset + i))
            optimizer.zero_grad()
            model.backward(dlogits)
            optimizer.step()

        bs = imgs.shape[0]
        total_loss += loss * bs
        total_acc += acc * bs
        n_samples += bs
        n_batches += 1

        if log_every and (i + 1) % log_every == 0:
            rate = n_samples / max(1e-9, time.time() - t0)
            print(
                f"  [{tag}] step {i+1:4d}/{n_steps} | "
                f"loss {total_loss/n_samples:.4f} acc {total_acc/n_samples:.4f} | "
                f"{rate:.1f} img/s",
                flush=True,
            )

    return total_loss / n_samples, total_acc / n_samples


def main():
    args = parse_args()
    print(f"Array backend: {backend_name()}")
    with open(args.config) as f:
        cfg = json.load(f)

    if args.override:
        print("Config overrides:")
        apply_overrides(cfg, args.override)

    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs

    np.random.seed(train_cfg.get("seed", 0))

    normalize = train_cfg.get("normalize", "imagenet")
    image_size = model_cfg["image_size"]
    full_ds = ImageFolderDataset(
        args.data_path,
        image_size,
        normalize=normalize,
        cache=not args.no_cache,
    )
    labels = full_ds.labels()
    print(f"Found {len(full_ds)} images across {len(full_ds.classes)} classes.")
    print(f"Classes: {full_ds.classes}")

    train_idx, val_idx = stratified_split(labels, train_cfg.get("val_fraction", 0.1), seed=train_cfg.get("seed", 0))

    if args.fraction < 1.0:
        sampler = subsample_uniform if args.sampling == "uniform" else subsample_nonuniform
        train_idx = sampler(train_idx, labels, args.fraction, seed=train_cfg.get("seed", 0))
        print(f"Data-scaling: using {args.sampling} sample of {args.fraction*100:.0f}% -> {len(train_idx)} training images")

    print(f"Train/val split (stratified, val_fraction="
          f"{train_cfg.get('val_fraction', 0.1)}): {len(train_idx)} train / {len(val_idx)} val")

    # Augmented view for training, deterministic view for validation -- both
    # share full_ds's decoded (uint8) cache, so augmentation is re-rolled
    # every epoch without re-decoding. Augmentation is opt-in via the config
    # so configs/baseline.json and the smoke test are unaffected.
    augment = bool(train_cfg.get("augment", False))
    if augment:
        train_tf = make_train_transform(
            image_size, normalize=normalize,
            pad=train_cfg.get("crop_pad"),
            hflip=train_cfg.get("hflip", True),
            random_erase=train_cfg.get("random_erase", 0.25),
        )
        train_ds = full_ds.view(train_tf)
        print(f"Augmentation: reflect-pad+crop (pad={train_cfg.get('crop_pad') or max(1, image_size // 8)}), "
              f"hflip={train_cfg.get('hflip', True)}, random_erase={train_cfg.get('random_erase', 0.25)}")
    else:
        train_ds = full_ds.view(make_eval_transform(normalize))
        print("Augmentation: none")
    val_ds = full_ds.view(make_eval_transform(normalize))

    num_workers = int(train_cfg.get("num_workers", 8 if augment else 0))
    train_loader = DataLoader(train_ds, batch_size=train_cfg["batch_size"], shuffle=True,
                              seed=train_cfg.get("seed", 0), indices=train_idx, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=train_cfg["batch_size"], shuffle=False,
                            indices=val_idx, num_workers=num_workers)

    model_cfg = dict(model_cfg)
    model_cfg["num_classes"] = len(full_ds.classes)
    model = VisionTransformer(**model_cfg)
    n_params = model.num_parameters()
    macs_info = flops.count_macs(model.config, batch_size=1)
    print(f"Model parameters: {n_params:,}")
    print(flops.format_flops_report(model.config, batch_size=train_cfg["batch_size"]))

    optimizer = AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg.get("weight_decay", 0.0))

    steps_per_epoch = len(train_loader)
    epochs = train_cfg["epochs"]
    warmup_epochs = train_cfg.get("warmup_epochs", 0)
    base_lr = train_cfg["lr"]
    label_smoothing = train_cfg.get("label_smoothing", 0.0)
    patience = int(train_cfg.get("early_stop_patience", 0))  # 0 => disabled

    print(
        f"Regularization: dropout={model_cfg.get('dropout')} "
        f"emb_dropout={model_cfg.get('emb_dropout')} weight_decay={train_cfg.get('weight_decay', 0.0)} "
        f"label_smoothing={label_smoothing} | epochs={epochs} warmup={warmup_epochs} "
        f"lr={base_lr} early_stop_patience={patience or 'off'}"
    )

    def schedule(step):
        return lr_at(step, steps_per_epoch, warmup_epochs, epochs, base_lr)

    history = {
        "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "epoch_time_s": [],
        # run metadata so scripts/collect_results.py needs no side bookkeeping
        "model_config": model.config,
        "train_config": train_cfg,
        "params": n_params,
        "macs_per_sample": macs_info["macs_per_sample"],
        "flops_per_sample": macs_info["flops_per_sample"],
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "fraction": args.fraction,
        "sampling": args.sampling,
        "augment": augment,
    }
    best_val_acc = -1.0
    best_epoch = 0
    epochs_since_best = 0

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    total_train_start = time.time()
    for epoch in range(epochs):
        t0 = time.time()
        train_loss, train_acc = run_epoch(
            model, train_loader, optimizer, label_smoothing,
            train=True, lr_schedule=schedule, step_offset=epoch * steps_per_epoch,
            log_every=args.log_every, tag=f"ep{epoch+1}",
        )
        val_loss, val_acc = run_epoch(model, val_loader, optimizer, label_smoothing, train=False)
        dt = time.time() - t0

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["epoch_time_s"].append(dt)

        print(
            f"Epoch {epoch+1:3d}/{epochs} | "
            f"train_loss {train_loss:.4f} train_acc {train_acc:.4f} | "
            f"val_loss {val_loss:.4f} val_acc {val_acc:.4f} | "
            f"{dt:.1f}s"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            epochs_since_best = 0
            save_checkpoint(model, args.output, full_ds.classes, train_cfg)
        else:
            epochs_since_best += 1

        if patience and epochs_since_best >= patience:
            print(f"Early stop: no val_acc improvement for {patience} epochs "
                  f"(best {best_val_acc:.4f} @ epoch {best_epoch}).")
            break

    total_train_time = time.time() - total_train_start
    print(f"Total training time: {total_train_time:.1f}s. "
          f"Best val acc: {best_val_acc:.4f} @ epoch {best_epoch}")
    print(f"Checkpoint saved to {args.output}")

    history["total_train_time_s"] = total_train_time
    history["best_val_acc"] = best_val_acc
    history["best_epoch"] = best_epoch
    history_path = args.history_out or (os.path.splitext(args.output)[0] + "_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to {history_path}")


def save_checkpoint(model, path, classes, train_cfg):
    state = model.state_dict()
    meta = {
        "model_config": json.dumps(model.config),
        "classes": json.dumps(classes),
        "normalize": train_cfg.get("normalize", "imagenet"),
    }
    np.savez(path, **state, **{f"__meta__{k}": v for k, v in meta.items()})


if __name__ == "__main__":
    main()
