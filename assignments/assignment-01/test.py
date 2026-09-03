#!/usr/bin/env python
"""Evaluation entry point required by the assignment:

    bash setup.bash
    python test.py --test-path <absolute-path-to-dataset>

Loads the committed checkpoint, runs inference over the held-out test set
(an ImageFolder directory: <test-path>/<class_name>/*.png), and prints the
required metrics: test accuracy, total inference time, inference
throughput, MACs, FLOPs, and the number of trainable parameters.

No manual source-code edits should be required to run this script; the
checkpoint path defaults to checkpoints/vit_reg96.npz (relative to this
file -- the best model from the regularisation/resolution study) and can
be overridden with --checkpoint if needed.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, "src"))

from vit import VisionTransformer, flops, backend_name  # noqa: E402
from vit.backend import to_host  # noqa: E402
from data import ImageFolderDataset, DataLoader  # noqa: E402

DEFAULT_CHECKPOINT = os.path.join(_THIS_DIR, "checkpoints", "vit_reg96.npz")


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate ViT-from-scratch on a held-out test set")
    p.add_argument("--test-path", required=True, help="Absolute path to the test ImageFolder directory")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Path to a .npz checkpoint saved by train.py")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=min(8, (os.cpu_count() or 4)),
                   help="threads for parallel image decode (image load, not model compute, "
                        "dominates wall time otherwise)")
    p.add_argument("--no-fused-qkv", dest="fused_qkv", action="store_false",
                   help="disable the fused Q/K/V projection (default on; bit-identical, "
                        "~10%% faster single-sample)")
    return p.parse_args()


def load_checkpoint(path, fused_qkv=True):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Checkpoint not found at '{path}'. Train a model first with train.py, "
            f"or pass --checkpoint <path> to point at a committed checkpoint."
        )
    npz = np.load(path, allow_pickle=False)
    model_config = json.loads(str(npz["__meta__model_config"]))
    classes = json.loads(str(npz["__meta__classes"]))
    normalize = str(npz["__meta__normalize"]) if "__meta__normalize" in npz else "imagenet"

    # Fused Q/K/V is a launch-count optimisation that is bit-identical to the
    # trained (split) model; `load_state_dict` converts the checkpoint. It
    # trims ~10% off single-sample latency, so it is on by default here.
    model_config["fused_qkv"] = fused_qkv
    model = VisionTransformer(**model_config)
    state = {k: npz[k] for k in npz.files if not k.startswith("__meta__")}
    model.load_state_dict(state)
    return model, classes, normalize


def main():
    args = parse_args()
    print(f"Array backend: {backend_name()}")

    model, classes, normalize = load_checkpoint(args.checkpoint, fused_qkv=args.fused_qkv)
    model.eval()

    test_ds = ImageFolderDataset(
        args.test_path,
        model.config["image_size"],
        normalize=normalize,
        classes=classes,
        class_to_idx={c: i for i, c in enumerate(classes)},
    )
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)

    n_correct = 0
    n_total = 0

    t_start = time.time()
    for imgs, labels in loader:
        logits = model.forward(imgs)
        preds = logits.argmax(axis=1)
        # to_host() forces the device->host copy to complete, which also
        # synchronizes any pending GPU kernels -- so this timing loop
        # reflects real (not merely "queued") compute time under CuPy.
        preds = to_host(preds)
        n_correct += int((preds == labels).sum())
        n_total += imgs.shape[0]
    t_total = time.time() - t_start

    accuracy = n_correct / max(1, n_total)
    throughput = n_total / t_total if t_total > 0 else float("inf")
    latency_ms = (t_total / n_total * 1000.0) if n_total else float("nan")

    macs_info = flops.count_macs(model.config, batch_size=1)
    num_params = model.num_parameters()

    print("=" * 60)
    print("Test-set evaluation results")
    print("=" * 60)
    print(f"Test samples:            {n_total}")
    print(f"Test-set accuracy:       {accuracy:.4f} ({n_correct}/{n_total})")
    print(f"Total inference time:    {t_total:.4f} s")
    print(f"Inference latency (per image): {latency_ms:.3f} ms")
    print(f"Inference throughput:    {throughput:.2f} images/s")
    print(f"MACs (per sample):       {macs_info['macs_per_sample']:,}")
    print(f"FLOPs (per sample):      {macs_info['flops_per_sample']:,}")
    print(f"Number of trainable parameters: {num_params:,}")
    print("=" * 60)


if __name__ == "__main__":
    main()
