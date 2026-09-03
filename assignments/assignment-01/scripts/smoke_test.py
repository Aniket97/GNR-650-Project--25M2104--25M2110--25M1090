#!/usr/bin/env python
"""End-to-end smoke test: generates a tiny synthetic ImageFolder dataset
(random-colored PNGs in a few class folders), then runs train.py and
test.py against it exactly as the grader would, to confirm the whole
pipeline (data loading -> training -> checkpoint -> inference -> metric
printing) works before the real dataset arrives.

Run: python scripts/smoke_test.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS_DIR)

CLASSES = ["class_a", "class_b", "class_c"]
IMG_SIZE = 32
N_PER_CLASS_TRAIN = 24
N_PER_CLASS_TEST = 8


def make_imagefolder(root, n_per_class, seed):
    rng = np.random.RandomState(seed)
    for ci, c in enumerate(CLASSES):
        cdir = os.path.join(root, c)
        os.makedirs(cdir, exist_ok=True)
        base_color = np.array([(ci * 80) % 256, (ci * 50 + 40) % 256, (ci * 30 + 90) % 256])
        for i in range(n_per_class):
            noise = rng.randint(-20, 20, size=(IMG_SIZE, IMG_SIZE, 3))
            arr = np.clip(base_color[None, None, :] + noise, 0, 255).astype(np.uint8)
            Image.fromarray(arr, mode="RGB").save(os.path.join(cdir, f"{c}_{i:03d}.png"))


def main():
    tmp = tempfile.mkdtemp(prefix="vit_smoke_")
    try:
        train_dir = os.path.join(tmp, "train")
        test_dir = os.path.join(tmp, "test")
        make_imagefolder(train_dir, N_PER_CLASS_TRAIN, seed=0)
        make_imagefolder(test_dir, N_PER_CLASS_TEST, seed=1)
        print(f"Synthetic dataset created at {tmp}")

        tiny_config = {
            "model": {
                "image_size": IMG_SIZE,
                "patch_size": 8,
                "in_channels": 3,
                "embed_dim": 32,
                "depth": 2,
                "num_heads": 2,
                "mlp_ratio": 2.0,
                "dropout": 0.0,
                "emb_dropout": 0.0,
            },
            "train": {
                "batch_size": 8,
                "epochs": 3,
                "lr": 3e-3,
                "weight_decay": 0.01,
                "val_fraction": 0.2,
                "warmup_epochs": 0,
                "seed": 0,
                "normalize": "imagenet",
                "label_smoothing": 0.0,
            },
        }
        config_path = os.path.join(tmp, "tiny_config.json")
        with open(config_path, "w") as f:
            json.dump(tiny_config, f)

        checkpoint_path = os.path.join(tmp, "smoke_ckpt.npz")

        print("\n=== Running train.py ===")
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "train.py"),
             "--data-path", train_dir,
             "--config", config_path,
             "--output", checkpoint_path],
            cwd=ROOT, check=True,
        )

        print("\n=== Running test.py ===")
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "test.py"),
             "--test-path", test_dir,
             "--checkpoint", checkpoint_path],
            cwd=ROOT, check=True,
        )

        print("\nSmoke test PASSED.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
