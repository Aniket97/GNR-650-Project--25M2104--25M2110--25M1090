#!/usr/bin/env python
"""Build a stand-in "test" ImageFolder from the training data.

The real hidden test set is unavailable; this samples ~1/3 of the training
images per class (matching the assignment's "approximately one third the
size of the training dataset") into a directory of symlinks with the exact
same layout the grader uses:

    <out>/<class_name>/*.png

It exists only to check that `test.py` runs end-to-end and comfortably
within the 1-hour inference budget -- NOT to measure real accuracy (these
images were seen during training). Use the held-out validation split for
any real performance number.

Usage:
    python scripts/make_fake_test.py \
        --train data/train --out data/fake_test --per-class 167 [--copy]
"""
import argparse
import os
import random
import shutil

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/train")
    p.add_argument("--out", default="data/fake_test")
    p.add_argument("--per-class", type=int, default=167,
                   help="images to sample per class (~1/3 of 500)")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--copy", action="store_true",
                   help="copy files instead of symlinking")
    args = p.parse_args()

    rng = random.Random(args.seed)
    train_root = os.path.abspath(args.train)
    out_root = os.path.abspath(args.out)

    if os.path.exists(out_root):
        shutil.rmtree(out_root)
    os.makedirs(out_root)

    classes = sorted(d for d in os.listdir(train_root)
                     if os.path.isdir(os.path.join(train_root, d)))
    total = 0
    for c in classes:
        src_dir = os.path.join(train_root, c)
        files = sorted(f for f in os.listdir(src_dir)
                       if os.path.splitext(f)[1].lower() in IMG_EXTS)
        pick = files if args.per_class >= len(files) else rng.sample(files, args.per_class)
        dst_dir = os.path.join(out_root, c)
        os.makedirs(dst_dir)
        for f in pick:
            src = os.path.join(src_dir, f)
            dst = os.path.join(dst_dir, f)
            if args.copy:
                shutil.copy2(src, dst)
            else:
                os.symlink(src, dst)
        total += len(pick)

    print(f"Wrote {total} images across {len(classes)} classes to {out_root}")
    print(f"({'copies' if args.copy else 'symlinks'} into {train_root})")


if __name__ == "__main__":
    main()
