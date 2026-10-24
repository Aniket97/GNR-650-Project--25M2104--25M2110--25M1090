"""Build uint8 caches of the unlabelled and labelled sets (run through sbatch, not on the login node)."""
import argparse, os, sys, glob, json
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_image, CACHE_SIZE
SIZE = CACHE_SIZE


def _load(p):
    try:
        return load_image(p, SIZE)
    except Exception as e:  # corrupt file -> zeros, reported
        print("BAD", p, e, flush=True)
        return np.zeros((SIZE, SIZE, 3), np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--size", type=int, default=CACHE_SIZE)
    a = ap.parse_args()
    global SIZE
    SIZE = a.size
    os.makedirs(a.out, exist_ok=True)
    un = sorted(glob.glob(os.path.join(a.data, "unlabelled_data", "*.png")))
    lab, y = [], []
    classes = sorted(d for d in os.listdir(os.path.join(a.data, "labelled_data")))
    for ci, c in enumerate(classes):
        for f in sorted(glob.glob(os.path.join(a.data, "labelled_data", c, "*.png"))):
            lab.append(f); y.append(ci)
    print(len(un), "unlabelled;", len(lab), "labelled;", len(classes), "classes", flush=True)
    with Pool(a.workers) as pool:
        xl = np.stack(pool.map(_load, lab, chunksize=8))
        np.save(os.path.join(a.out, "lab_x.npy"), xl)
        np.save(os.path.join(a.out, "lab_y.npy"), np.array(y, np.int64))
        json.dump({"classes": classes, "files": lab}, open(os.path.join(a.out, "lab_meta.json"), "w"))
        xu = np.stack(pool.map(_load, un, chunksize=16))
        np.save(os.path.join(a.out, "unlab_x.npy"), xu)
        json.dump({"files": un}, open(os.path.join(a.out, "unlab_meta.json"), "w"))
    print("done", xu.shape, xl.shape, flush=True)


if __name__ == "__main__":
    main()
