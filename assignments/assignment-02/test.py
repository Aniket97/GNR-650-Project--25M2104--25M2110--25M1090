"""Usage: python test.py --test-csv <abs path to csv with id,file_path> --output-path <abs dir>
Writes <output-path>/predictions.csv with columns id,file_path,label (label==K=50 -> Unknown).

Robustness: re-execs into ./.venv (made by setup.bash); GPU is self-tested and the CPU is used if CUDA is
unusable; if worker processes fail it retries single-process; as a very last resort it still writes a CSV."""
import argparse, os, sys, time, traceback

REPO = os.path.dirname(os.path.abspath(__file__))


def _ensure_env():
    venv = os.path.join(REPO, ".venv")
    py = os.path.join(venv, "bin", "python")
    inside = os.path.realpath(sys.prefix) == os.path.realpath(venv)
    if os.path.exists(py) and not inside and os.environ.get("GNR_REEXEC") != "1":
        os.environ["GNR_REEXEC"] = "1"
        try:
            os.execv(py, [py] + sys.argv)
        except OSError as e:
            print(f"WARN: could not re-exec into {py}: {e}", file=sys.stderr)
    try:
        import torch  # noqa: F401
    except ImportError:
        sys.exit("ERROR: torch is not installed - run `bash setup.bash` first")


_ensure_env()
import csv
import numpy as np
import torch

sys.path.insert(0, REPO)
from src.data import load_image

N_CLASSES = 50


class ImgDS(torch.utils.data.Dataset):
    def __init__(self, paths, size):
        self.paths, self.size = paths, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            return torch.from_numpy(load_image(self.paths[i], self.size))
        except Exception as e:  # unreadable file: still emit a prediction row
            print(f"WARN cannot read {self.paths[i]}: {e}", file=sys.stderr, flush=True)
            return torch.full((self.size, self.size, 3), 128, dtype=torch.uint8)


def pick_device():
    if torch.cuda.is_available():
        try:  # real kernel launch: catches driver/arch mismatches that is_available() does not
            x = torch.randn(4, 3, 16, 16, device="cuda")
            torch.nn.functional.conv2d(x, torch.randn(2, 3, 3, 3, device="cuda")).sum().item()
            return torch.device("cuda")
        except Exception as e:
            print(f"WARN: CUDA unusable ({str(e)[:150]}) -> using CPU", file=sys.stderr, flush=True)
    return torch.device("cpu")


def run(paths, bundle, dev, workers, bs):
    from src.infer import Predictor
    pred = Predictor(bundle, dev)
    dl = torch.utils.data.DataLoader(ImgDS(paths, pred.cache_size), batch_size=bs, shuffle=False, num_workers=workers,
                                     pin_memory=dev.type == "cuda")
    out = []
    for x in dl:
        out.append(pred.predict(x.to(dev)))
    return torch.cat(out).tolist() if out else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--output-path", required=True)
    ap.add_argument("--bundle", default=os.path.join(REPO, "checkpoints", "final.pt"))
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args()
    t0 = time.time()
    with open(a.test_csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    paths = [r["file_path"] for r in rows]
    ids = [r["id"] if r.get("id", "") != "" else str(i) for i, r in enumerate(rows)]

    labels, dev = None, pick_device()
    attempts = [(dev, a.workers), (dev, 0)] + ([(torch.device("cpu"), 0)] if dev.type == "cuda" else [])
    for d, w in attempts:
        bs = a.batch_size or (256 if d.type == "cuda" else 64)
        try:
            labels = run(paths, a.bundle, d, w, bs)
            dev = d
            break
        except Exception:
            print(f"WARN: inference failed on {d} with {w} workers:\n{traceback.format_exc()}", file=sys.stderr, flush=True)
    if labels is None:
        print("ERROR: all inference attempts failed; writing all-Unknown predictions so a CSV exists", file=sys.stderr)
        labels = [N_CLASSES] * len(paths)

    os.makedirs(a.output_path, exist_ok=True)
    dst = os.path.join(a.output_path, "predictions.csv")
    with open(dst, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "file_path", "label"])
        for i, p, l in zip(ids, paths, labels):
            w.writerow([i, p, int(l)])
    print(f"wrote {dst} ({len(labels)} rows) in {time.time() - t0:.1f}s on {dev}")


if __name__ == "__main__":
    main()
