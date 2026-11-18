"""Generate one image per prompt with the submitted checkpoint.

    bash setup.bash
    python test.py --test-prompts <abs path to csv with id,prompt> --output-dir <abs dir>

Writes <output-dir>/image_<id>.png (256x256) for every row of the CSV and prints per-image timing.
Re-launches itself inside ./.venv (created by setup.bash); uses the GPU when a real kernel launch works,
otherwise the CPU.
"""
import argparse
import os
import sys
import time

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
import csv  # noqa: E402

import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, REPO)
from src.model import Pipeline  # noqa: E402


def read_prompts(path):
    """Rows of (id, prompt). Tolerates a missing header, unquoted commas in prompts and blank lines."""
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for k, rec in enumerate(csv.reader(f)):
            if not rec or not any(c.strip() for c in rec):
                continue
            if k == 0 and (rec[0].strip().lower() == "id" or (len(rec) > 1 and rec[1].strip().lower() == "prompt")):
                continue  # header row
            if len(rec) == 1:  # no id column: number the rows
                rows.append((str(len(rows)), rec[0].strip()))
            else:
                rows.append((rec[0].strip(), ",".join(rec[1:]).strip()))
    return rows


def pick_device():
    if torch.cuda.is_available():
        try:  # a real kernel launch catches driver/arch mismatches that is_available() misses
            x = torch.randn(4, 3, 16, 16, device="cuda")
            torch.nn.functional.conv2d(x, torch.randn(2, 3, 3, 3, device="cuda")).sum().item()
            return torch.device("cuda")
        except Exception as e:
            print(f"WARN: CUDA unusable ({str(e)[:150]}) -> using CPU", file=sys.stderr, flush=True)
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-prompts", required=True, help="absolute path to the prompts CSV (id,prompt)")
    ap.add_argument("--output-dir", required=True, help="directory for image_<id>.png")
    ap.add_argument("--checkpoint", default=os.path.join(REPO, "checkpoints", "final.pt"))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = read_prompts(a.test_prompts)
    os.makedirs(a.output_dir, exist_ok=True)
    print(f"{len(rows)} prompts from {a.test_prompts}", flush=True)
    if not rows:
        return

    dev = pick_device()
    dtype = torch.bfloat16 if dev.type == "cuda" and torch.cuda.is_bf16_supported() else \
        (torch.float16 if dev.type == "cuda" else torch.float32)
    pipe = Pipeline.load(a.checkpoint, dev, dtype)
    kw = dict(pipe.defaults)
    print(f"device {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}), dtype {dtype}, "
          f"sampling {kw}", flush=True)
    pipe.generate(["a flower"], seed=0, **kw)  # warm-up (cuDNN autotuning, allocator)

    times, done = [], 0
    for s in range(0, len(rows), a.batch_size):
        chunk = rows[s:s + a.batch_size]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        try:
            imgs = pipe.generate([p for _, p in chunk], seed=a.seed + s, **kw)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            imgs = [pipe.generate([p], seed=a.seed + s + j, **kw)[0] for j, (_, p) in enumerate(chunk)]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t) / len(chunk))
        for (i, _), im in zip(chunk, imgs):
            Image.fromarray(im).save(os.path.join(a.output_dir, f"image_{i}.png"))
        done += len(chunk)
        print(f"  {done}/{len(rows)}  {times[-1]:.3f} s/image", flush=True)
    print(f"done: {done} images in {a.output_dir}; mean {sum(times) / len(times):.3f} s/image "
          f"(batch {a.batch_size})")


if __name__ == "__main__":
    main()
