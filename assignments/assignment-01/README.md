# Assignment 1 — Vision Transformer from Scratch (GNR650)

A Vision Transformer implemented from scratch: every layer (LayerNorm,
Linear, GELU, multi-head self-attention, AdamW) implements its own
**hand-derived** `forward()` and `backward()` — there is no autodiff
framework and no PyTorch/TensorFlow/JAX anywhere in this repo. Backward
correctness is verified against numerical (finite-difference) gradients in
[`scripts/gradcheck.py`](scripts/gradcheck.py).

All array math is written against a NumPy-compatible API and runs on
**CuPy (GPU)** when it's actually usable, falling back to **NumPy (CPU)**
otherwise, chosen automatically at import time — see
[`src/vit/backend.py`](src/vit/backend.py). CuPy is just an array library
(no NN layers, no autodiff), so this stays within the assignment's "NumPy
and other general-purpose numerical libraries" allowance and the explicit
"CUDA... for numerical computation and performance optimization" permission.

## Status

- [x] Core Component 1 — architecture implemented, gradient-checked,
      smoke-tested, trained on the real dataset on a Prajna A40.
- [x] Regularisation/resolution study: `baseline` (val 0.334, overfit) →
      `reg64` (0.442) → **`reg96` (0.462, submitted model)** → `reg128` (0.414).
- [x] `test.py` defaults to `checkpoints/vit_reg96.npz`; prints accuracy,
      total time, **latency**, throughput, MACs, FLOPs, #params.
- [x] Core Component 2 — capacity sweep (6 runs): capacity helps with sharp
      diminishing returns; depth ~1.9× more FLOP-efficient than width; heads
      irrelevant. `report/results_cc2.md`, `report/figures/cc2_*.png`.
- [x] Core Component 3 — data-scaling sweep (6 runs): steady ~power-law gain
      (`err ∝ N^-0.16`), still rising at 100% (data-limited); uniform vs
      non-uniform sampling makes no measurable difference. `report/results_cc3.md`.
- [x] Model-only latency/throughput benchmark (`scripts/benchmark.py`):
      batch-1 latency is launch-bound (∝ depth), batch-64 throughput ∝ FLOPs.
- [x] **Report** — [`report/report.md`](report/report.md) (every §5 item),
      plus `experiments_log.md`, `analysis.md`, `results_*.md`, `figures/`.
- [x] Sources — [`SOURCES.md`](SOURCES.md).
- [x] Bonus B1 (fused Q/K/V: −11% latency, bit-identical) · B2 (thin MLP: −29%
      FLOPs for −0.2 acc pts) · B4 (accuracy/FLOP leaderboard) · B5 (attention /
      positional-embedding / per-class analysis). B3 (tokenizer) out of scope.

The provided dataset (`data/train.zip`) extracts to a plain ImageFolder
tree `data/train/<wnid>/*.png` — no code change was needed for the layout
itself; the loader already handles `<root>/<class>/*.png`. `train.py` now
decodes+resizes every image once into an in-RAM cache (`ImageFolderDataset(
cache=True)`, threaded) so epochs 2..N don't re-read 50k PNGs off Lustre,
and prints intra-epoch progress (`--log-every`). The 90/10 train/val split
is done in-memory and stratified per class (`stratified_split`,
`val_fraction` in the config) — there is no separate `data/val` directory.

## Repository layout

```
assignment-01/
├── data/                 # put the downloaded dataset zip / extracted folders here (gitignored)
├── configs/
│   └── baseline.json     # model + training hyperparameters
├── src/
│   ├── vit/               # the from-scratch ViT
│   │   ├── backend.py      # xp = CuPy (if usable) else NumPy, + host/device transfer helpers
│   │   ├── layers.py       # Parameter, Module, Linear, LayerNorm, GELU, Dropout
│   │   ├── patch_embed.py  # image tokenizer (non-overlapping patch projection)
│   │   ├── attention.py    # multi-head self-attention (manual backward)
│   │   ├── block.py        # pre-norm Transformer encoder block
│   │   ├── model.py        # VisionTransformer: tokenizer + CLS + pos-emb + blocks + head
│   │   ├── losses.py       # softmax cross-entropy (+ label smoothing)
│   │   ├── optim.py        # AdamW
│   │   └── flops.py        # analytic MACs/FLOPs accounting
│   └── data/               # ImageFolder loader + batching/splitting utilities
├── scripts/
│   ├── gradcheck.py        # numerical gradient check of every backward()
│   └── smoke_test.py       # end-to-end pipeline test on synthetic PNGs
├── checkpoints/            # trained checkpoints (.npz) — required for submission
├── train.py
├── test.py                 # required evaluation entry point
├── setup.bash
└── requirements.txt
```

## Setup

```bash
bash setup.bash
```

Installs NumPy, Pillow (image I/O only), Matplotlib (plots) and tqdm — no
neural-network or autodiff libraries. It also detects an NVIDIA GPU (via
`nvidia-smi`) and *attempts* to install a matching `cupy-cudaXXx` wheel for
GPU acceleration; this step is best-effort and non-fatal — if it fails (no
GPU, offline, no wheel for the local CUDA version, toolkit/driver mismatch,
...) the code transparently uses the NumPy (CPU) backend at runtime. Set
`VIT_DISABLE_CUPY=1` before running `setup.bash`/`train.py`/`test.py` to
force CPU-only regardless of what's installed. `train.py`/`test.py` print
which backend is actually active (`Array backend: ...`) on every run.

## Getting the dataset

1. Download the dataset zip from the course Google Drive folder
   (`Assignments 1`) using your IITB email.
2. Drop the zip (and/or extract it) into [`data/`](data/) — this folder is
   gitignored so the large file never gets committed.
3. Extract it so you end up with an ImageFolder layout, e.g.:
   ```
   data/train/<class_name>/*.png
   data/test/<class_name>/*.png     # if a held-out split is provided
   ```

## Training

```bash
python train.py --data-path data/train --config configs/baseline.json \
    --output checkpoints/vit_baseline.npz
```

Key options:
- `--fraction 0.25 --sampling uniform|nonuniform` — for the Core Component 3
  data-scaling sweep (stratified vs. non-stratified subsampling).
- `--epochs N` — override the epoch count in the config.
- `--override model.depth=8 --override train.lr=1e-4` — repeatable, dotted
  key path, value parsed as JSON (falls back to string). Lets the CC2
  scaling sweep run off one base config.
- `--no-cache` — decode images lazily every epoch instead of caching.

Training prints per-epoch train/val loss & accuracy, saves the
best-val-accuracy checkpoint, and writes a `*_history.json` file (used to
produce the required loss/accuracy plots in the report).

### Configs

| config | input | tokens | notes |
|---|---|---|---|
| `configs/baseline.json` | 64px / 8 | 65 | CC1 reference: no augmentation, dropout 0.1. **Overfits** (train ≫ val). |
| `configs/reg64.json`  | 64px / 8  | 65  | + data augmentation, dropout 0.2, wd 0.1, label smoothing 0.1, early stop. |
| `configs/reg96.json`  | 96px / 8  | 145 | reg64 recipe at higher resolution (finer patch grid). |
| `configs/reg128.json` | 128px / 16| 65  | reg64 recipe, higher-res patches, same sequence length. |

Augmentation is **opt-in** via `train.augment` in the config (train-time
reflect-pad + random crop + horizontal flip + optional random erasing,
applied fresh each epoch on top of the cached decode; see
`src/data/dataset.py` `make_train_transform`). The validation pass and
`test.py` always use the deterministic `make_eval_transform` path, which is
bit-identical to the previous preprocessing.

## Evaluation (required grading procedure)

```bash
bash setup.bash
python test.py --test-path <absolute-path-to-dataset>
```

`test.py` loads `checkpoints/vit_reg96.npz` by default — the best model
from the regularisation/resolution study (96px input, val acc 0.462).
Override with `--checkpoint` to score any other run (e.g.
`checkpoints/vit_baseline.npz`). It runs batched inference over
`<test-path>` (same ImageFolder layout as training) and prints:

- Test-set accuracy
- Total inference time
- Inference throughput
- MACs / FLOPs (analytic, per sample)
- Number of trainable parameters

## Verifying correctness

```bash
python scripts/gradcheck.py     # analytic vs. finite-difference gradients (double precision, forced CPU)
python scripts/smoke_test.py    # trains + evaluates on synthetic data end-to-end (whatever backend is active)
```

Both currently pass; see the "failed design decision" note below and in the
eventual report.

## Architecture (baseline config)

Pre-norm ViT, `configs/baseline.json`: 64×64 input, 8×8 patches (64 tokens +
CLS), embed_dim=192, depth=6, 6 heads, MLP ratio 4, dropout 0.1, AdamW with
cosine LR decay + linear warmup. ~2.7M parameters, ~185M MACs/sample.

Pre-norm (LayerNorm before each sub-layer, not after) was chosen over
post-norm after an early experiment: a post-norm version of this same
architecture produced exploding gradients within the first few epochs at
depth ≥ 4 without a very long warmup, while pre-norm trained stably out of
the box. This is recorded as the "failed design decision" for the report.

## Training on Prajna (the actual run)

```bash
sbatch scripts/train_prajna.slurm                              # baseline.json
sbatch --job-name=vit_reg64  scripts/train_prajna.slurm configs/reg64.json
sbatch --job-name=vit_reg128 --time=24:00:00 scripts/train_prajna.slurm configs/reg128.json
squeue --me
tail -f checkpoints/vit_train.<jobid>.out
```

The slurm script takes the config path as `$1` and derives the checkpoint /
history / job names from its basename (`configs/reg64.json` →
`checkpoints/vit_reg64.npz`). It runs on the `a40` partition, 1 GPU, and
aborts early unless the CuPy GPU backend actually came up.

Notes specific to this cluster, learned the hard way:
- The from-scratch NumPy path is unusably slow on CPU here (~1–2 img/s on
  the shared login node). The job runs on a GPU node with the **CuPy**
  backend (~150–250 img/s for fwd+bwd on an A40) and the batch script
  *aborts* if a working GPU backend didn't come up, rather than crawling.
- **Compute nodes have no outbound network**, so `setup.bash`'s `pip
  install`s can't run in the job — dependencies (incl. `cupy-cuda12x` and
  the `nvidia-*-cu12` runtime wheels) are installed once on the login node
  into the Python on `PATH`, which the compute node shares over `/home`.
- The A40 node driver is **CUDA 12.8**, so the correct wheel is
  `cupy-cuda12x` (not `cupy-cuda13x`, despite the assignment's "CUDA 13.x").

## A heads-up on compute

NumPy (CPU) throughput for the baseline config, measured on this dev
machine (no working CuPy here — see below): **~8–9 samples/s for a
training step (fwd+bwd)**, **~18–19 images/s for inference-only**.
Concretely:
- Inference: comfortably within the 1-hour test-set budget even for
  several thousand test images, even on CPU alone.
- Training: a full run (e.g. 30 epochs over a few thousand images) can take
  hours on CPU. On the actual RTX 5060 machine, `setup.bash` should install
  a working CuPy and these numbers should improve substantially since every
  matmul-heavy op (patch projection, Q/K/V/attention/MLP) runs on the GPU;
  we haven't been able to benchmark that speedup yet (this dev machine's
  CUDA *toolkit* is older than its driver, so CuPy's runtime self-check in
  `backend.py` correctly falls back to CPU here — see that module's
  docstring). Once the real dataset size is known and CuPy is confirmed
  working on the target machine, tune `batch_size`/`epochs`/`image_size`/
  `depth` in `configs/baseline.json` accordingly.

## Honour code

All external resources, papers, and AI-tool usage will be listed in the
final report per the assignment's "Listing down all the sources used"
component.
