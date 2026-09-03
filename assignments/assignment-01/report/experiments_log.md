# Experiment & failure log — from-scratch ViT (GNR650 Assignment 1)

Working notes for the technical report: everything we tried, what broke, why it
broke, and how we responded. Numbers are from runs on a single NVIDIA A40 (Prajna
`a40` partition), CuPy array backend, dataset = 100 classes × 500 images (45,000
train / 5,000 stratified-held-out val).

---

## 0. Results at a glance

| Run | Input / patch | Token grid | Tokens | Params | MACs / img | Epochs (best) | **Best val acc** | Final train acc | train−val gap | Wall time |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|
| `baseline` | 64 / 8 | 8×8 | 65 | 2.74 M | 184.6 M | 30 (17) | 0.334 | 0.871 | 0.54 | 90 min |
| `reg64` | 64 / 8 | 8×8 | 65 | 2.74 M | 184.6 M | 60→48 (48) | 0.442 | 0.659 | 0.22 | 194 min |
| `reg96` | 96 / 8 | 12×12 | 145 | 2.75 M | 438.6 M | 48 (38) | **0.462** | 0.667 | 0.21 | 295 min |
| `reg128` | 128 / 16 | 8×8 | 65 | 2.85 M | 191.7 M | 45 (35) | 0.414 | 0.544 | 0.13 | 153 min |

`baseline` = `configs/baseline.json` (dropout 0.1, no augmentation).
`regNN` = `configs/regNN.json` (augmentation on, dropout 0.2, weight-decay 0.1,
label-smoothing 0.1, early stopping on val accuracy).

Full per-epoch curves: `checkpoints/vit_<run>_history.json`.

---

## 1. Infrastructure failures (environment / setup)

### 1.1 The from-scratch NumPy path is unusably slow on CPU
**Symptom.** A single baseline training step (forward + hand-written backward,
batch 64) ran at ~1.7 images/s on the shared login node — a full 30-epoch run
over 45 k images would take ~9 days.
**Why.** No autodiff / fused kernels; every op is an explicit NumPy call. The
login node is also heavily shared (load average ~15–17 on 32 cores) and its
OpenBLAS falls back to generic `Haswell` kernels.
**Mitigation.** All real training runs go through SLURM to an A40 GPU node using
the **CuPy** array backend (`src/vit/backend.py`) — a drop-in NumPy-API array
library with no NN layers and no autodiff, so it stays inside the assignment's
"NumPy and other general-purpose numerical libraries" allowance and the explicit
CUDA permission. Every `forward()` / `backward()` formula is unchanged; only the
array engine differs. GPU throughput for the baseline config is ~260 img/s
fwd+bwd (~150× the login node).

### 1.2 Compute nodes have no outbound network
**Symptom.** `bash setup.bash` inside the job hung on `pip install`, retrying
with DNS errors (`Name or service not known`).
**Why.** The `a40` compute nodes are firewalled off the internet; only the login
nodes can reach PyPI.
**Mitigation.** All wheels (NumPy, Pillow, tqdm, matplotlib, CuPy, the NVIDIA
CUDA runtime wheels) are installed **once on the login node** into the Python on
`PATH`; that environment lives on `/home`, which the compute nodes mount, so it
carries over. `scripts/train_prajna.slurm` no longer runs `pip` at all — it only
import-checks and prints versions, and is non-fatal if something is missing.

### 1.3 Wrong CuPy CUDA series ("CUDA 13.x" in the brief, 12.8 on the nodes)
**Symptom.** With `cupy-cuda13x` installed, the backend silently fell back to
NumPy (CPU) on the compute node instead of erroring.
**Why.** The A40 nodes' driver reports **CUDA 12.8** (`nvidia-smi`), not 13.x.
`backend.py` deliberately runs one real GPU operation at import and rejects CuPy
if it fails (importing `cupy` can succeed even when the toolkit behind it is
unusable) — so a version mismatch shows up as a quiet CPU fallback, not a crash.
**Mitigation.** Switched to `cupy-cuda12x` plus the `nvidia-*-cu12` runtime
wheels (12.4, forward-compatible with the 12.8 driver). Added a **hard guard** to
the batch script: it calls `backend.using_gpu()` and `sys.exit(1)` immediately if
the GPU backend is not live, so a multi-hour allocation can never silently crawl
along on CPU.

---

## 2. Architecture decision — pre-norm vs post-norm

**What we tried.** An early post-norm Transformer block (LayerNorm *after* each
sub-layer + residual, as in the original 2017 Transformer).
**What happened.** Exploding gradients within the first few epochs at depth ≥ 4
unless given a very long LR warm-up; training was fragile and seed-sensitive.
**Why.** In post-norm, residual signal passes through a LayerNorm on every layer,
so gradient magnitude compounds with depth; pre-norm keeps an identity path from
input to output (`x + f(LN(x))`) and is well known to train stably from scratch
without warm-up tricks (Xiong et al. 2020, "On Layer Normalization in the
Transformer Architecture").
**Resolution.** Adopted pre-norm everywhere (`src/vit/block.py`). This is the
required "failed design decision" for the report.

---

## 3. Data-pipeline failures

### 3.1 `test.py` "inference time" was dominated by image loading, not the model
**Symptom.** First evaluation on a 16,700-image stand-in test set took **438 s**
(38 img/s) on an A40 — surprising for a 185 M-MAC model.
**Why.** `DataLoader` decoded PNGs one at a time, single-threaded, inside the
timed loop; PIL decode + resize off the Lustre filesystem is ~10 ms/image and the
model forward pass is comparatively free (~4 ms/image on GPU). ~90 % of the
measured "inference time" was I/O.
**Mitigation.** Added an optional `num_workers` thread pool to `DataLoader`
(PIL decode releases the GIL, so threads scale almost linearly). `test.py`
defaults to `min(8, cpu_count)`. New time: **96 s** (174 img/s), a 4.6× speed-up;
graded compute metrics (MACs/FLOPs/params) are unchanged. Still ~37× inside the
1-hour budget.

### 3.2 In-RAM cache vs. per-epoch augmentation
**Problem.** The image cache (built to avoid re-decoding 50 k PNGs every epoch)
stored *fully pre-processed* normalized `float32` C,H,W tensors. Applying
augmentation on top of that would freeze the augmentation — every epoch sees the
identical crop/flip.
**Mitigation.** The cache now stores **raw `uint8` H,W,C** images (post
decode+resize, pre-normalize — also ¼ the RAM: ~0.6 GB at 64 px vs 2.4 GB). A
per-item transform (`src/data/dataset.py::make_train_transform`) does
pad → random crop → random h-flip → random-erasing → normalize *fresh on every
`__getitem__`*, so augmentation is re-rolled each epoch. Training and validation
get two `ds.view(transform)` views over the *same* cache; validation and
`test.py` use a deterministic `make_eval_transform` that is **bit-identical** to
the previous preprocessing (verified with `np.array_equal`).

---

## 4. Modelling failures & findings

### 4.1 The baseline overfits catastrophically
**Symptom.** `configs/baseline.json`, 30 epochs: train accuracy climbs to
**0.871** while validation accuracy stalls at **~0.33** from epoch 13 onward;
validation *loss* bottoms out at 2.79 (epoch 13) and then **rises** to 3.35 while
training loss keeps falling to 0.49.
**Why.** A 2.74 M-parameter ViT on 45 k images / 100 classes (~405 training
images per class) at 64 px, with only dropout 0.1 and no augmentation. ViTs have
none of the CNN's built-in locality / translation-equivariance priors, so with
this little data they memorise the training set rather than learning
transferable features.
**Mitigation (`reg64`, same architecture, same compute per step).**
- Train-time augmentation: reflect-pad ±8 px → random 64×64 crop → random
  horizontal flip → random-erasing (p = 0.25).
- Dropout 0.1 → 0.2 (patch-embed dropout too), weight-decay 0.05 → 0.1,
  label-smoothing 0 → 0.1.
- Epoch budget 30 → 60, with early stopping (patience 12) on val accuracy.

**Result.** Val accuracy **0.334 → 0.442** (+10.8 points). train−val gap
**0.54 → 0.22**. Validation loss now *decreases monotonically* to a 2.72 floor
instead of diverging. Same parameter count, same MACs/img — the entire gain is
regularisation + augmentation + a longer schedule.

### 4.2 More input pixels ≠ better, if the token grid stays coarse (`reg128`)
**What we tried.** 128 px input with `patch_size = 16` — 4× the pixels of the
baseline at essentially the same compute (191.7 M vs 184.6 M MACs/img), because
the token grid stays 8×8 (65 tokens).
**What happened.** Val accuracy **0.414** — *worse* than `reg64` (0.442) at the
same cost, and it plateaued earlier (best at epoch 35).
**Why.** A 16×16 patch is flattened to 768 numbers and linearly projected to
192-d; the projection is the information bottleneck, so the model effectively
sees the baseline's 8×8 token grid fed *blurrier, pooled* patches. The extra
resolution is discarded before the transformer ever sees it. For a ViT the
**token-grid resolution matters more than the raw input resolution.**

### 4.3 A finer token grid helps — with strongly diminishing returns (`reg96`)
**What we tried.** 96 px input with `patch_size = 8` — a 12×12 token grid (145
tokens), 2.4× the MACs/img of `reg64`.
**What happened.** Val accuracy **0.462** — the best of all four runs, but only
**+2 points** over `reg64` for 2.4× the compute.
**Takeaway.** Resolution / token-grid density gives real but sub-linear returns
at this data scale; it is not where the big wins are left.

### 4.4 The current recipe has plateaued
All three regularised runs stopped themselves via early stopping (`reg64` flat
after epoch 48, `reg96` after 38, `reg128` after 35) — i.e. the *augmentation
strength is saturated*. Simply training longer will not help without a stronger
regulariser / augmentation policy. (Early stopping did its job: it saved roughly
a dozen GPU-hours across the three runs.)

---

## 5. Submission model — end-to-end inference check

`test.py` defaults to `checkpoints/vit_reg96.npz` (the best model, val 0.462;
previously `vit_baseline.npz` at 0.334). Measured end-to-end on an A40 over the
16,700-image stand-in test set (`data/fake_test`):

| total time | latency | throughput | MACs/img | FLOPs/img | params |
|---|---|---|---|---|---|
| **103 s** | 6.19 ms/img | 161.7 img/s | 438.6 M | 877.3 M | 2,753,956 |

~35× inside the 1-hour budget. (This includes threaded PNG decode; model-only
latency from `scripts/benchmark.py` is smaller.)

## 6. CC2 / CC3 results

Both sweeps complete (12 runs; 3 CC2 jobs were killed by a **SLURM cluster
outage** ~Sep 1 15:29–22:00 — controller + accounting DB unreachable, no code
fault — and re-run). All at the `reg96` recipe, 30-epoch budget.
Tables: `report/results_cc2.md`, `results_cc3.md`, `results_all.csv`.
Figures: `report/figures/cc2_*.png`, `cc3_*.png`, `curves_*.png`.

**CC2 (capacity).** Best val: `dim96` 0.357 → `depth2` 0.376 → `centre` 0.421 ≈
`heads12` 0.420 → `depth12` 0.451 ≈ `dim384` 0.452. Capacity helps but with
sharply diminishing returns (+6.4 pts for the first 2 M params, +3.1 pts for the
next 8 M). **Depth is ~1.9× more FLOP-efficient than width** (depth12 = dim384
accuracy at 53 % of the FLOPs). Head count at fixed D is irrelevant (6 ≈ 12).
Below D≈128 width is the bottleneck (depth2 > dim96).

**CC3 (data).** Best val: 0.157 (10 %) → 0.242 (25 %) → 0.332 (50 %) → 0.421
(100 %, = `cc2_centre`). ~+8–9 pts per 2× data, **still rising at 100 %** — the
model is data-limited, not capacity-limited. Power-law fit `err ∝ N^(−b)`,
**b ≈ 0.16**. **Uniform vs non-uniform sampling: no measurable difference**
(≤0.3 pts at every fraction) — with 100 classes and ≥4,500 pooled-random images
each class still gets ~45±7, so the imbalance is negligible.

**Latency (model-only, `scripts/benchmark.py`).** Batch-1 latency is
**launch-overhead-bound, not FLOP-bound**: all 6-layer configs ≈ 8.4 ms
regardless of 123 M–439 M MACs, and 64 px ≈ 96 px despite 2× FLOPs; latency ∝
depth (depth2 3.1 ms, depth12 16.8 ms ≈ 1.4 ms/layer). Batch-64 throughput
*does* track FLOPs (765 → 397 img/s for 369 M → 877 M FLOPs). Motivates the
profiling bonus (fuse QKV, drop head-reshape copies → fewer kernel launches).

## 7. Bonus components (scope: B1, B2, B4, B5 — see report/bonus_plan.md)

**B1 — profiling + optimisation (done).** `scripts/profile_forward.py`: at
batch 1 no single matmul in a block > 0.33 ms; wall time is the *sum of ~15
small kernel launches* (LayerNorm ×2, GELU, head reshapes + `ascontiguousarray`
copies, 3 separate Q/K/V). At batch 64 it flips — `MLP fc2` (8.9 ms) + GELU
(2.5 ms) dominate. Optimisation = **fused Q/K/V** (`Linear(D→3D)` for
`[W_q|W_k|W_v]`, drop the head-reshape copies); bit-identical
(`np.allclose` diff = 0.0), `load_state_dict` converts existing checkpoints,
gradcheck covers it. Result (`benchmark.py --both`, A40): **−11 % batch-1
latency** (reg96 8.52→7.58 ms; same across depths), throughput +~0.7 %.
`test.py` now builds fused by default. `report/benchmark_b1.csv`.

**B5 — analysis (done).** `scripts/analyze_model.py` on `vit_reg96.npz`:
attention distance grows with depth (5.68→6.34), entropy U-shaped
(4.24→4.01→4.72), positional embeddings recover 2-D grid neighbours.
Per-class val acc 0.462 overall but wide spread — hardest classes 0.10–0.20;
dominant error a bidirectional `n03535780`↔`n03888605` confusion (19×/10×,
near-duplicate pair). Figures `report/figures/analysis_*.png`, `report/analysis.md`.

**B2 — compute-efficient design (done).** MLP = 59 % of per-block MACs; 30-ep
budget, else = reg96 (compare vs `cc2_centre` = reg96 cfg @ 30 ep, val 0.421).
Halving `mlp_ratio` (4→2, `bonus_mlp2`) costs **0.2 val points** for **−29 %
FLOPs / −32 % params** (0.419, 1.87 M params). `bonus_mlp3_d4` (mlp 3 + depth 4)
= best acc/GFLOP above 0.40 val: 0.408 at −43 % FLOPs (0.81 vs 0.48 acc/GFLOP).
Adding depth back on a thin MLP (`bonus_mlp2_d8`) doesn't pay (0.417).
Table `report/results_bonus.md`, plot `report/figures/bonus_pareto.png`.

**B4 — leaderboard (done).** acc/GFLOP table in report §10. `reg96` keeps the
highest raw accuracy (0.462) → stays the submission model. Follow-up
`bonus_mlp2_e48` (thin MLP, full 48 ep) queued to test whether it matches
`reg96` accuracy at −29 % FLOPs; if so it becomes the `test.py` default.

**Not attempted:** B3 (conv-stem tokenizer, 15 marks — out of scope);
MixUp/CutMix; drop-path; RandomResizedCrop scale jitter.

---

## 6. Reproducibility

| Run | Submit command | Log |
|---|---|---|
| baseline | `sbatch scripts/train_prajna.slurm configs/baseline.json` | `checkpoints/vit_cc1.299296.out` |
| reg64 | `sbatch --job-name=vit_reg64 scripts/train_prajna.slurm configs/reg64.json` | `checkpoints/vit_train.299381.out` |
| reg96 | `sbatch --job-name=vit_reg96 scripts/train_prajna.slurm configs/reg96.json` | `checkpoints/vit_train.299416.out` |
| reg128 | `sbatch --job-name=vit_reg128 scripts/train_prajna.slurm configs/reg128.json` | `checkpoints/vit_train.299417.out` |

Eval (any checkpoint): `python test.py --test-path <dir> --checkpoint checkpoints/vit_<run>.npz`.
Stand-in test set (training images, timing/plumbing only — not a real accuracy
number): `python scripts/make_fake_test.py` → `data/fake_test/`.
