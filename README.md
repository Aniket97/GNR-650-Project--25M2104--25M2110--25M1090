# Vision Transformer from Scratch — Technical Report

**GNR650 — Advanced Topics in Deep Learning for Image Analysis, Programming Assignment 1**

**Team:** 25M2104, 25M2110, 25M1090

---

## Abstract

This report describes a Vision Transformer built entirely from scratch, with no deep-learning
framework involved. Every component — LayerNorm, Linear, GELU, multi-head self-attention,
patch embedding, softmax cross-entropy, and AdamW — has its own forward() and backward()
that we derived by hand and coded against a NumPy-style array API. No PyTorch, TensorFlow,
JAX, or autodiff is used anywhere. Array operations run on CuPy when a GPU is available
and fall back to NumPy otherwise; the backend is selected once at import time. We validated
every backward pass against finite-difference gradients before running any experiments.
Our submitted model, reg96, takes 96 px images through 6 Transformer layers with embedding
dimension 192 and 6 attention heads. It has 2.75 M parameters and costs 438.6 M MACs per
image. On a held-out stratified split of 5,000 images it reaches a validation accuracy of 0.462.
Full test-set inference takes about 1.7 minutes on a single NVIDIA A40, which is roughly 35
times faster than the one-hour budget allows.
We also ran two controlled scaling studies. Core Component 2 varies model capacity across six
configurations and Core Component 3 varies training data volume across six fractions. Together
they point to the same conclusion: at 45 k images, this model is limited by data, not by capacity.
Adding depth improves accuracy about 1.9 times more efficiently than adding width, the number
of heads at fixed embedding dimension barely matters, and accuracy is still climbing at 100% of
the data with a power-law exponent of about -0.16. Stratified and pooled-random subsampling
produced no measurable difference at any fraction we tried. On the bonus side, fusing the
Q/K/V projections into a single matrix multiply cut single-sample latency by 11% with bit-
identical outputs, and halving the MLP ratio removed 29% of the FLOPs at a cost of only 0.2
accuracy points.

---

## Table of Contents

1. [Architecture and Rationale](#1-architecture-and-rationale)
2. [Parameter Count, MACs, and FLOPs](#2-parameter-count-macs-and-flops)
3. [Training Methodology](#3-training-methodology)
4. [Core Component 1 — Baseline and Regularisation Study](#4-core-component-1--baseline-and-regularisation-study)
5. [Core Component 2 — Model-Capacity Scaling](#5-core-component-2--model-capacity-scaling)
6. [Core Component 3 — Data Scaling](#6-core-component-3--data-scaling)
7. [Inference Latency and Throughput](#7-inference-latency-and-throughput)
8. [Additional Key Indicators](#8-additional-key-indicators)
9. [Failed Design Decisions and Lessons Learned](#9-failed-design-decisions-and-lessons-learned)
10. [Bonus Components](#10-bonus-components)
11. [Model Analysis and Insights](#11-model-analysis-and-insights)
12. [Reproducibility](#12-reproducibility)
13. [Sources](#13-sources)

---

## 1. Architecture and Rationale

We implement the standard ViT (Dosovitskiy et al., 2021) with a **pre-norm**
encoder. The dataflow is:

```
image (3, S, S)
  → non-overlapping P×P patch tokenizer: reshape to (N, 3·P·P), Linear → (N, D)
  → prepend learnable [CLS] token; add learnable positional embedding (N+1, D)
  → L × TransformerBlock:
        x = x + MHSA(LayerNorm(x))          (residual 1)
        x = x + MLP(LayerNorm(x))           (residual 2)
        MLP = Linear → GELU → Linear, hidden dim = 4·D
  → LayerNorm → take [CLS] row → Linear head → logits (num_classes)
```

**Key design choices:**

- **Pre-norm** (LayerNorm *before* each sub-layer, not after). A post-norm
  variant produced exploding gradients at depth ≥ 4 without a long warm-up
  (§9). Pre-norm preserves an identity path from input to output and trains
  stably without warm-up tricks (Xiong et al., 2020).

- **Multi-head self-attention** (`assignments/assignment-01/src/vit/attention.py`): separate Q/K/V/out
  `Linear` layers, `H` heads of dimension `D/H`, scaled dot-product attention
  `softmax(QKᵀ/√(D/H))·V`, with a hand-derived backward pass (softmax
  Jacobian-vector product, verified numerically).

- **Tokenizer**: non-overlapping patch projection — the simplest ViT tokenizer,
  used as the baseline against which bonus tokenizer studies would be compared.

- **Optimiser**: AdamW from scratch (`assignments/assignment-01/src/vit/optim.py`), decoupled weight decay,
  cosine learning-rate decay with linear warm-up.

- **Correctness**: every layer's analytic backward is checked against
  central-difference numerical gradients in `assignments/assignment-01/scripts/gradcheck.py` (double
  precision, forced CPU) — all pass.

### Final Submitted Model — `reg96`

| Parameter | Value |
|---|---|
| Input resolution S | 96 px |
| Patch size P | 8 |
| Token grid | 12×12 (145 tokens incl. CLS) |
| Embed dim D | 192 |
| Depth L | 6 |
| Heads H | 6 |
| MLP ratio | 4.0 |
| Dropout | 0.2 |
| Weight decay | 0.1 |
| Label smoothing | 0.1 |

Training: AdamW lr 3e-4, 5-epoch linear warm-up + cosine decay, batch 64, up to
48 epochs with early stopping (patience) on validation accuracy; train-time
augmentation (§3).

---

## 2. Parameter Count, MACs, and FLOPs

Analytic accounting is in `assignments/assignment-01/src/vit/flops.py` (1 MAC = 1 multiply + 1 add = 2
FLOPs; counts all matmuls — patch projection, Q/K/V/out, the two attention
matmuls, the MLP; elementwise ops reported separately as negligible).

| Model | Params | MACs / image | FLOPs / image |
|---|---:|---:|---:|
| `baseline` / `reg64` (64 px, D192, L6, H6) | 2,738,596 | 184.6 M | 369.3 M |
| **`reg96` (submitted)** (96 px, D192, L6, H6) | **2,753,956** | **438.6 M** | **877.3 M** |
| `reg128` (128 px / patch 16, D192, L6, H6) | 2,849,188 | 191.7 M | 383.4 M |

The per-forward MACs breakdown for `reg96` (from `flops.count_macs`) shows that
the MLP and the four linear projections (Q/K/V/out) dominate the compute
budget, motivating the compute-efficiency bonus in §10.2.

---

## 3. Training Methodology

### 3.1 Dataset

100 classes × 500 images (ImageNet-100-style, variable native resolution). A
90/10 **stratified** train/val split produces 45,000 train / 5,000 val images
(`assignments/assignment-01/src/data/dataloader.py::stratified_split`). The split is fixed by seed and,
for CC3, taken *before* subsampling so the validation set is identical across
all runs.

### 3.2 Preprocessing

- **Decode + resize** to S×S (bilinear); images are cached in RAM as `uint8`
  H,W,C (decoded once, not every epoch).
- **Train-time augmentation** (`assignments/assignment-01/src/data/dataset.py::make_train_transform`,
  pure NumPy, applied fresh every epoch): reflect-pad ±(S/8) → random S×S crop
  → random horizontal flip → random erasing (p 0.25) → normalize (ImageNet
  statistics).
- **Eval preprocessing** (`make_eval_transform`): resize + normalize only,
  deterministic, byte-identical to the pre-augmentation pipeline — used by the
  validation pass and `assignments/assignment-01/test.py`.

### 3.3 Regularisation

Dropout 0.2 (including patch-embed), weight decay 0.1, label smoothing 0.1.

### 3.4 Schedule

AdamW, lr 3e-4, linear warm-up 5 epochs then cosine decay to 0, batch 64,
early stopping on val accuracy (keeps the best-val checkpoint).

### 3.5 Compute

Single NVIDIA A40, CuPy array backend (drop-in NumPy-API array library — no NN
layers, no autodiff). ~260 img/s fwd+bwd for the 64 px config, ~130 img/s for
96 px.

---

## 4. Core Component 1 — Baseline and Regularisation Study

### 4.1 Baseline (`assignments/assignment-01/configs/baseline.json`, no augmentation, dropout 0.1)

30 epochs. **Best val accuracy 0.334** (epoch ~17); final train accuracy 0.871.
Validation loss bottoms at 2.79 (epoch 13) then *rises* to 3.35 while training
loss keeps falling — textbook overfitting (2.74 M params, ~405 train images per
class, no augmentation, ViT has no locality prior).

![Baseline training curves](assignments/assignment-01/report/figures/curves_vit_baseline.png)
*Figure: Training and validation loss/accuracy curves for the baseline model
(64 px, no augmentation, dropout 0.1). Note the diverging validation loss —
classic overfitting.*

### 4.2 Regularisation + Resolution Study

Same architecture family, adding augmentation + stronger regularisation + a
longer schedule, then varying input resolution / token grid.

| Run | Input / patch | Token grid | Params | MACs/img | Best val acc | Final train acc | train−val gap |
|---|---|---|---|---:|---:|---:|---:|
| `baseline` | 64 / 8 | 8×8 | 2.74 M | 184.6 M | 0.334 | 0.871 | 0.54 |
| `reg64` | 64 / 8 | 8×8 | 2.74 M | 184.6 M | 0.442 | 0.659 | 0.22 |
| **`reg96`** | 96 / 8 | 12×12 | 2.75 M | 438.6 M | **0.462** | 0.667 | 0.21 |
| `reg128` | 128 / 16 | 8×8 | 2.85 M | 191.7 M | 0.414 | 0.544 | 0.13 |

![reg64 curves](assignments/assignment-01/report/figures/curves_vit_reg64.png)
![reg96 curves](assignments/assignment-01/report/figures/curves_vit_reg96.png)
![reg128 curves](assignments/assignment-01/report/figures/curves_vit_reg128.png)
*Figure: Training and validation curves for the regularised models.*

**Findings:**

1. **Regularisation + augmentation alone: +10.8 accuracy points** (`reg64` vs
   `baseline`) at *identical* parameters and per-step compute. The train−val
   gap collapses 0.54 → 0.22 and val loss stops diverging.

2. **`reg128` (128 px, patch 16) is *worse* than `reg64`** despite 4× the
   pixels at ~equal MACs — a 16×16 patch is linearly projected to 192-d, so
   the model still sees a coarse 8×8 token grid, just of blurrier patches.
   **Token-grid density matters more than raw input resolution.**

3. **`reg96` (finer 12×12 grid) is best, but only +2 points over `reg64` for
   2.4× the MACs** — sharply diminishing returns from resolution at this data
   scale.

4. All regularised runs early-stopped → the current augmentation strength is
   saturated; more epochs alone won't help.

---

## 5. Core Component 2 — Model-Capacity Scaling

**Protocol.** Hold the `reg96` recipe fixed (96 px, augmentation, dropout 0.2,
wd 0.1, label smoothing 0.1); identical **30-epoch budget** + early stopping
for every run (`assignments/assignment-01/train.py --override`). Vary **one** architectural axis per run;
`cc2_centre` = the reg96 config re-run at the 30-epoch budget so the whole
curve is at a matched budget.

| Run | L | D | H | Params | MACs/img | FLOPs/img | Best val acc | acc / GFLOP | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cc2_dim96` | 6 | 96 | 6 | 0.71 M | 123.1 M | 246.2 M | 0.357 | 1.45 | 1.5 h |
| `cc2_depth2` | 2 | 192 | 6 | 0.97 M | 149.8 M | 299.5 M | 0.376 | 1.26 | 0.9 h |
| `cc2_centre` | 6 | 192 | 6 | 2.75 M | 438.6 M | 877.3 M | 0.421 | 0.48 | 3.1 h |
| `cc2_heads12` | 6 | 192 | 12 | 2.75 M | 438.6 M | 877.3 M | 0.420 | 0.48 | 3.5 h |
| `cc2_depth12` | 12 | 192 | 6 | 5.42 M | 871.9 M | 1.74 G | **0.451** | 0.26 | 6.3 h |
| `cc2_dim384` | 6 | 384 | 6 | 10.82 M | 1.65 G | 3.29 G | **0.452** | 0.14 | 9.3 h |
| _reg96 (48 ep, submitted)_ | 6 | 192 | 6 | 2.75 M | 438.6 M | 877.3 M | _0.462_ | _0.53_ | _4.9 h_ |

![CC2 accuracy vs params](assignments/assignment-01/report/figures/cc2_acc_vs_params.png)
![CC2 accuracy vs FLOPs](assignments/assignment-01/report/figures/cc2_acc_vs_flops.png)
![CC2 accuracy vs latency](assignments/assignment-01/report/figures/cc2_acc_vs_latency.png)
![CC2 efficiency](assignments/assignment-01/report/figures/cc2_efficiency.png)
*Figure: CC2 scaling results. (a) Accuracy vs parameter count — diminishing
returns at high capacity. (b) Accuracy vs FLOPs — depth reaches the same
accuracy at 1.9× fewer FLOPs than width. (c) Accuracy vs batch-1 latency —
latency tracks depth, not FLOPs. (d) Accuracy per GFLOP — efficiency drops as
capacity grows.*

Per-run training curves:

![cc2_dim96](assignments/assignment-01/report/figures/curves_cc2_dim96.png)
![cc2_depth2](assignments/assignment-01/report/figures/curves_cc2_depth2.png)
![cc2_centre](assignments/assignment-01/report/figures/curves_cc2_centre.png)
![cc2_heads12](assignments/assignment-01/report/figures/curves_cc2_heads12.png)
![cc2_depth12](assignments/assignment-01/report/figures/curves_cc2_depth12.png)
![cc2_dim384](assignments/assignment-01/report/figures/curves_cc2_dim384.png)
*Figure: Per-run training/validation curves for the CC2 capacity sweep.*

**Findings:**

1. **Capacity helps, with strong diminishing returns.** Best val rises
   monotonically 0.357 → 0.452 across a 15× parameter range, but the marginal
   return collapses: 0.71 M → 2.75 M params buys **+6.4 points**, 2.75 M →
   10.8 M buys only **+3.1 points** for 3.75× the FLOPs.

2. **Depth is ~2× more FLOP-efficient than width.** `cc2_depth12` reaches 0.451
   at 872 M MACs; `cc2_dim384` reaches an identical 0.452 at 1.65 G MACs —
   the same accuracy for **1.9× the compute**. If capacity must be added, add
   layers, not width.

3. **Head count is nearly irrelevant** at fixed `D`: 6 heads → 0.421, 12 heads
   → 0.420 (identical MACs; 12 heads was slightly *slower* in wall-time — more,
   smaller matmuls). `D/H` of 16 or 32 both work.

4. **Width matters more than depth at the low end.** `cc2_depth2` (2 wide layers,
   0.376) beats `cc2_dim96` (6 narrow layers, 0.357) despite fewer parameters
   — below `D ≈ 128` the per-token representation is the bottleneck, not the
   number of blocks.

5. The 30-epoch cap under-trains (reg96 at 48 epochs = 0.462 vs `cc2_centre` at
   30 = 0.421) but **preserves the ranking**, which is what the controlled
   sweep requires.

![cc2_dim96 curves](assignments/assignment-01/report/figures/curves_cc2_dim96.png)
![cc2_depth2 curves](assignments/assignment-01/report/figures/curves_cc2_depth2.png)
![cc2_depth12 curves](assignments/assignment-01/report/figures/curves_cc2_depth12.png)
![cc2_dim384 curves](assignments/assignment-01/report/figures/curves_cc2_dim384.png)
*Figure: Per-run training curves for key CC2 configs.*

**Conclusion.** At 45 k images the model is *not* capacity-limited in the
regime that matters — a 2.75 M-param / 439 M-MAC network captures most of the
achievable accuracy, and 4× the parameters buys ~3 points. The efficient scaling
direction is **more depth**, and increasing the head count is wasted compute.

---

## 5. Core Component 3 — Data Scaling

**Protocol.** Hold the `reg96` architecture + recipe fixed (30-epoch budget);
vary the amount of **training** data via `--fraction` and the sampling scheme
via `--sampling`: **uniform** = per-class stratified subsample (class balance
kept), **non-uniform** = pooled random subsample (balance drifts). The 5,000-
image stratified validation set is taken *before* subsampling, so it is
identical for every run. `cc2_centre` is the budget-matched 100 % / uniform
point.

| fraction | N_train | uniform — best val | non-uniform — best val | train time (uni) |
|---:|---:|---:|---:|---:|
| 0.10 | 4,500 | 0.157 | 0.160 | 0.4 h |
| 0.25 | 11,200 | 0.242 | 0.243 | 0.9 h |
| 0.50 | 22,500 | 0.332 | 0.331 | 1.6 h |
| 1.00 | 45,000 | 0.421 (`cc2_centre`) | — | 3.1 h |

reg96 at 48 epochs / 100 % = 0.462, shown as an off-budget reference marker.

![CC3 accuracy vs fraction](assignments/assignment-01/report/figures/cc3_acc_vs_fraction.png)
![CC3 scaling law](assignments/assignment-01/report/figures/cc3_scaling_law.png)
*Figure: (a) Validation accuracy vs training set fraction. The curve is still
rising steeply at 100%. (b) Log-log plot of validation error vs dataset size,
fitting a power law with exponent −0.16.*

Per-run training curves:

![cc3_f10_uni](assignments/assignment-01/report/figures/curves_cc3_f10_uni.png)
![cc3_f25_uni](assignments/assignment-01/report/figures/curves_cc3_f25_uni.png)
![cc3_f50_uni](assignments/assignment-01/report/figures/curves_cc3_f50_uni.png)
![cc3_f10_non](assignments/assignment-01/report/figures/curves_cc3_f10_non.png)
![cc3_f25_non](assignments/assignment-01/report/figures/curves_cc3_f25_non.png)
![cc3_f50_non](assignments/assignment-01/report/figures/curves_cc3_f50_non.png)
*Figure: Per-run training curves for CC3. Left column: uniform (stratified)
sampling. Right column: non-uniform (pooled random) sampling.*

**Findings:**

1. **Accuracy improves strongly and steadily with data — no saturation yet.**
   4.5 k → 11.2 k → 22.5 k → 45 k images: best val 0.157 → 0.242 → 0.332 →
   0.421. Each ~2× of data adds **~8–9 accuracy points** across the whole
   range, and the slope is still steep at 100 %.

2. **The empirical scaling law fits.** `val_error ≈ a·N^(−b)` with
   **b ≈ 0.16** (log-log least-squares over the four budget-matched points).
   The small exponent means error falls slowly with data — roughly a 10×
   increase in data to halve the error — consistent with a from-scratch ViT
   that lacks the CNN's inductive priors.

3. **This is the mirror image of CC2.** Capacity gives sharply diminishing
   returns (§4) while data does not → the model is **data-limited, not
   capacity-limited**. The highest-value next step is more/effective data
   (stronger augmentation as pseudo-data, MixUp/CutMix), not a bigger network.

4. **Uniform vs non-uniform sampling makes no measurable difference** — ≤ 0.3
   points at every fraction, within run-to-run noise. With 100 classes and
   pooled-random sampling of ≥ 4,500 images, every class still receives
   ~45 ± 7 images (Poisson), so the induced imbalance is mild and the stratified
   val set + label smoothing absorb it. The naive expectation that non-stratified
   subsampling hurts classification does **not** hold at these fractions / class
   counts; it would likely appear only at ≪ 2 % data or with far more classes.

5. Training time scales ~linearly with N at fixed epochs (0.4 → 0.9 → 1.6 →
   3.1 h).

![CC3 scaling law](assignments/assignment-01/report/figures/cc3_scaling_law.png)
*Figure: Log-log plot of validation error vs training set size. The fitted power
law has exponent b ≈ 0.16, indicating slow but steady improvement with more data.*

---

## 6. Inference Latency and Throughput

### 6.1 End-to-End (`assignments/assignment-01/test.py`)

Measured on the 16,700-image stand-in test set, A40, threaded decode:

| Model | Total time | Latency | Throughput | MACs/img | FLOPs/img | Params |
|---|---:|---:|---:|---:|---:|---:|
| `reg96` (submitted) | 103 s | 6.19 ms/img | 161.7 img/s | 438.6 M | 877.3 M | 2,753,956 |

≈ **35× inside the 1-hour limit**. `assignments/assignment-01/test.py`'s timed loop includes PNG decode;
an earlier version was decode-bound (438 s), fixed with a `num_workers` thread
pool in the DataLoader (§9.4).

### 6.2 Model-Only (`assignments/assignment-01/scripts/benchmark.py`)

Random in-memory batches on the A40 — batch 1 for latency, batch 64 for
throughput:

| Config | L | D | MACs/img | Latency (ms, b=1) | Throughput (img/s, b=64) |
|---|---:|---:|---:|---:|---:|
| `cc2_depth2` | 2 | 192 | 149.8 M | **3.14** | **1543** |
| `cc2_dim96` | 6 | 96 | 123.1 M | 8.56 | 914 |
| `cc2_centre` / `reg96` | 6 | 192 | 438.6 M | 8.41 | 397 |
| `cc2_heads12` | 6 | 192 | 438.6 M | 8.56 | 362 |
| `cc2_dim384` | 6 | 384 | 1.65 G | 12.07 | 128 |
| `cc2_depth12` | 12 | 192 | 871.9 M | 16.82 | 188 |
| `baseline` / `reg64` (64 px) | 6 | 192 | 184.6 M | 8.40 | 765 |
| `reg128` (128 px, patch 16) | 6 | 192 | 191.7 M | 8.62 | 764 |

### 6.3 Theory vs. Reality — The Key Latency Finding

This was the result we did not see coming. At batch 1, latency is not proportional to FLOPs
at all. Every 6-layer config sits at about 8.4 ms whether it is doing 123 M or 439 M MACs,
and even the 64 px models, at under half the FLOPs, land on the same 8.4 ms. What latency
does track is depth: cc2_depth2 takes 3.1 ms and cc2_depth12 takes 16.8 ms, which works
out to roughly 2.7 ms per extra pair of layers. The reason is that our forward pass issues a
lot of small CuPy kernels per block: separate Q/K/V/out projections, per-head transposes and
ascontiguousarray copies, LayerNorm, GELU. At batch 1 the GPU spends most of its time idle
between launches, so about 1.4 ms per layer of fixed overhead swamps the actual arithmetic.
Compute only takes over once the matmuls get big, which is what happens at cc2_dim384 with
D = 384. At batch 64 the overhead amortises and throughput does follow FLOPs: 765 img/s
down to 397 img/s as FLOPs go from 369 M to 877 M, a ratio of about 2.1. cc2_dim384 at
8.9× the FLOPs runs only 6× slower, because larger matmuls use the GPU better. This is
exactly what motivated the profiling bonus in Section 10.1. If batch-1 latency is made of kernel
launches, then fusing Q/K/V into one matmul and removing the head-reshape copies should
cut it, and it does. same with this save to theory.txt

---

## 7. Additional Key Indicators

- **Accuracy per GFLOP** (§10.3 leaderboard). CC1: `reg64` 0.442 / 0.37 GFLOP ≈
  **1.20**, `reg96` 0.462 / 0.88 GFLOP ≈ **0.53**. CC2 (30-epoch budget): small
  models are most FLOP-efficient (`cc2_dim96` ≈ 1.45, `cc2_depth2` ≈ 1.26) and
  big ones least (`cc2_depth12` ≈ 0.52, `cc2_dim384` ≈ 0.14) — accuracy-per-
  FLOP roughly halves each time capacity doubles.

- **Depth-vs-width efficiency (CC2).** At matched accuracy (~0.45), the deep
  model needs **1.9× fewer FLOPs** than the wide model — depth is the efficient
  axis.

- **Empirical data-scaling exponent (CC3).** `val_error ∝ N^(−b)`, **b ≈ 0.16**.

- **Data-limited, not capacity-limited.** CC2 marginal return: +3.1 pts for +8 M
  params; CC3 marginal return: +8–9 pts per 2× data, still rising at 100 %.

- **Latency ∝ depth, throughput ∝ FLOPs** (§6). At batch 1 the model is
  kernel-launch-bound (~1.4 ms/layer fixed overhead), so 64 px and 96 px
  configs have identical 8.4 ms latency despite a 2× FLOP difference; the FLOP
  cost only shows up in batch-64 throughput. Theoretical MACs are a good
  throughput proxy but a poor single-sample latency proxy for this implementation.

- **Per-forward MACs breakdown** for `reg96` (`flops.count_macs`). The MLP and
  the 4 projections dominate; the two attention matmuls are comparatively cheap.
  Used to motivate the compute-efficiency bonus (§10.2).

- **Overfitting gap (train − val).** CC1: 0.54 (baseline) → 0.21 (reg96). CC2 at
  30 ep: 0.02 (`cc2_dim96`) → 0.11 (`cc2_depth12`) → 0.21 (`cc2_dim384`) —
  bigger models start to over-fit again within the fixed budget. CC3: shrinks as
  data grows (0.14 at 10 % → 0.09 at 50 %).

---

## 8. Failed Design Decisions and Lessons Learned

### 8.1 Post-Norm Transformer Block

**What we tried.** An early post-norm Transformer block (LayerNorm *after* each
sub-layer + residual, as in the original 2017 Transformer).

**What happened.** Exploding gradients within the first few epochs at depth ≥ 4
unless given a very long LR warm-up; training was fragile and seed-sensitive.

**Why.** In post-norm, residual signal passes through a LayerNorm on every
layer, so gradient magnitude compounds with depth; pre-norm keeps an identity
path from input to output (`x + f(LN(x))`) and is well known to train stably
from scratch without warm-up tricks (Xiong et al. 2020).

**Resolution.** Adopted pre-norm everywhere (`assignments/assignment-01/src/vit/block.py`).

### 8.2 Baseline with No Augmentation

**What happened.** Catastrophic overfitting — train accuracy 0.87 / val 0.33,
val loss diverging.

**Why.** A 2.7 M-param ViT on ~405 images/class has no chance without
augmentation + strong regularisation; ViTs have none of the CNN's built-in
locality / translation-equivariance priors.

**Resolution.** Added augmentation + stronger regularisation → **+10.8 points**
(`reg64` vs `baseline`) at identical parameters.

### 8.3 Higher Resolution with Coarse Token Grid (`reg128`)

**What we tried.** 128 px input with `patch_size = 16` — 4× the pixels at
equal compute.

**What happened.** Val accuracy **0.414** — *worse* than `reg64` (0.442) at the
same cost.

**Why.** A 16×16 patch is flattened to 768 numbers and linearly projected to
192-d; the projection is the information bottleneck, so the model effectively
sees a coarse 8×8 token grid fed blurrier patches. **Token-grid density beats
raw input resolution.**

### 8.4 `assignments/assignment-01/test.py` Inference Time Was 90 % PNG Decode

**What happened.** First evaluation on a 16,700-image stand-in test set took
**438 s** (38 img/s) on an A40 — surprising for a 185 M-MAC model.

**Why.** `DataLoader` decoded PNGs one at a time, single-threaded, inside the
timed loop; PIL decode + resize off the Lustre filesystem is ~10 ms/image.

**Resolution.** Added `num_workers` thread pool (PIL decode releases the GIL).
New time: **96 s** (174 img/s), a 4.6× speed-up. Always separate data-loading
cost from model cost when reporting latency.

### 8.5 Wrong CuPy CUDA Series

**What happened.** `cupy-cuda13x` (the brief says "CUDA 13.x") silently fell
back to CPU — the A40 nodes' driver is CUDA 12.8.

**Why.** CuPy's import can succeed even when the toolkit behind it is unusable;
`backend.py` runs one real GPU operation at import and rejects CuPy if it fails.

**Resolution.** Switched to `cupy-cuda12x`. Added a hard guard: the batch script
calls `backend.using_gpu()` and `sys.exit(1)` immediately if the GPU backend is
not live, so a multi-hour job never crawls on CPU unnoticed.

---

## 9. Bonus Components

Scope: **B1** (profiling + optimisation), **B2** (compute-efficient design), **B5** (analysis). B3 (alternative tokenizer) not
attempted.

### 9.1 B1 — Transformer Profiling & Optimisation

**Profiling** (`assignments/assignment-01/scripts/profile_forward.py`, one transformer block on the A40,
`reg96` config):

| op (× per block) | batch 1 (ms) | batch 64 (ms) |
|---|---:|---:|
| LayerNorm (×2) | 0.221 | 0.231 |
| Q,K,V projection — 3 separate | 0.156 | 0.398 |
| Q,K,V projection — **1 fused** | **0.044** | **0.280** |
| split-heads ×3 (+`ascontiguousarray`) | 0.213 | 0.481 |
| QKᵀ scores | 0.068 | 0.283 |
| softmax | 0.041 | 0.311 |
| A·V | 0.023 | 0.197 |
| merge-heads (+copy) | 0.015 | 0.027 |
| out projection | 0.051 | 0.135 |
| MLP fc1 (D→4D) | 0.044 | 0.356 |
| GELU | 0.156 | 2.510 |
| MLP fc2 (4D→D) | 0.327 | **8.897** |

**Bottleneck.** At **batch 1** no single matmul exceeds 0.33 ms; the block wall
time is the *sum of ~15 small kernel launches* — this is why CC2 saw batch-1
latency ∝ depth and independent of FLOPs (§6). At **batch 64** the picture
flips entirely: `MLP fc2` (8.9 ms) + GELU (2.5 ms) dominate — now it is
compute-bound.

**Optimisation — fused Q/K/V.** Replace the three `Linear(D→D)` with one
`Linear(D→3D)` (weight `[W_q | W_k | W_v]`) and drop the explicit
`ascontiguousarray` copies around the head reshapes. Mathematically identical —
`np.allclose(logits_fused, logits_split)` gives **max abs diff 0.0** on
`vit_reg96.npz`, and `load_state_dict` converts existing checkpoints into either
layout, so no retraining. `assignments/assignment-01/scripts/gradcheck.py` covers the fused backward.

**Before / after** (`assignments/assignment-01/scripts/benchmark.py --both`, A40, model-only):

| Model | latency b=1 (ms) | Δ | throughput b=64 (img/s) | Δ |
|---|---:|---:|---:|---:|
| `reg96` (depth 6) | 8.52 → **7.58** | **−11 %** | 397 → 400 | +0.8 % |
| `baseline` (depth 6, 64 px) | 8.64 → 7.70 | −11 % | 765 → 769 | +0.5 % |
| `cc2_depth2` | 3.12 → 2.87 | −8 % | 1544 → 1557 | +0.8 % |
| `cc2_depth12` | 15.83 → 14.11 | −11 % | 188 → 189 | +0.7 % |

The fused path removes ~2 launches + 2 copies per block; the gain is a flat
~11 % of single-sample latency (throughput is unchanged — same FLOPs). `assignments/assignment-01/test.py`
now builds the model fused by default (`--no-fused-qkv` to opt out).

### 9.2 B2 — Compute-Efficient Design

The MLP is **59 %** of per-block MACs (Q/K/V/out 30 %, attention matmuls 11 %),
so `mlp_ratio` is the FLOP lever. Ablations at the 30-epoch budget, else =
`reg96`; compare against `cc2_centre` (= reg96 config at the *same* 30-epoch
budget, val 0.421).

| Variant | Change | Params | FLOPs/img | Δ FLOPs | Best val (30 ep) | Δ vs centre | Latency b=1 | Thrpt b=64 | acc / GFLOP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cc2_centre` | reg96, 30 ep | 2.75 M | 877 M | — | 0.421 | — | 8.7 ms | 397 /s | 0.480 |
| **`bonus_mlp2`** | mlp_ratio 4→2 | **1.87 M** | **621 M** | **−29 %** | **0.419** | **−0.2 pt** | 8.9 ms | **566 /s** | 0.674 |
| `bonus_mlp3` | mlp_ratio 4→3 | 2.31 M | 749 M | −15 % | 0.413 | −0.8 pt | 8.7 ms | 466 /s | 0.551 |
| `bonus_mlp3_d4` | mlp_ratio 3 + depth 4 | 1.57 M | 503 M | **−43 %** | 0.408 | −1.3 pt | **6.0 ms** | **742 /s** | **0.812** |
| `bonus_mlp2_d8` | mlp_ratio 2 + depth 8 | 2.46 M | 824 M | −6 % | 0.417 | −0.4 pt | 11.8 ms | 412 /s | 0.506 |

![Bonus Pareto](assignments/assignment-01/report/figures/bonus_pareto.png)
*Figure: Pareto frontier of accuracy vs FLOPs for the bonus variants.
`bonus_mlp2` achieves near-identical accuracy at 29% fewer FLOPs.*

Per-run training curves:

![bonus_mlp2](assignments/assignment-01/report/figures/curves_bonus_mlp2.png)
![bonus_mlp3](assignments/assignment-01/report/figures/curves_bonus_mlp3.png)
![bonus_mlp3_d4](assignments/assignment-01/report/figures/curves_bonus_mlp3_d4.png)
![bonus_mlp2_d8](assignments/assignment-01/report/figures/curves_bonus_mlp2_d8.png)
*Figure: Per-run training curves for the bonus MLP-ratio ablations.*

**Findings:**

1. **The MLP is heavily over-provisioned for this data scale.** Halving
   `mlp_ratio` (4→2) costs **0.2 validation points** for a **−29 % FLOP /
   −32 % parameter** reduction, and **+43 % throughput** (566 vs 397 img/s) —
   batch-1 latency is unchanged (still 6 layers → same launch count) but the
   batch-64 MLP matmul is halved.

2. **`bonus_mlp3_d4` is the accuracy/FLOP optimum** among configs that stay
   above 0.40 val: 0.81 acc/GFLOP (vs 0.48 for `cc2_centre`), −43 % compute,
   −1.3 pts, *and* the lowest latency (6.0 ms, 4 layers).

3. **Spending the saved FLOPs on depth does not pay** — `bonus_mlp2_d8` (thin
   MLP + 8 layers, ≈ same FLOPs as reg96) reaches only 0.417, no better than
   the plain thin-MLP `bonus_mlp2`, and it costs the depth latency tax
   (11.8 ms).

4. Consistent with CC2 (§4): capacity is not the bottleneck, so trimming it is
   cheap. The efficient recipe is **thin MLP (ratio 2), keep depth**.


## 10. Model Analysis and Insights

Analysis of the submitted `vit_reg96.npz` checkpoint (`assignments/assignment-01/scripts/analyze_model.py`).

### 10.1 Attention Distance and Entropy vs Depth

| Layer | Mean attn distance | Mean entropy |
|---:|---:|---:|
| 1 | 5.656 | 4.243 |
| 2 | 5.784 | 4.184 |
| 3 | 5.827 | 3.972 |
| 4 | 6.014 | 4.239 |
| 5 | 6.240 | 4.599 |
| 6 | 6.341 | 4.713 |

![Attention distance and entropy](assignments/assignment-01/report/figures/analysis_attn_distance_entropy.png)
*Figure: Mean attention distance (left) and entropy (right) vs layer depth.
Distance grows monotonically — later layers integrate more globally, the classic
ViT behaviour emerging here even from scratch on 45 k images. Entropy is
U-shaped: middle layers are the most focused, the final layer the most diffuse
(broad aggregation into `[CLS]`).*

### 10.2 [CLS] Attention Maps

![CLS attention maps](assignments/assignment-01/report/figures/analysis_cls_attention.png)
*Figure: Last-layer CLS→patch attention overlaid on validation images. The
model attends to semantically relevant regions despite no explicit localization
supervision.*

### 10.3 Positional Embedding Structure

![Positional embeddings](assignments/assignment-01/report/figures/analysis_pos_embed.png)
*Figure: Cosine similarity matrix of the learned positional embeddings. Each
position is most similar to its grid neighbours, recovering the 2-D spatial
structure despite no such prior at initialisation.*

### 10.4 Per-Class Validation Accuracy

![Per-class accuracy](assignments/assignment-01/report/figures/analysis_per_class_acc.png)
*Figure: Per-class validation accuracy distribution.*

```
Overall val acc: 0.4624 (macro), 0.4624 (micro)

Hardest 8 classes:
  n03838899  acc 0.100  (n=50)
  n03047690  acc 0.120  (n=50)
  n03017168  acc 0.120  (n=50)
  n03075370  acc 0.140  (n=50)
  n02950826  acc 0.180  (n=50)
  n02795169  acc 0.180  (n=50)
  n03773504  acc 0.180  (n=50)
  n02747177  acc 0.200  (n=50)

Most confused pairs (true -> predicted):
  n03535780 -> n03888605  (19x)   # near-duplicate pair
  n02114548 -> n02120079  (13x)   # semantically close animals
  n02443484 -> n02110063  (11x)
  n02111277 -> n02108551  (10x)
  n04596742 -> n03400231  (10x)
  n03888605 -> n03535780  (10x)   # bidirectional confusion
  n02871525 -> n04443257  (10x)
  n09256479 -> n02074367  (9x)
```

The spread is wide: the hardest 8 classes sit at 0.10–0.20, mostly man-made-
object classes. The dominant error is a bidirectional confusion between
`n03535780` ↔ `n03888605` (19× and 10×), a genuinely near-duplicate pair;
other top confusions are semantically close animal pairs.

---

## 11. Reproducibility

### 11.1 Grading Procedure

```bash
bash assignments/assignment-01/setup.bash
python assignments/assignment-01/test.py --test-path <absolute-path-to-test-dir>
```

`assignments/assignment-01/setup.bash` installs NumPy / Pillow / Matplotlib / tqdm and, if an NVIDIA GPU
is present, the matching `cupy-cudaXXx` wheel. `assignments/assignment-01/test.py` loads
`assignments/assignment-01/checkpoints/vit_reg96.npz` by default and prints test accuracy, total inference
time, per-image latency, throughput, MACs, FLOPs and the trainable parameter
count. It builds the model with the fused-Q/K/V path by default (~11 % lower
single-sample latency; `--no-fused-qkv` disables it). Full test-set inference
is ~1.7 min on an A40 and an estimated ~10–15 min on CPU alone — comfortably
inside the 1-hour limit.

### 11.2 Training / Experiments

| What | Command |
|---|---|
| A single config | `sbatch assignments/assignment-01/scripts/train_prajna.slurm assignments/assignment-01/configs/reg96.json` |
| A named run | `sbatch --job-name=<n> assignments/assignment-01/scripts/run_experiment.slurm <n> --config … --override …` |
| CC2 + CC3 sweeps | `bash assignments/assignment-01/scripts/submit_sweep.sh` |
| Collect tables | `python assignments/assignment-01/scripts/collect_results.py` |
| Figures | `python assignments/assignment-01/scripts/make_plots.py` |
| Model-only benchmark | `python assignments/assignment-01/scripts/benchmark.py --all-checkpoints --out assignments/assignment-01/report/benchmark.csv` |

Correctness: `python assignments/assignment-01/scripts/gradcheck.py` (analytic vs numerical gradients),
`python assignments/assignment-01/scripts/smoke_test.py` (full pipeline on synthetic data).

### 11.3 Cluster Notes (Prajna `a40`)

- Compute nodes have **no outbound network** — all wheels are installed once on
  the login node; `assignments/assignment-01/scripts/train_prajna.slurm` only import-checks and prints
  versions.
- The A40 driver is **CUDA 12.8**; the correct CuPy wheel is `cupy-cuda12x`
  (not `cupy-cuda13x`).
- The batch script **aborts** if a working GPU backend didn't come up, rather
  than crawling on CPU.

---

## 12. Sources

### Papers / Methods

| # | Reference | Used for |
|---|---|---|
| 1 | Dosovitskiy et al., *An Image is Worth 16x16 Words*, ICLR 2021 | ViT architecture design |
| 2 | Vaswani et al., *Attention Is All You Need*, NeurIPS 2017 | Scaled dot-product attention, encoder block |
| 3 | Xiong et al., *On Layer Normalization in the Transformer Architecture*, ICML 2020 | Pre-norm rationale |
| 4 | Ba, Kiros & Hinton, *Layer Normalization*, 2016 | LayerNorm forward/backward |
| 5 | Loshchilov & Hutter, *AdamW*, ICLR 2019 | Decoupled weight decay optimiser |

### Software

| Library | Version | Role |
|---|---|---|
| NumPy | 2.5.2 | All array math (CPU backend) |
| CuPy (`cupy-cuda12x`) | 14.2.0 | GPU array backend (no NN layers, no autodiff) |
| Pillow | 12.3.0 | Image decode + resize only |
| Matplotlib | 3.11.x | Report figures |
| tqdm | 4.65.x | Progress bar |
| Overleaf| --- | LaTeX |


### AI-Tool Usage

We used an AI coding assistant (Anthropic Claude, via Claude Code) as a supporting tool
during this assignment, primarily for debugging CuPy syntax errors, resolving pip and GPU
environment issues, and assisting with code and report-formatting issues. The implementation,
experiments, analysis, and interpretation were carried out and reviewed by the team. All math-
ematical derivations, including the backward pass for each layer, were independently verified
using numerical gradient checking, and all numerical results reported here were obtained from
our actual training and evaluation runs.

---

## Appendix: Complete Results Tables

### A.1 CC1 — Regularisation / Resolution Study

| Run | Input / patch | Depth | Dim | Heads | Params | MACs/img | Epochs | Best val | Final train | Train time (s) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `baseline` | 64 / 8 | 6 | 192 | 6 | 2,738,596 | 184.6 M | 30 | 0.334 | 0.871 | 5,423 |
| `reg64` | 64 / 8 | 6 | 192 | 6 | 2,738,596 | 184.6 M | 60→48 | 0.442 | 0.659 | 11,641 |
| `reg96` | 96 / 8 | 6 | 192 | 6 | 2,753,956 | 438.6 M | 48→38 | 0.462 | 0.667 | 17,728 |
| `reg128` | 128 / 16 | 6 | 192 | 6 | 2,849,188 | 191.7 M | 45→35 | 0.414 | 0.544 | 9,153 |

### A.2 CC2 — Model-Capacity Sweep

| Run | L | D | H | Params | MACs/img | FLOPs/img | Best val | acc / GFLOP | Train time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cc2_dim96` | 6 | 96 | 6 | 713,476 | 123.1 M | 246.2 M | 0.357 | 1.45 | 5,400 |
| `cc2_depth2` | 2 | 192 | 6 | 974,500 | 149.8 M | 299.5 M | 0.376 | 1.26 | 3,396 |
| `cc2_centre` | 6 | 192 | 6 | 2,753,956 | 438.6 M | 877.3 M | 0.421 | 0.48 | 11,292 |
| `cc2_heads12` | 6 | 192 | 12 | 2,753,956 | 438.6 M | 877.3 M | 0.420 | 0.48 | 12,739 |
| `cc2_depth12` | 12 | 192 | 6 | 5,423,140 | 871.9 M | 1,743.9 M | 0.451 | 0.26 | 22,541 |
| `cc2_dim384` | 6 | 384 | 6 | 10,816,228 | 1,646.9 M | 3,294.0 M | 0.452 | 0.14 | 33,331 |
| `reg96 (48 ep)` | 6 | 192 | 6 | 2,753,956 | 438.6 M | 877.3 M | 0.462 | 0.53 | 17,728 |

### A.3 CC3 — Data-Scaling Sweep

| Fraction | N_train | Sampling | Best val | Final train | Train time (s) |
|---:|---:|---|---:|---:|---:|
| 0.10 | 4,500 | uniform | 0.157 | 0.301 | 1,483 |
| 0.10 | 4,500 | non-uniform | 0.160 | 0.298 | 1,477 |
| 0.25 | 11,200 | uniform | 0.242 | 0.351 | 3,083 |
| 0.25 | 11,250 | non-uniform | 0.243 | 0.359 | 3,077 |
| 0.50 | 22,500 | uniform | 0.332 | 0.418 | 5,797 |
| 0.50 | 22,500 | non-uniform | 0.331 | 0.422 | 5,805 |
| 1.00 | 45,000 | uniform | 0.421 | 0.505 | 11,292 |

### A.4 Bonus — MLP Ratio Ablations

| Variant | Change | Params | FLOPs/img | Best val (30 ep) | Δ vs centre | acc / GFLOP |
|---|---|---:|---:|---:|---:|---:|
| `cc2_centre` | reg96, 30 ep | 2.75 M | 877 M | 0.421 | — | 0.480 |
| `bonus_mlp2` | mlp_ratio 4→2 | 1.87 M | 621 M | 0.419 | −0.2 pt | 0.674 |
| `bonus_mlp3` | mlp_ratio 4→3 | 2.31 M | 749 M | 0.413 | −0.8 pt | 0.551 |
| `bonus_mlp3_d4` | mlp_ratio 3 + depth 4 | 1.57 M | 503 M | 0.408 | −1.3 pt | 0.812 |
| `bonus_mlp2_d8` | mlp_ratio 2 + depth 8 | 2.46 M | 824 M | 0.417 | −0.4 pt | 0.506 |

### A.5 Latency Benchmark (all configs, model-only)

| Config | L | D | Params | MACs/img | Latency b=1 (ms) | Thrpt b=64 (img/s) | Fused QKV |
|---|---:|---:|---:|---:|---:|---:|---|
| `cc2_depth2` | 2 | 192 | 974,500 | 149.8 M | 3.14 | 1543 | No |
| `cc2_depth2+fused` | 2 | 192 | 974,500 | 149.8 M | 2.87 | 1557 | Yes |
| `cc2_dim96` | 6 | 96 | 713,476 | 123.1 M | 8.56 | 914 | No |
| `cc2_centre` / `reg96` | 6 | 192 | 2,753,956 | 438.6 M | 8.41 | 397 | No |
| `vit_reg96+fused` | 6 | 192 | 2,753,956 | 438.6 M | 7.58 | 400 | Yes |
| `cc2_heads12` | 6 | 192 | 2,753,956 | 438.6 M | 8.56 | 362 | No |
| `cc2_dim384` | 6 | 384 | 10,816,228 | 1.65 G | 12.07 | 128 | No |
| `cc2_depth12` | 12 | 192 | 5,423,140 | 871.9 M | 16.82 | 188 | No |
| `cc2_depth12+fused` | 12 | 192 | 5,423,140 | 871.9 M | 14.11 | 189 | Yes |
| `baseline` / `reg64` (64 px) | 6 | 192 | 2,738,596 | 184.6 M | 8.40 | 765 | No |
| `vit_baseline+fused` | 6 | 192 | 2,738,596 | 184.6 M | 7.70 | 769 | Yes |
| `reg128` (128 px, patch 16) | 6 | 192 | 2,849,188 | 191.7 M | 8.62 | 764 | No |

---

*Report generated from experiments on NVIDIA A40 (Prajna `a40` partition), CuPy
array backend, dataset = 100 classes × 500 images (45,000 train / 5,000 val).*
