# Vision Transformer from Scratch — Technical Report

**GNR650 — Advanced Topics in Deep Learning for Image Analysis, Programming Assignment 1**

Every layer — LayerNorm, Linear, GELU, multi-head self-attention, patch tokenizer,
softmax cross-entropy, AdamW — is implemented from scratch with a hand-derived
`forward()` and `backward()` against a NumPy-compatible array API. There is no
PyTorch/TensorFlow/JAX and no automatic differentiation anywhere; array math runs
on CuPy (GPU) when usable and NumPy (CPU) otherwise, chosen at import time. Every
backward pass is checked against finite-difference gradients (`scripts/gradcheck.py`).

### Summary of results

- **Submitted model `reg96`** (96 px, 6 layers, D = 192, 6 heads, 2.75 M params,
  438.6 M MACs / 877.3 M FLOPs per image): **validation accuracy 0.462** on a
  held-out 5,000-image split; full test-set inference in **~1.7 min on an A40**
  (≈ 35× inside the 1-hour budget).
- **Model scaling (CC2):** capacity helps with sharp diminishing returns; **depth
  is ~1.9× more FLOP-efficient than width**; head count is irrelevant at fixed D.
- **Data scaling (CC3):** accuracy still rising at 100 % of the data
  (`val_error ∝ N^{-0.16}`) — the model is **data-limited, not capacity-limited**;
  stratified vs non-stratified subsampling makes no measurable difference.
- **Bonus:** fused Q/K/V projection cuts single-sample latency **−11 %**,
  bit-identically (B1); halving the MLP ratio removes **29 % of FLOPs for −0.2
  accuracy points** (B2).

---

## 0. Required-items checklist (Assignment §5)

| Required in the report | Section |
|---|---|
| Model architecture + rationale | §1 |
| Total trainable parameters | §2 (also printed by `test.py`) |
| MACs and FLOPs per forward pass | §2 (`src/vit/flops.py`) |
| Training/validation performance across epochs | §4–§6 (data: `checkpoints/*_history.json`) |
| Training/validation loss & accuracy plots | §4–§6 (`report/figures/curves_*.png`) |
| Inference latency and throughput | §7 |
| Experimental results — model scaling | §5 (`report/results_cc2.md`, `figures/cc2_*.png`) |
| Experimental results — data scaling | §6 (`report/results_cc3.md`, `figures/cc3_*.png`) |
| Additional key indicators | §8 |
| ≥ 1 failed design decision + what was learned | §9 (five) |
| `test.py` prints accuracy, total inference time, throughput, MACs, FLOPs, #params | §7 / §11 (also prints per-image latency) |
| Sources list | `SOURCES.md` |

---

## 1. Architecture and rationale

Standard ViT (Dosovitskiy et al., 2021), **pre-norm** encoder:

```
image (3, S, S)
  → non-overlapping P×P patch tokenizer: reshape to (N, 3·P·P), Linear → (N, D)     [src/vit/patch_embed.py]
  → prepend learnable [CLS] token; add learnable positional embedding (N+1, D)      [src/vit/model.py]
  → L × TransformerBlock:                                                            [src/vit/block.py]
        x = x + MHSA(LayerNorm(x))          (residual 1)
        x = x + MLP(LayerNorm(x))           (residual 2)   MLP = Linear→GELU→Linear, hidden = 4D
  → LayerNorm → take [CLS] row → Linear head → logits (num_classes)
```

- **Multi-head self-attention** (`src/vit/attention.py`): separate Q/K/V/out
  `Linear`s, `H` heads of dim `D/H`, scaled dot-product
  `softmax(QKᵀ/√(D/H))·V`, hand-derived backward (softmax Jacobian-vector
  product; verified numerically).
- **Pre-norm, not post-norm** (LayerNorm *before* each sub-layer). A post-norm
  version of the same architecture had exploding gradients at depth ≥ 4 without a
  long warm-up; pre-norm keeps an identity path input→output and trained stably
  out of the box (Xiong et al., 2020). See §9.
- **Tokenizer**: non-overlapping patch projection — the simplest ViT tokenizer,
  used as the baseline against which the bonus tokenizer study is compared.
- **Optimiser**: AdamW from scratch (`src/vit/optim.py`), decoupled weight decay,
  cosine LR decay with linear warm-up (`train.py::lr_at`).
- **Correctness**: every layer's analytic backward is checked against
  central-difference numerical gradients in `scripts/gradcheck.py` (double
  precision, forced CPU) — all pass.

### Final submitted model — `reg96` (`configs/reg96.json`)

| S | patch | token grid | D | L | H | MLP ratio | dropout | weight decay | label smoothing |
|---|---|---|---|---|---|---|---|---|---|
| 96 | 8 | 12×12 (145 tokens incl. CLS) | 192 | 6 | 6 | 4.0 | 0.2 | 0.1 | 0.1 |

Training: AdamW lr 3e-4, 5-epoch linear warm-up + cosine decay, batch 64, up to
48 epochs with early stopping (patience) on validation accuracy; train-time
augmentation (§3). `test.py` loads `checkpoints/vit_reg96.npz` by default.

---

## 2. Parameter count, MACs, FLOPs

Analytic accounting in `src/vit/flops.py` (1 MAC = 1 multiply + 1 add = 2 FLOPs;
counts all matmuls — patch projection, Q/K/V/out, the two attention matmuls, the
MLP; elementwise ops reported separately as negligible).

| Model | Params | MACs / image | FLOPs / image |
|---|---:|---:|---:|
| `baseline` / `reg64` (64px, D192, L6, H6) | 2,738,596 | 184.6 M | 369.3 M |
| **`reg96` (submitted)** (96px, D192, L6, H6) | **2,753,956** | **438.6 M** | **877.3 M** |
| `reg128` (128px/patch16, D192, L6, H6) | 2,849,188 | 191.7 M | 383.4 M |

Per-forward MACs breakdown for `reg96` is in §8.

---

## 3. Training methodology

- **Data.** 100 classes × 500 images (ImageNet-100-style, variable native
  resolution). 90/10 **stratified** train/val split → 45,000 train / 5,000 val
  (`src/data/dataloader.py::stratified_split`). The split is fixed by seed and,
  for CC3, taken *before* subsampling so the val set is identical across all runs.
- **Preprocessing.** Decode + resize to S×S (bilinear); images cached in RAM as
  `uint8` H,W,C (decode once, not every epoch).
- **Train-time augmentation** (`src/data/dataset.py::make_train_transform`, pure
  NumPy, applied fresh every epoch): reflect-pad ±(S/8) → random S×S crop →
  random horizontal flip → random erasing (p 0.25) → normalise (ImageNet stats).
- **Eval preprocessing** (`make_eval_transform`): resize + normalise only,
  deterministic, byte-identical to the pre-augmentation pipeline — used by the
  validation pass and `test.py`.
- **Regularisation.** dropout 0.2 (incl. patch-embed), weight decay 0.1, label
  smoothing 0.1.
- **Schedule.** AdamW, lr 3e-4, linear warm-up 5 epochs then cosine decay to 0,
  batch 64, early stopping on val accuracy (keeps the best-val checkpoint).
- **Compute.** Single NVIDIA A40, CuPy array backend (drop-in NumPy-API array
  library — no NN layers, no autodiff). ~260 img/s fwd+bwd for the 64px config,
  ~130 img/s for 96px.

---

## 4. Core Component 1 — implementation + baseline, and the regularisation study

### 4.1 Baseline (`configs/baseline.json`, no augmentation, dropout 0.1)

30 epochs. **Best val accuracy 0.334** (epoch ~17); final train accuracy 0.871.
Validation loss bottoms at 2.79 (epoch 13) then *rises* to 3.35 while training
loss keeps falling — textbook overfitting (2.74 M params, ~405 train images per
class, no augmentation, ViT has no locality prior). See `report/figures/curves_vit_baseline.png`.

### 4.2 Regularisation + resolution study

Same architecture family, adding augmentation + stronger regularisation + a longer
schedule, then varying input resolution / token grid.

| Run | Input / patch | Token grid | Params | MACs/img | Best val acc | Final train acc | train−val gap |
|---|---|---|---:|---:|---:|---:|---:|
| `baseline` | 64 / 8 | 8×8 | 2.74 M | 184.6 M | 0.334 | 0.871 | 0.54 |
| `reg64` | 64 / 8 | 8×8 | 2.74 M | 184.6 M | 0.442 | 0.659 | 0.22 |
| **`reg96`** | 96 / 8 | 12×12 | 2.75 M | 438.6 M | **0.462** | 0.667 | 0.21 |
| `reg128` | 128 / 16 | 8×8 | 2.85 M | 191.7 M | 0.414 | 0.544 | 0.13 |

_(table: `report/results_regstudy.md`; curves: `report/figures/curves_vit_reg*.png`)_

Findings:
1. **Regularisation + augmentation alone: +10.8 accuracy points** (`reg64` vs
   `baseline`) at *identical* parameters and per-step compute. The train−val gap
   collapses 0.54 → 0.22 and val loss stops diverging.
2. **`reg128` (128px, patch 16) is *worse* than `reg64`** despite 4× the pixels
   at ~equal MACs — a 16×16 patch is linearly projected to 192-d, so the model
   still sees a coarse 8×8 token grid, just of blurrier patches. **Token-grid
   density matters more than raw input resolution.**
3. **`reg96` (finer 12×12 grid) is best, but only +2 points over `reg64` for 2.4×
   the MACs** — sharply diminishing returns from resolution at this data scale.
4. All regularised runs early-stopped → the current augmentation strength is
   saturated; more epochs alone won't help.

---

## 5. Core Component 2 — model-capacity scaling

**Protocol.** Hold the `reg96` recipe fixed (96px, augmentation, dropout 0.2, wd
0.1, label smoothing 0.1); identical **30-epoch budget** + early stopping for
every run (`train.py --override`). Vary **one** architectural axis per run;
`cc2_centre` = the reg96 config re-run at the 30-epoch budget so the whole curve
is at a matched budget.

| run | L | D | H | params | MACs/img | FLOPs/img | best val acc | acc / GFLOP | train time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cc2_dim96` | 6 | 96 | 6 | 0.71 M | 123.1 M | 246.2 M | 0.357 | 1.45 | 1.5 h |
| `cc2_depth2` | 2 | 192 | 6 | 0.97 M | 149.8 M | 299.5 M | 0.376 | 1.26 | 0.9 h |
| `cc2_centre` | 6 | 192 | 6 | 2.75 M | 438.6 M | 877.3 M | 0.421 | 0.48 | 3.1 h |
| `cc2_heads12` | 6 | 192 | 12 | 2.75 M | 438.6 M | 877.3 M | 0.420 | 0.48 | 3.5 h |
| `cc2_depth12` | 12 | 192 | 6 | 5.42 M | 871.9 M | 1.74 G | **0.451** | 0.26 | 6.3 h |
| `cc2_dim384` | 6 | 384 | 6 | 10.82 M | 1.65 G | 3.29 G | **0.452** | 0.14 | 9.3 h |
| _reg96 (48 ep, submitted)_ | 6 | 192 | 6 | 2.75 M | 438.6 M | 877.3 M | _0.462_ | _0.53_ | _4.9 h_ |

_(table: `report/results_cc2.md`; figures: `report/figures/cc2_acc_vs_params.png`,
`cc2_acc_vs_flops.png`, `cc2_acc_vs_latency.png`, `cc2_efficiency.png`; per-run
curves `curves_cc2_*.png`. Model-only latency/throughput per config from
`scripts/benchmark.py` → `report/benchmark.csv`.)_

**Findings.**

1. **Capacity helps, with strong diminishing returns.** Best val rises
   monotonically 0.357 → 0.452 across a 15× parameter range, but the marginal
   return collapses: 0.71 M → 2.75 M params buys **+6.4 points**, 2.75 M → 10.8 M
   buys only **+3.1 points** for 3.75× the FLOPs.
2. **Depth is ~2× more FLOP-efficient than width.** `cc2_depth12` reaches 0.451
   at 872 M MACs; `cc2_dim384` reaches an identical 0.452 at 1.65 G MACs — the
   same accuracy for **1.9× the compute**. If capacity must be added, add layers,
   not width.
3. **Head count is nearly irrelevant** at fixed `D`: 6 heads → 0.421, 12 heads →
   0.420 (identical MACs; 12 heads was slightly *slower* in wall-time — more,
   smaller matmuls). `D/H` of 16 or 32 both work.
4. **Width matters more than depth at the low end.** `cc2_depth2` (2 wide layers,
   0.376) beats `cc2_dim96` (6 narrow layers, 0.357) despite fewer parameters —
   below `D ≈ 128` the per-token representation is the bottleneck, not the number
   of blocks.
5. The 30-epoch cap under-trains (reg96 at 48 epochs = 0.462 vs `cc2_centre` at
   30 = 0.421) but **preserves the ranking**, which is what the controlled sweep
   requires.

**Conclusion.** At 45 k images the model is *not* capacity-limited in the regime
that matters — a 2.75 M-param / 439 M-MAC network captures most of the achievable
accuracy, and 4× the parameters buys ~3 points. The efficient scaling direction
is **more depth**, and increasing the head count is wasted compute.

---

## 6. Core Component 3 — data scaling

**Protocol.** Hold the `reg96` architecture + recipe fixed (30-epoch budget); vary
the amount of **training** data via `--fraction` and the sampling scheme via
`--sampling`: **uniform** = per-class stratified subsample (class balance kept),
**non-uniform** = pooled random subsample (balance drifts). The 5,000-image
stratified validation set is taken *before* subsampling, so it is identical for
every run. `cc2_centre` is the budget-matched 100 % / uniform point.

| fraction | N_train | uniform — best val | non-uniform — best val | train time (uni) |
|---:|---:|---:|---:|---:|
| 0.10 | 4,500 | 0.157 | 0.160 | 0.4 h |
| 0.25 | 11,200 | 0.242 | 0.243 | 0.9 h |
| 0.50 | 22,500 | 0.332 | 0.331 | 1.6 h |
| 1.00 | 45,000 | 0.421 (`cc2_centre`) | — | 3.1 h |

_(table: `report/results_cc3.md`; figures:
`report/figures/cc3_acc_vs_fraction.png`, `cc3_scaling_law.png`; per-run curves
`curves_cc3_*.png`. reg96 at 48 epochs / 100 % = 0.462, shown as an off-budget
reference marker.)_

**Findings.**

1. **Accuracy improves strongly and steadily with data — no saturation yet.**
   4.5 k → 11.2 k → 22.5 k → 45 k images: best val 0.157 → 0.242 → 0.332 → 0.421.
   Each ~2× of data adds **~8–9 accuracy points** across the whole range, and the
   slope is still steep at 100 %.
2. **The empirical scaling law fits.** `val_error ≈ a·N^(−b)` with
   **b ≈ 0.16** (log-log least-squares over the four budget-matched points,
   `report/figures/cc3_scaling_law.png`). The small exponent means error falls
   slowly with data — roughly a 10× increase in data to halve the error —
   consistent with a from-scratch ViT that lacks the CNN's inductive priors.
3. **This is the mirror image of CC2.** Capacity gives sharply diminishing
   returns (§5) while data does not → the model is **data-limited, not
   capacity-limited**. The highest-value next step is more/effective data
   (stronger augmentation as pseudo-data, MixUp/CutMix), not a bigger network.
4. **Uniform vs non-uniform sampling makes no measurable difference** — ≤ 0.3
   points at every fraction, within run-to-run noise. Reason: with 100 classes
   and pooled-random sampling of ≥ 4,500 images, every class still receives
   ~45 ± 7 images (Poisson), so the induced imbalance is mild and the stratified
   val set + label smoothing absorb it. The naive expectation that non-stratified
   subsampling hurts classification does **not** hold at these fractions / class
   counts; it would likely appear only at ≪ 2 % data or with far more classes.
5. Training time scales ~linearly with N at fixed epochs (0.4 → 0.9 → 1.6 →
   3.1 h).

---

## 7. Inference latency and throughput

**End-to-end** (`test.py` on the 16,700-image stand-in test set, A40, threaded
decode):

| model | total time | latency | throughput | MACs/img | FLOPs/img | params |
|---|---:|---:|---:|---:|---:|---:|
| `reg96` (submitted) | 103 s | 6.19 ms/img | 161.7 img/s | 438.6 M | 877.3 M | 2,753,956 |

≈ **35× inside the 1-hour limit**. `test.py`'s timed loop includes PNG decode; an
earlier version was decode-bound (438 s), fixed with a `num_workers` thread pool
in the DataLoader (§9).

**Model-only** (`scripts/benchmark.py`, random in-memory batches on the A40 —
batch 1 for latency, batch 64 for throughput; `report/benchmark.csv`):

| config | L | D | MACs/img | latency (ms, b=1) | throughput (img/s, b=64) |
|---|---:|---:|---:|---:|---:|
| `cc2_depth2` | 2 | 192 | 149.8 M | **3.14** | **1543** |
| `cc2_dim96` | 6 | 96 | 123.1 M | 8.56 | 914 |
| `cc2_centre` / `reg96` | 6 | 192 | 438.6 M | 8.41 | 397 |
| `cc2_heads12` | 6 | 192 | 438.6 M | 8.56 | 362 |
| `cc2_dim384` | 6 | 384 | 1.65 G | 12.07 | 128 |
| `cc2_depth12` | 12 | 192 | 871.9 M | 16.82 | 188 |
| `baseline`/`reg64` (64 px) | 6 | 192 | 184.6 M | 8.40 | 765 |
| `reg128` (128 px, patch 16) | 6 | 192 | 191.7 M | 8.62 | 764 |

**Theory vs. reality — the key latency finding.** At **batch 1**, latency is
*not* proportional to FLOPs: every 6-layer config sits at ~8.4 ms whether it does
123 M or 439 M MACs, and even the 64 px models (< half the FLOPs) show the same
~8.4 ms. Latency instead tracks **depth** — `cc2_depth2` is 3.1 ms, `cc2_depth12`
is 16.8 ms, ≈ 2.7 ms per additional pair of layers. The forward pass issues many
small CuPy kernels per block (separate Q/K/V/out projections, per-head
transposes/`ascontiguousarray` copies, LayerNorm, GELU); at batch 1 the GPU is
**kernel-launch-overhead-bound**, idling between launches, so ~1.4 ms/layer of
fixed overhead dominates. Compute only becomes the bottleneck once the matmuls
are large (`cc2_dim384`, D = 384). At **batch 64** the overhead amortises and
throughput does track FLOPs (765 → 397 img/s for 369 M → 877 M FLOPs ≈ 2.1×;
`cc2_dim384` 8.9× the FLOPs runs 6× slower — big matmuls use the GPU better).
This directly motivates the profiling/optimisation bonus: fusing Q/K/V into one
matmul and removing the head-reshape copies cuts the per-block launch count, which
is what batch-1 latency is made of.

---

## 8. Additional key indicators

- **Accuracy per GFLOP** (`report/figures/cc2_efficiency.png`). CC1 study:
  `reg64` 0.442 / 0.37 GFLOP ≈ **1.20**, `reg96` 0.462 / 0.88 GFLOP ≈ **0.53**.
  CC2 (30-epoch budget): the small models are the most FLOP-efficient
  (`cc2_dim96` ≈ 1.45, `cc2_depth2` ≈ 1.26) and the big ones the least
  (`cc2_depth12` ≈ 0.52, `cc2_dim384` ≈ 0.27) — accuracy-per-FLOP roughly halves
  each time capacity doubles.
- **Depth-vs-width efficiency (CC2).** At matched accuracy (~0.45), the
  deep model needs **1.9× fewer FLOPs** than the wide model — depth is the
  efficient axis.
- **Empirical data-scaling exponent (CC3).** `val_error ∝ N^(−b)`, **b ≈ 0.16**.
- **Data-limited, not capacity-limited.** CC2 marginal return: +3.1 pts for +8 M
  params; CC3 marginal return: +8–9 pts per 2× data, still rising at 100 %.
- **Latency ∝ depth, throughput ∝ FLOPs (§7).** At batch 1 the model is
  kernel-launch-bound (~1.4 ms/layer fixed overhead), so 64 px and 96 px configs
  have identical 8.4 ms latency despite a 2× FLOP difference; the FLOP cost only
  shows up in batch-64 throughput. Theoretical MACs are a good throughput proxy
  but a poor single-sample latency proxy for this implementation.
- **Per-forward MACs breakdown** for `reg96` (`flops.count_macs`
  `breakdown_per_sample`): tokenizer vs the 6 transformer blocks vs head; within
  a block, Q/K/V/out projections vs the two attention matmuls vs the MLP — the
  MLP and the 4 projections dominate; used to motivate the compute-efficiency
  bonus.
- **Overfitting gap (train − val).** CC1: 0.54 (baseline) → 0.21 (reg96). CC2 at
  30 ep: 0.02 (`cc2_dim96`) → 0.11 (`cc2_depth12`) → 0.21 (`cc2_dim384`) — bigger
  models start to over-fit again within the fixed budget. CC3: shrinks as data
  grows (0.14 at 10 % → 0.09 at 50 %).

---

## 9. Failed design decisions / experiments (and what was learned)

1. **Post-norm Transformer block.** Exploding gradients within a few epochs at
   depth ≥ 4 without a long warm-up. *Why:* residual signal passes through a
   LayerNorm every layer, so gradient scale compounds with depth. *Learned:*
   pre-norm's identity path is what makes a from-scratch ViT trainable without
   warm-up tricks. Switched to pre-norm everywhere.
2. **Baseline with no augmentation.** Catastrophic overfitting (train 0.87 / val
   0.33, val loss diverging). *Learned:* a 2.7 M-param ViT on ~405 images/class
   has no chance without augmentation + strong regularisation; that alone was
   worth +10.8 points.
3. **Higher resolution with a coarse token grid (`reg128`, 128px/patch16).**
   *Worse* than 64px at equal compute. *Learned:* the linear patch projection is
   an information bottleneck — for a ViT, token-grid density beats raw pixels.
4. **`test.py` inference time was 90 % PNG decode**, not the model (438 s for a
   185 M-MAC network). *Learned:* always separate data-loading cost from model
   cost when reporting latency; fixed with a threaded DataLoader (438 → 96 s) and
   a decode-free `scripts/benchmark.py` for the model-only numbers.
5. **`cupy-cuda13x`** (the brief says "CUDA 13.x") silently fell back to CPU — the
   A40 nodes' driver is CUDA 12.8. *Learned:* pin the CuPy wheel to the actual
   driver series and add a hard "GPU backend must be live" assertion so a
   multi-hour job never crawls on CPU unnoticed.

---

## 10. Bonus components

Scope: **B1** (profiling + optimisation), **B2** (compute-efficient design),
**B4** (leaderboard), **B5** (analysis). B3 (alternative tokenizer) not attempted.

### B1 — Transformer profiling & optimisation

**Profiling** (`scripts/profile_forward.py`, one transformer block on the A40,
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
time is the *sum of ~15 small kernel launches* — LayerNorm ×2, GELU, the head
reshapes + `ascontiguousarray` copies, and 3 separate Q/K/V matmuls all cost
launch overhead, not FLOPs. This is why CC2 saw batch-1 latency ∝ depth and
independent of FLOPs (§7). At **batch 64** the picture flips entirely: `MLP fc2`
(8.9 ms) + GELU (2.5 ms) dominate — now it is compute-bound.

**Optimisation — fused Q/K/V.** Replace the three `Linear(D→D)` with one
`Linear(D→3D)` (weight `[W_q | W_k | W_v]`) and drop the explicit
`ascontiguousarray` copies around the head reshapes. Mathematically identical —
`np.allclose(logits_fused, logits_split)` gives **max abs diff 0.0** on
`vit_reg96.npz`, and `load_state_dict` converts existing checkpoints into either
layout, so no retraining. `scripts/gradcheck.py` covers the fused backward.

**Before / after** (`scripts/benchmark.py --both`, A40, model-only):

| model | latency b=1 (ms) | Δ | throughput b=64 (img/s) | Δ |
|---|---:|---:|---:|---:|
| `reg96` (depth 6) | 8.52 → **7.58** | **−11 %** | 397 → 400 | +0.8 % |
| `baseline` (depth 6, 64 px) | 8.64 → 7.70 | −11 % | 765 → 769 | +0.5 % |
| `cc2_depth2` | 3.12 → 2.87 | −8 % | 1544 → 1557 | +0.8 % |
| `cc2_depth12` | 15.83 → 14.11 | −11 % | 188 → 189 | +0.7 % |

The fused path removes ~2 launches + 2 copies per block; the gain is a flat
~11 % of single-sample latency (throughput is unchanged, as expected — same
FLOPs). `test.py` now builds the model fused by default (`--no-fused-qkv` to
opt out). The profile also names the next targets: for **throughput** the MLP
(→ B2), for **latency** the elementwise/reshape launch count.

### B2 — Compute-efficient design

The MLP is **59 %** of per-block MACs (Q/K/V/out 30 %, attention matmuls 11 %), so
`mlp_ratio` is the FLOP lever. Ablations at the 30-epoch budget, else = `reg96`;
compare against `cc2_centre` (= `reg96` config at the *same* 30-epoch budget,
val 0.421). Table: `report/results_bonus.md`; Pareto: `report/figures/bonus_pareto.png`.

| variant | change | params | FLOPs/img | Δ FLOPs | best val (30 ep) | Δ vs `cc2_centre` | latency b=1 | thrpt b=64 | acc / GFLOP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cc2_centre` | reg96 config, 30 ep | 2.75 M | 877 M | — | 0.421 | — | 8.7 ms | 397 /s | 0.480 |
| **`bonus_mlp2`** | `mlp_ratio` 4→2 | **1.87 M** | **621 M** | **−29 %** | **0.419** | **−0.2 pt** | 8.9 ms | **566 /s** | 0.674 |
| `bonus_mlp3` | `mlp_ratio` 4→3 | 2.31 M | 749 M | −15 % | 0.413 | −0.8 pt | 8.7 ms | 466 /s | 0.551 |
| `bonus_mlp3_d4` | `mlp_ratio` 3 + depth 4 | 1.57 M | 503 M | **−43 %** | 0.408 | −1.3 pt | **6.0 ms** | **742 /s** | **0.812** |
| `bonus_mlp2_d8` | `mlp_ratio` 2 + depth 8 | 2.46 M | 824 M | −6 % | 0.417 | −0.4 pt | 11.8 ms | 412 /s | 0.506 |

**Findings.**
1. **The MLP is heavily over-provisioned for this data scale.** Halving
   `mlp_ratio` (4→2) costs **0.2 validation points** for a **−29 % FLOP / −32 %
   parameter** reduction, and **+43 % throughput** (566 vs 397 img/s) — batch-1
   latency is unchanged (still 6 layers → same launch count, per B1) but the
   batch-64 MLP matmul is halved.
2. **`bonus_mlp3_d4` is the accuracy/FLOP optimum** among configs that stay above
   0.40 val: 0.81 acc/GFLOP (vs 0.48 for `cc2_centre`), −43 % compute, −1.3 pts,
   *and* the lowest latency (6.0 ms, 4 layers).
3. **Spending the saved FLOPs on depth does not pay** — `bonus_mlp2_d8` (thin MLP
   + 8 layers, ≈ same FLOPs as reg96) reaches only 0.417, no better than the
   plain thin-MLP `bonus_mlp2`, and it costs the depth latency tax (11.8 ms).
4. Consistent with CC2 (§5): capacity is not the bottleneck, so trimming it is
   cheap. The efficient recipe is **thin MLP (ratio 2), keep depth**.

### B4 — Accuracy-efficiency leaderboard

`accuracy / GFLOPs` for every model (higher = better):

| model | best val | FLOPs/img | **acc / GFLOP** |
|---|---:|---:|---:|
| `cc2_dim96` (CC2) | 0.357 | 246 M | 1.45 |
| `cc2_depth2` (CC2) | 0.376 | 300 M | 1.26 |
| **`bonus_mlp3_d4`** | 0.408 | 503 M | **0.81** |
| `bonus_mlp2` | 0.419 | 621 M | 0.67 |
| `bonus_mlp3` | 0.413 | 749 M | 0.55 |
| **`reg96` (submitted, 48 ep)** | **0.462** | 877 M | 0.53 |
| `cc2_centre` (reg96, 30 ep) | 0.421 | 877 M | 0.48 |
| `cc2_depth12` (CC2) | 0.451 | 1.74 G | 0.26 |
| `cc2_dim384` (CC2) | 0.452 | 3.29 G | 0.13 |

**`reg96` is the submission model** (`test.py` default, `checkpoints/vit_reg96.npz`)
— it has the highest raw validation accuracy (0.462), and it is kept fixed. The
bonus variants are an efficiency study, not replacements. On a *matched* 30-epoch
budget the thin-MLP `bonus_mlp2` ties `cc2_centre` (0.419 vs 0.421) at −29 %
compute and +43 % throughput, so the near-parity holds without needing a longer
schedule. If the course provides an accuracy/efficiency leaderboard metric such
as `accuracy / FLOPs`, `bonus_mlp3_d4` (0.81) and `bonus_mlp2` (0.67) are the
entries; `reg96` (0.53) leads on raw accuracy.

### B5 — Model analysis & insights

`scripts/analyze_model.py` on `vit_reg96.npz`.

- **Attention distance grows with depth** — mean attended patch distance
  5.68 → 6.34 (layers 1 → 6): later layers integrate more globally, the classic
  ViT behaviour, emerging here even from scratch on 45 k images.
  `report/figures/analysis_attn_distance_entropy.png`.
- **Attention entropy is U-shaped** — 4.24 (L1) → 4.01 (L3) → 4.72 (L6): middle
  layers are the most focused, the final layer the most diffuse (broad
  aggregation into `[CLS]`).
- **`[CLS]` attention maps** (`analysis_cls_attention.png`) — last-layer CLS→patch
  attention overlaid on validation images.
- **Positional embeddings recover 2-D structure** — the learned position-embedding
  cosine-similarity matrix (`analysis_pos_embed.png`) shows each position most
  similar to its grid neighbours despite no such prior at init.
- **Per-class accuracy + confusions** (`report/analysis.md`,
  `analysis_per_class_acc.png`). Overall val 0.462 (macro = micro). The spread is
  wide: the hardest 8 classes sit at 0.10–0.20 (e.g. `n03838899` 0.10,
  `n03047690` 0.12) — mostly man-made-object classes. The dominant error is a
  bidirectional confusion between `n03535780` ↔ `n03888605` (19× and 10×), a
  genuinely near-duplicate pair; other top confusions are semantically close
  animal pairs (`n02114548`→`n02120079`, `n02111277`→`n02108551`).

## 11. Reproducibility

### Grading procedure

```
bash setup.bash
python test.py --test-path <absolute-path-to-test-dir>
```

`setup.bash` installs NumPy / Pillow / Matplotlib / tqdm and, if an NVIDIA GPU is
present, the matching `cupy-cudaXXx` wheel (best-effort; the code falls back to
NumPy CPU if it is absent or unusable — set `VIT_DISABLE_CUPY=1` to force CPU).
`test.py` loads `checkpoints/vit_reg96.npz` by default and prints test accuracy,
total inference time, per-image latency, throughput, MACs, FLOPs and the trainable
parameter count. It builds the model with the fused-Q/K/V path by default
(bit-identical to the trained split weights, ~11 % lower single-sample latency;
`--no-fused-qkv` disables it). Full test-set inference is ~1.7 min on an A40 and
an estimated ~10–15 min on CPU alone — comfortably inside the 1-hour limit either
way.

### Training / experiments (Prajna `a40`, 1 GPU each)

Training / sweeps (Prajna `a40`, 1 GPU each):

| what | command |
|---|---|
| a single config | `sbatch scripts/train_prajna.slurm configs/reg96.json` |
| a named run | `sbatch --job-name=<n> scripts/run_experiment.slurm <n> --config … --override …` |
| CC2 + CC3 sweeps (cap-aware) | `bash scripts/submit_sweep.sh` (repeat as jobs finish) |
| collect tables | `python scripts/collect_results.py` |
| figures | `python scripts/make_plots.py` |
| model-only latency/throughput | `python scripts/benchmark.py --all-checkpoints --out report/benchmark.csv` |

Correctness: `python scripts/gradcheck.py` (analytic vs numerical gradients),
`python scripts/smoke_test.py` (full pipeline on synthetic data).

Sources: `SOURCES.md`. Detailed narrative of every experiment and failure:
`report/experiments_log.md`.
