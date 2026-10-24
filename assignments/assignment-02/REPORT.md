# GNR650 Assignment 2 — Self-Supervised Learning, Noisy-Label Linear Probing and Unknown-Class Detection

## 1. Summary
| item | final system |
|---|---|
| SSL method | **SimCLR**, implemented from scratch, trained from random initialisation on the 25 000 unlabelled images |
| Encoder | ResNet-18 variant (3×3 stride-2 stem, no max-pool), 11.17 M parameters, 128×128 input, 512-d feature |
| Classifier | one linear layer (512→50, 25 650 parameters) on the frozen, L2-normalised and standardised feature, trained with the Generalised Cross-Entropy loss and kNN label-reliability weights |
| Unknown class | label 50 if `z(energy)+z(prototype cosine) < τ`, τ = 40 % quantile of out-of-fold known-class scores |
| Cost of inference | 11.19 M parameters, 2.23 GMACs per forward pass; 4.45 GMACs (8.9 GFLOPs) per image with flip test-time augmentation |
| Measured speed | ≈120 images/s on an A100 (6 300 images in 52 s, incl. PNG decoding), ≈10 images/s on a loaded CPU node → far below the 1 h limit for any realistic test-set size |

No benchmark number was available, and the hidden test set was never used. All accuracies below are **cross-validation estimates on the 1 300 provided labelled images, scored against their (noisy) labels**; the true accuracy on clean labels is higher by an unknown amount (see §8).

## 2. Data and protocol
* `unlabelled_data`: 25 000 PNG photographs (≈500×375). `labelled_data`: 1 300 PNGs in 50 folders (18–30 per class), some labels wrong.
* Preprocessing (identical for training and `test.py`): convert to RGB, resize the short side to 160 px (bicubic), centre-crop 160×160, store as uint8; the encoder sees 128×128 (random-resized crops during training, antialiased resize at test time).
* Evaluation protocol: 5-fold stratified cross-validation over the labelled set (probe, baseline and ablations use the same folds). Because the validation labels are themselves noisy and there are only 1 300 images, the standard error of an accuracy is ≈1.3 points; differences below ≈2–3 points should not be over-interpreted.
* Unknown-class protocol: no unseen-class data is provided, so unseen classes are **simulated**: five times, 10 of the 50 classes are held out as "unknown", a probe is trained on the other 40 classes with 5-fold out-of-fold scoring, and AUROC / accuracy are measured between held-out known images and the unknown images.

## 3. Method and rationale

### 3.1 Encoder
ResNet-18 layout (stages of 2 basic blocks, widths 64/128/256/512, BatchNorm, ReLU, global average pooling) written from scratch; the 7×7/stride-2 stem + max-pool is replaced by a 3×3 stride-2 convolution because inputs are small (128 px) and the data set is small. Zero-initialised last BatchNorm of each block. 11 168 832 parameters. A ResNet was preferred over a ViT because convolutional inductive bias matters when only 25 k images are available.

### 3.2 Self-supervised learning (Core 1)
Two methods were implemented from scratch and compared:
* **SimCLR (chosen)**: two views per image, NT-Xent loss with temperature 0.5, projection head 512→512 (BatchNorm, ReLU)→128, batch 512 (1 022 negatives per anchor), SGD (Nesterov, momentum 0.9, lr 0.25, weight decay 1e-4), 10 warm-up epochs then cosine decay, bf16 autocast. Augmentations (implemented as batched GPU operations): random-resized-crop (scale 0.2–1) + flip, colour jitter (0.8, 0.8, 0.8, 0.2; p = 0.8), random grayscale (0.2), Gaussian blur (0.5).
* **DINO**: multi-crop (2 global 128 px, 4–6 local 64 px), EMA teacher (0.99→1 / 0.996→1), centring + sharpening, 4 096-d head, AdamW, bf16.
Why SimCLR: with only 25 k images, the explicit negatives of SimCLR gave a much stronger signal than DINO's self-distillation (§5).
The **submitted encoder** is the checkpoint of the 600-epoch SimCLR schedule (`configs/sc_T0.5_e600.yaml`) at **epoch 447**, where a wall-clock guard stopped the run (≈2.0 h; the cosine schedule had not reached zero learning rate).

### 3.3 Linear probe on noisy labels (Core 2)
Features: flip-averaged encoder output, L2-normalised, then standardised (mean/std of the training fold). A **single linear layer** is trained (full-batch Adam, 300 steps, cosine lr 0.02, weight decay 0.01). Noise handling:
* loss: **Generalised Cross-Entropy** (q = 0.7; bounded loss, robust to wrong labels), alternatives CE+label smoothing and Symmetric CE were tried;
* **soft label-reliability weights**: each sample is weighted by the (rescaled) probability that its given label receives from its 10 nearest neighbours in the frozen SSL feature space (leave-one-out); "hard" removal of suspicious samples was also tested.
The encoder is frozen, so the probe stays a single linear layer as required.

### 3.4 Unknown-class detection (Core 3)
For a test image with features `f` (L2-normalised) and logits `l`: `score = z(logsumexp(l)) + z(max_c cos(f, μ_c))` where `μ_c` are class means of the training features and `z(·)` standardises with mean/std of the out-of-fold known-class scores. If `score < τ` the label is 50 (Unknown), otherwise `argmax l`. τ is the **40 % quantile of the out-of-fold known-class scores**, a hedge chosen from the simulation table in §6.3 because the unknown fraction of the hidden test set is not known.

## 4. Trainable parameters, MACs, FLOPs (`scripts/complexity.py`, fvcore)
| component | parameters |
|---|---|
| ResNet-18 encoder (inference) | 11 168 832 |
| linear probe 512×50 + 50 | 25 650 |
| **total at inference** | **11 194 482** |
| SimCLR projection head (training only, discarded) | 329 344 |
| (training-time total) | 11 498 176 |

MACs per forward pass at 128×128: 2 226 585 600 (2.23 G). Per image with flip test-time augmentation (2 passes) + probe: 4.45 GMACs = **8.9 GFLOPs** (1 MAC = 2 FLOPs). Training cost: ≈16 s per epoch on one A100/A40 (11 s on A100 for the 300-epoch run).

## 5. SSL experiments (kNN accuracy of the teacher/encoder on the 1 300 noisy labels, leave-one-out, chance = 2 %)
| run | epochs | kNN acc |
|---|---|---|
| DINO ResNet-18, 128 px | 600 | 33.3 % |
| DINO ResNet-34, 128 px | 300 | 33.2 % |
| DINO ResNet-18, 160 px (224 px cache), 6 local crops | 232 (time limit) | 27.8 % |
| SimCLR T=0.2, 128 px | 300 | 39.4 % |
| SimCLR T=0.7, 128 px | 250 (stopped) | 39.3 % |
| SimCLR T=0.5, 128 px | 300 | 41.7 % |
| SimCLR T=0.5, ResNet-34 | 250 | 42.5 % |
| SimCLR T=0.5, 160 px | 288 (stopped) | 43.0 % (ep 274) |
| **SimCLR T=0.5, 600-epoch schedule (submitted, epoch 447)** | 447 | **43.8 %** (flip-TTA features; 44.2 % at epoch 424) |

Observations: (i) SimCLR beats DINO by ≈8–10 points on this small data set and trains 2–5× faster; (ii) temperature 0.5 is best; (iii) longer schedules, higher resolution and a deeper network each add ≈1–2 points but are close to the noise level; (iv) DINO plateaus after ≈200 epochs and a larger input resolution did *not* help it. An ensemble of two SimCLR encoders (R18+R34) gave 44.4 % kNN / 0.708 AUROC vs 43.8 % / 0.705 for the single model — within noise and twice the inference cost, so it was not used. The feature-collapse diagnostic (std of normalised features × √d) stayed ≈0.58–0.71 for DINO (no collapse).

## 6. Results of the final system

### 6.1 Noisy-label linear probe vs. supervised baseline (Core 2 comparison)
5-fold CV accuracy against the noisy labels:
| model | accuracy |
|---|---|
| **Baseline**: same ResNet-18 + linear head trained end-to-end *from scratch* on the noisy labelled data (100 epochs, SGD, similar crop/colour augmentation, same folds) | **15.5 %** (folds 12.6–17.7 %) |
| frozen SSL encoder + kNN (k=20) | 43.8 % |
| frozen SSL encoder + linear probe, CE + label smoothing, wd 1e-2 (no noise handling) | 39.5 % |
| frozen SSL encoder + linear probe, CE, wd 0.1 | 45.2 % |
| **frozen SSL encoder + linear probe, GCE + soft kNN weights, wd 1e-2 (submitted)** | **46.2 %** |
| best of 27 probe configurations (CE, soft, wd 0.1) | 46.3 % |

The self-supervised representation is **≈3× more accurate than training the same network from scratch on the 1 300 noisy labels** (46.2 % vs 15.5 %). Within the 27-configuration sweep (loss × {none, soft, hard cleaning} × weight decay) the mean accuracy was CE 43.3 %, GCE 44.7 %, SCE 43.4 % and none 41.7 %, soft 44.6 %, hard 45.2 %. **Honest caveat:** strong weight decay alone brings plain CE to 45.2 %, so for this encoder the robust loss/cleaning add only ≈1 point (within noise); the larger gap to the 39.5 % row is mostly regularisation. With the earlier DINO encoder the picture was similar (GCE+soft 36.7 % vs CE 30.6 %; hard cleaning *hurt*), so the benefit of cleaning is not stable across encoders.

Robustness to additional synthetic label noise on the training labels (validation labels unchanged):
| extra noise | CE, wd 1e-2, no cleaning | GCE + soft, wd 1e-2 |
|---|---|---|
| 0 % | 39.5 % | 46.2 % |
| 20 % | 36.2 % | 44.6 % |
| 40 % | 26.8 % | 41.5 % |
(the CE row uses the weakly regularised setting and is therefore not a fully tuned comparison; with extra noise the robust configuration loses only 4.7 points at 40 % noise.)

### 6.2 Unknown-class detection (held-out-class simulation, mean over 5 groups of 10 unseen classes)
| score | AUROC | | score | AUROC |
|---|---|---|---|---|
| max-softmax | 0.672 | | kNN (k=5) | 0.628 |
| max-logit | 0.681 | | Mahalanobis | 0.616 |
| energy | 0.682 | | class-prototype cosine | 0.699 |
| **energy + prototype (submitted)** | **0.705** | | max-softmax + prototype | 0.703 |
With the DINO features the best AUROC was 0.61–0.62, with the first SimCLR encoder 0.685.

### 6.3 Threshold choice
Held-out simulation of the 51-way accuracy of the submitted score for different rejection quantiles q (the fraction of known samples rejected) and unknown fractions u of the test set (the real u is unknown):
| q | known acc | unknown recall | acc, u=0.2 | u=0.35 | u=0.5 | u=0.65 |
|---|---|---|---|---|---|---|
| 0.2 | 0.437 | 0.489 | 0.447 | 0.455 | 0.463 | 0.471 |
| 0.3 | 0.405 | 0.597 | 0.444 | 0.473 | 0.501 | 0.530 |
| **0.4 (submitted)** | 0.364 | 0.694 | 0.430 | 0.479 | 0.529 | 0.578 |
| 0.5 | 0.318 | 0.778 | 0.410 | 0.479 | 0.548 | 0.617 |
| 0.6 | 0.264 | 0.830 | 0.377 | 0.462 | 0.547 | 0.632 |
q = 0.4 is within ≈0.02 of the best choice for u ≤ 0.35 and within ≈0.02–0.07 for larger u. Note "known acc" here is again measured against noisy labels and therefore *underestimates* true known-class accuracy; the optimum for a clean test set may be a somewhat smaller q.

## 7. Failed or negative experiments and lessons
1. **DINO on 25 k images** (planned as main method): 33 % vs 42–44 % for SimCLR; longer training (600 epochs), a bigger backbone (ResNet-34) and higher resolution (27.8 %, 3× slower) did not close the gap. Lesson: self-distillation methods tuned for ImageNet-scale data are data-hungry; compare methods on the target data before committing.
2. **Hard filtering of suspect labels** hurt with the DINO features (≈−1 point; with ~26 images per class it discards many correct but hard samples) and was neutral-to-positive with the SimCLR features; soft weighting was the safer choice.
3. **Distance-based unknown scores** (kNN, Mahalanobis) were worse than simple logit/prototype scores (0.62–0.63 vs 0.68–0.70) — with 26 reference images per class a density estimate is too sparse.
4. **Probe-side tricks** (8 augmented views per image, PCA whitening, probe+kNN ensemble, score combinations) gave no gains beyond noise: the bottleneck is the encoder.
5. **Engineering lesson:** the CUDA-13 PyTorch wheel could not run on the cluster's CUDA-12.4 driver (crash at the first CUDA call) and a pip "already satisfied" check silently kept the wrong build. Consequence: `setup.bash` selects the wheel from the driver's CUDA version and `test.py` self-tests the GPU and falls back to the CPU instead of crashing.
6. **Idea dropped for rule reasons:** using feature vectors of the unlabelled pool as a dense reference set for unknown-class detection looked very strong in an emulation (AUROC up to ≈0.8), but it uses the unlabelled data beyond SSL training, so it was not implemented.

## 8. Limitations and indicators
* Accuracies are measured against noisy labels with a 1 300-image validation set (±1.3 points); true clean accuracy is higher.
* Unknown-class detection is the weakest component (AUROC ≈0.7 in simulation); real performance depends on the unknown fraction of the hidden test set and on how similar the novel classes are to known classes.
* The submitted encoder was stopped at epoch 447 of 600 by a time guard; a completed schedule would probably be slightly better.
* Training the final encoder took ≈2 GPU-hours; all SSL experiments together used roughly 22 GPU-hours on A100/A40/L40S nodes.

## 9. Reproducibility
`bash setup.bash` then `python test.py --test-csv … --output-path …`; see `README.md`. Seeds are fixed (0) for the encoder, folds and simulations. Sources and AI-tool disclosure: `SOURCES.md`.
