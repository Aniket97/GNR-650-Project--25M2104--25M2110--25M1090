# Sources

Per the assignment's "Listing down all the sources used" requirement, this
lists every external resource consulted or relied on while building this
Vision Transformer from scratch.

## Papers / methods

| # | Reference | Used for |
|---|---|---|
| 1 | Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021 | Overall ViT design: patch tokenizer, [CLS] token, learnable positional embeddings, encoder stack, classification head. |
| 2 | Vaswani et al., *Attention Is All You Need*, NeurIPS 2017 | Scaled dot-product attention, multi-head attention, the encoder block structure. |
| 3 | Xiong et al., *On Layer Normalization in the Transformer Architecture*, ICML 2020 | Pre-norm vs post-norm; rationale for pre-norm (stable from-scratch training without long warm-up). Recorded as our "failed design decision". |
| 4 | Ba, Kiros & Hinton, *Layer Normalization*, 2016 | LayerNorm forward and the analytic backward formula (`src/vit/layers.py`). |
| 5 | Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (AdamW), ICLR 2019 | AdamW optimiser with decoupled weight decay (`src/vit/optim.py`). |
| 6 | Hendrycks & Gimpel, *Gaussian Error Linear Units (GELUs)*, 2016 | GELU activation (tanh approximation) and its derivative (`src/vit/layers.py`). |
| 7 | Touvron et al., *Training data-efficient image transformers & distillation through attention* (DeiT), ICML 2021 | Regularisation/augmentation recipe for from-scratch ViT training on limited data (label smoothing, strong augmentation, longer schedules). |
| 8 | Zhang et al., *mixup: Beyond Empirical Risk Minimization*, ICLR 2018 | (Planned, bonus) input mixing augmentation. |
| 9 | Yun et al., *CutMix*, ICCV 2019 | (Planned, bonus) patch-wise mixing augmentation. |
| 10 | Zhong et al., *Random Erasing Data Augmentation*, AAAI 2020 | The random-erasing step in `make_train_transform` (`src/data/dataset.py`). |
| 11 | Xiao et al., *Early Convolutions Help Transformers See Better*, NeurIPS 2021 | (Planned, bonus) convolutional-stem tokenizer alternative. |
| 12 | Kaplan et al., *Scaling Laws for Neural Language Models*, 2020 | Framing for the CC3 data-scaling analysis (power-law error vs dataset size). |
| 13 | Cordonnier et al. / standard practice | Cosine learning-rate decay with linear warm-up (`train.py::lr_at`). |

## Software / libraries

| Library | Version | Role |
|---|---|---|
| NumPy | 2.5.2 | All array math (CPU); the reference backend. |
| CuPy (`cupy-cuda12x`) | 14.2.0 | Drop-in NumPy-compatible array library for GPU execution. No neural-network layers or autodiff are used from it — only `ndarray` math — so it stays within the "NumPy and other general-purpose numerical libraries" allowance and the explicit CUDA permission. |
| `nvidia-*-cu12` runtime wheels | 12.4.x | CUDA runtime libraries CuPy loads (the Prajna A40 nodes' driver is CUDA 12.8). |
| Pillow (PIL) | 12.3.0 | Image file decode + resize only (`src/data/dataset.py`). No model functionality. |
| Matplotlib | 3.11.x | Report figures (`scripts/make_plots.py`). |
| tqdm | 4.65.x | Progress bar for the one-off image-cache build. |

No deep-learning framework (PyTorch / TensorFlow / JAX / Keras) and no
automatic-differentiation library is used anywhere. Every layer's forward
and backward pass is hand-derived and hand-coded in `src/vit/`, and the
backward passes are checked against finite-difference gradients in
`scripts/gradcheck.py`.

## Dataset

Provided course dataset (ImageNet-100-style: 100 classes x 500 training
images, PNG, variable native resolution), downloaded from the course
Google Drive folder "Assignments 1" with an IITB email, as instructed in
the assignment. No other data, pretrained models, or pretrained weights
were used.

## Documentation

- NumPy reference manual (`numpy.org/doc`) — array API, `np.pad` modes, `einsum`/`matmul` broadcasting.
- CuPy documentation (`docs.cupy.dev`) — backend selection, `asnumpy`, stream synchronisation semantics.
- Pillow documentation — `Image.open`, `convert`, `resize` filters.
- SLURM documentation + the Prajna (AI/ML) HPC user manual — job submission, partitions, `sbatch`/`squeue`/`scontrol`.

## AI-tool usage

An AI coding assistant (Anthropic Claude, via Claude Code) was used
throughout for: scaffolding and iterating on the implementation, debugging
the HPC/CuPy environment, designing the experiment matrix (CC2/CC3),
writing the plotting/collection/benchmark tooling, and drafting the report
and this document. All mathematical derivations (layer backward passes)
were verified independently by numerical gradient checking; all reported
numbers come from actual training/evaluation runs on the Prajna cluster.
