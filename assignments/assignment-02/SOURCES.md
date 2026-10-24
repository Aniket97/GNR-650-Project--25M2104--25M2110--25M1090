# Sources used (GNR650 Assignment 2)

All model code (ResNet, DINO, SimCLR, augmentations, noisy-label probe, OOD scores) was written for this assignment in plain PyTorch.
No pretrained weights, no external datasets, no `torchvision.models`, `timm`, Hugging Face or SSL/OOD libraries were used.
Only the provided dataset was used; the hidden test set was never used for training or model selection.

## Papers (methods implemented or whose recipes informed the implementation)
1. T. Chen, S. Kornblith, M. Norouzi, G. Hinton. *A Simple Framework for Contrastive Learning of Visual Representations* (SimCLR). ICML 2020. — NT-Xent loss, projection head, augmentation pipeline. **Final SSL method.**
2. M. Caron, H. Touvron, I. Misra, H. Jégou, J. Mairal, P. Bojanowski, A. Joulin. *Emerging Properties in Self-Supervised Vision Transformers* (DINO). ICCV 2021. — self-distillation, multi-crop, centering/sharpening, EMA teacher. Implemented and compared (worse on this data).
3. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition*. CVPR 2016. — ResNet-18/34 layout (re-implemented with a 3×3 stride-2 stem, no max-pool).
4. Z. Zhang, M. Sabuncu. *Generalized Cross Entropy Loss for Training Deep Neural Networks with Noisy Labels*. NeurIPS 2018. — GCE loss used for the linear probe.
5. Y. Wang, X. Ma, Z. Chen, Y. Luo, J. Yi, J. Bailey. *Symmetric Cross Entropy for Robust Learning with Noisy Labels*. ICCV 2019. — SCE loss (ablation).
6. Z. Wu, Y. Xiong, S. Yu, D. Lin. *Unsupervised Feature Learning via Non-Parametric Instance Discrimination*. CVPR 2018. — weighted kNN evaluation of SSL features.
7. D. Hendrycks, K. Gimpel. *A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks*. ICLR 2017. — maximum-softmax-probability score.
8. W. Liu, X. Wang, J. Owens, Y. Li. *Energy-based Out-of-distribution Detection*. NeurIPS 2020. — energy score.
9. K. Lee, K. Lee, H. Lee, J. Shin. *A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks*. NeurIPS 2018. — Mahalanobis score (ablation).
10. Y. Sun, Y. Ming, X. Zhu, Y. Li. *Out-of-Distribution Detection with Deep Nearest Neighbors*. ICML 2022. — kNN OOD score (ablation).
11. I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization* (AdamW). ICLR 2019; I. Loshchilov, F. Hutter. *SGDR: Stochastic Gradient Descent with Warm Restarts* (cosine schedule). ICLR 2017; D. Kingma, J. Ba. *Adam*. ICLR 2015.
12. P. Khosla et al. *Supervised Contrastive Learning*. NeurIPS 2020 — SGD/temperature recipe used as the starting point for SimCLR hyper-parameters on small images (hyper-parameters recalled from memory, then tuned on this data; please verify before citing exact values).

## Documentation / tutorials
- PyTorch documentation (torch, torch.nn.functional `affine_grid`/`grid_sample`/`interpolate`, `torch.autocast`, `DataLoader`), https://pytorch.org/docs
- PyTorch install index for CUDA wheels, https://download.pytorch.org/whl/
- fvcore `FlopCountAnalysis` (used only to count MACs for the report), https://github.com/facebookresearch/fvcore
- IIT Bombay *Prajna (AI/ML) HPC User Manual* (Slurm usage).
- GNR650 Assignment 2 handout.

## AI tools
- **Claude Code (Anthropic; model Claude Sonnet 5.5)** was used throughout as a coding and planning assistant: project planning, writing and debugging the code in this repository, running experiments on the cluster, analysing results and drafting documentation. All results reported were produced by running the code on the provided data; design decisions and rule interpretations (e.g. not using the unlabelled pool for the unknown-class detector) were reviewed and decided by the student.

## Honour code
This submission follows the course honour code: only the provided dataset and code written for this assignment were used, all external ideas are cited above, and AI assistance is disclosed.
