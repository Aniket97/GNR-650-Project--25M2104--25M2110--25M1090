"""Linear probe on frozen features with noisy labels (pure torch)."""
import math
import torch
import torch.nn.functional as F


def standardize_stats(f):
    return f.mean(0, keepdim=True), f.std(0, keepdim=True) + 1e-6


def fit_linear(Fz, y, n_classes, loss="gce", wd=1e-3, epochs=300, lr=0.02, q=0.7, smooth=0.1,
               sample_w=None, seed=0):
    """Fz: standardised features (N,D). Returns W (C,D), b (C). Full-batch Adam + cosine lr."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    D = Fz.shape[1]
    W = (torch.randn(n_classes, D, generator=g) * 0.01).to(Fz.device).requires_grad_()
    b = torch.zeros(n_classes, device=Fz.device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    onehot = F.one_hot(y, n_classes).float()
    sw = torch.ones(len(y), device=Fz.device) if sample_w is None else sample_w
    for e in range(epochs):
        for gp in opt.param_groups:
            gp["lr"] = lr * 0.5 * (1 + math.cos(math.pi * e / epochs))
        z = Fz @ W.T + b
        if loss == "ce":
            l = F.cross_entropy(z, y, reduction="none", label_smoothing=smooth)
        elif loss == "gce":
            p = F.softmax(z, 1).gather(1, y[:, None]).squeeze(1).clamp_min(1e-7)
            l = (1 - p ** q) / q
        elif loss == "sce":
            ce = F.cross_entropy(z, y, reduction="none")
            p = F.softmax(z, 1).clamp(1e-7, 1)
            rce = -(p * torch.log(onehot.clamp(1e-4, 1))).sum(1)
            l = 0.1 * ce + 1.0 * rce
        else:
            raise ValueError(loss)
        l = (l * sw).sum() / sw.sum() + 0.5 * wd * (W ** 2).sum()
        opt.zero_grad(); l.backward(); opt.step()
    return W.detach(), b.detach()


@torch.no_grad()
def knn_vote(f_query, f_bank, y_bank, n_classes, k=10, T=0.1, exclude_self=False):
    """Cosine-weighted kNN class probabilities. f_* L2-normalised."""
    sim = f_query @ f_bank.T
    if exclude_self:
        sim.fill_diagonal_(-2)
    v, idx = sim.topk(k, 1)
    w = (v / T).exp()
    votes = torch.zeros(len(f_query), n_classes, device=f_query.device)
    votes.scatter_add_(1, y_bank[idx], w)
    return votes / votes.sum(1, keepdim=True)


@torch.no_grad()
def clean_weights(fn, y, n_classes, k=10, mode="soft", thr=0.15):
    """Estimate label reliability from agreement with neighbours in SSL space.
    soft: weight = kNN-prob of the given label (rescaled); hard: keep if prob >= thr; none: all ones."""
    p = knn_vote(fn, fn, y, n_classes, k, exclude_self=True)
    py = p.gather(1, y[:, None]).squeeze(1)
    if mode == "none":
        return torch.ones_like(py), p
    if mode == "hard":
        return (py >= thr).float(), p
    return (py / py.max()).clamp(0.05, 1.0), p


def auroc(pos, neg):
    """P(score_pos > score_neg), rank-based; pos = known, neg = unknown."""
    s = torch.cat([pos, neg])
    r = s.argsort().argsort().float() + 1
    n1, n0 = len(pos), len(neg)
    return ((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)).item()
