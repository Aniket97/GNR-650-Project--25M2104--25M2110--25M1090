"""Unknown-class scores. All return 'knownness' (higher = more likely a known class)."""
import torch
import torch.nn.functional as F


def msp(logits):
    return F.softmax(logits, 1).max(1).values


def max_logit(logits):
    return logits.max(1).values


def energy(logits, T=1.0):
    return T * torch.logsumexp(logits / T, 1)


def knn_score(f, bank, k=10):
    """f, bank: L2-normalised. Mean cosine similarity to the k nearest bank samples."""
    sim = f @ bank.T
    return sim.topk(min(k, bank.shape[0]), dim=1).values.mean(1)


def fit_maha(f, y, n_classes, eps=1e-3):
    mu = torch.stack([f[y == c].mean(0) for c in range(n_classes)])
    xc = f - mu[y]
    cov = xc.T @ xc / len(f)
    cov = cov + eps * torch.trace(cov) / cov.shape[0] * torch.eye(cov.shape[0], device=f.device)
    return mu, torch.linalg.inv(cov)


def maha_score(f, mu, prec):
    d = f[:, None, :] - mu[None]                          # (N,C,D)
    m = torch.einsum("ncd,de,nce->nc", d, prec, d)
    return -m.min(1).values


def score(method, f, logits, params):
    if "+" in method:   # z-scored sum of components; params["zmu"/"zsd"] come from out-of-fold known scores
        return sum((score(c, f, logits, params) - params["zmu"][c]) / params["zsd"][c] for c in method.split("+"))
    if method == "proto":
        return (f @ F.normalize(params["mu_c"], dim=1).T).max(1).values
    if method == "msp":
        return msp(logits)
    if method == "energy":
        return energy(logits)
    if method == "maxlogit":
        return max_logit(logits)
    if method == "knn":
        return knn_score(f, params["bank"], params.get("k", 10))
    if method == "maha":
        return maha_score(f, params["mu"], params["prec"])
    raise ValueError(method)
