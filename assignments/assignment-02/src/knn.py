import torch
import torch.nn.functional as F


@torch.no_grad()
def extract(backbone, xu8, bs=256, size=128, flip=False):
    """xu8: uint8 (N,160,160,3) tensor (cpu/gpu). Centre-resize to `size`. Returns L2-unnormalised features."""
    from .aug import to_float, normalize
    dev = next(backbone.parameters()).device
    out = []
    for i in range(0, len(xu8), bs):
        x = to_float(xu8[i:i + bs].to(dev))
        if x.shape[-1] != size:
            x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
        x = normalize(x)
        f = backbone(x)                      # fp32 everywhere: identical numerics on any GPU / CPU
        if flip:
            f = (f + backbone(x.flip(3))) / 2
        out.append(f.float())
    return torch.cat(out)


@torch.no_grad()
def knn_loo_acc(feats, labels, k=20, T=0.1, n_classes=50):
    """Leave-one-out weighted kNN accuracy (cosine). Labels are the (noisy) given labels."""
    f = F.normalize(feats, dim=1)
    sim = f @ f.T
    sim.fill_diagonal_(-2)
    v, idx = sim.topk(k, dim=1)
    w = (v / T).exp()
    votes = torch.zeros(len(f), n_classes, device=f.device)
    votes.scatter_add_(1, labels[idx], w)
    return (votes.argmax(1) == labels).float().mean().item()
