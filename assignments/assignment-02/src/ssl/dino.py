"""DINO (Caron et al. 2021) from scratch: projection head, centred/sharpened loss, EMA teacher."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOHead(nn.Module):
    def __init__(self, in_dim, out_dim=4096, hidden=2048, bottleneck=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, bottleneck))
        self.last = nn.Parameter(torch.randn(out_dim, bottleneck) * 0.02)  # weight-normalised, gain fixed to 1

    def forward(self, x):
        x = F.normalize(self.mlp(x), dim=-1)
        return F.linear(x, F.normalize(self.last, dim=1))


class DINONet(nn.Module):
    def __init__(self, backbone, out_dim=4096):
        super().__init__()
        self.backbone = backbone
        self.head = DINOHead(backbone.out_dim, out_dim)

    def forward(self, crops):
        """crops: list of tensors, grouped by resolution (consecutive same-size crops are batched)."""
        feats, i = [], 0
        while i < len(crops):
            j = i
            while j < len(crops) and crops[j].shape[-1] == crops[i].shape[-1]:
                j += 1
            feats.append(self.backbone(torch.cat(crops[i:j])))
            i = j
        return self.head(torch.cat(feats))


class DINOLoss(nn.Module):
    def __init__(self, out_dim, n_crops, warmup_teacher_temp=0.04, teacher_temp=0.04, warmup_epochs=0,
                 student_temp=0.1, center_m=0.9):
        super().__init__()
        self.st, self.cm, self.n_crops = student_temp, center_m, n_crops
        self.register_buffer("center", torch.zeros(1, out_dim))
        self.t_sched = [warmup_teacher_temp + (teacher_temp - warmup_teacher_temp) * e / max(1, warmup_epochs)
                        if e < warmup_epochs else teacher_temp for e in range(10000)]

    def forward(self, s_out, t_out, epoch):
        t = self.t_sched[epoch]
        s = (s_out / self.st).chunk(self.n_crops)
        te = F.softmax((t_out - self.center) / t, dim=-1).detach().chunk(2)
        total, n = 0.0, 0
        for iq, q in enumerate(te):
            for v in range(self.n_crops):
                if v == iq:
                    continue
                total = total + torch.sum(-q * F.log_softmax(s[v], dim=-1), dim=-1).mean()
                n += 1
        self._update_center(t_out)
        return total / n

    @torch.no_grad()
    def _update_center(self, t_out):
        self.center.mul_(self.cm).add_(t_out.mean(0, keepdim=True), alpha=1 - self.cm)


def cosine(base, final, it, total, warmup=0, start_warm=0.0):
    if it < warmup:
        return start_warm + (base - start_warm) * it / warmup
    p = (it - warmup) / max(1, total - warmup)
    return final + 0.5 * (base - final) * (1 + math.cos(math.pi * p))
