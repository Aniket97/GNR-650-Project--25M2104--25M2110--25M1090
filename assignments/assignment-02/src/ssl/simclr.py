"""SimCLR (Chen et al. 2020) from scratch: projection head + NT-Xent loss."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimCLRNet(nn.Module):
    def __init__(self, backbone, proj_dim=128, hidden=512):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.Linear(backbone.out_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
                                  nn.Linear(hidden, proj_dim))

    def forward(self, x):
        return F.normalize(self.head(self.backbone(x)), dim=1)


def nt_xent(z1, z2, T=0.5):
    B = z1.shape[0]
    z = torch.cat([z1, z2]).float()
    sim = z @ z.T / T
    sim.fill_diagonal_(float("-inf"))
    tgt = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(z.device)
    return F.cross_entropy(sim, tgt)
