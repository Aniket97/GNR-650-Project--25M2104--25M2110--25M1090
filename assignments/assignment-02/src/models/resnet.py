"""ResNet written from scratch (no torchvision.models). Returns pooled features."""
import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.act(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return self.act(y + (x if self.down is None else self.down(x)))


class ResNet(nn.Module):
    """Small-image ResNet: 3x3 stride-2 stem, no max-pool. layers=(2,2,2,2) -> ResNet-18 layout."""

    def __init__(self, layers=(2, 2, 2, 2), widths=(64, 128, 256, 512), stem_stride=2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 3, stem_stride, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        blocks, cin = [], widths[0]
        for i, (n, w) in enumerate(zip(layers, widths)):
            for j in range(n):
                blocks.append(BasicBlock(cin, w, 2 if (j == 0 and i > 0) else 1))
                cin = w
        self.blocks = nn.Sequential(*blocks)
        self.out_dim = cin
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        for m in self.modules():  # zero-init last BN gamma of each block -> identity at start
            if isinstance(m, BasicBlock):
                nn.init.zeros_(m.b2.weight)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return x.mean((2, 3))


def build_backbone(name="resnet18"):
    if name == "resnet18":
        return ResNet((2, 2, 2, 2))
    if name == "resnet34":
        return ResNet((3, 4, 6, 3))
    raise ValueError(name)
