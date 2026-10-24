"""Batched GPU augmentations written in pure torch. Input: float (B,3,H,W) in [0,1]."""
import math
import torch
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def random_resized_crop(x, out, scale, ratio=(3 / 4, 4 / 3), flip=True):
    B, dev = x.shape[0], x.device
    area = torch.empty(B, device=dev).uniform_(*scale)
    logr = torch.empty(B, device=dev).uniform_(math.log(ratio[0]), math.log(ratio[1]))
    r = torch.exp(logr)
    w = torch.sqrt(area * r).clamp(max=1.0)
    h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(B, device=dev) * 2 - 1) * (1 - w)
    cy = (torch.rand(B, device=dev) * 2 - 1) * (1 - h)
    sign = (torch.randint(0, 2, (B,), device=dev) * 2 - 1).float() if flip else torch.ones(B, device=dev)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = w * sign
    theta[:, 0, 2] = cx
    theta[:, 1, 1] = h
    theta[:, 1, 2] = cy
    grid = F.affine_grid(theta, (B, 3, out, out), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def _gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def _rand(B, dev, lo, hi):
    return torch.empty(B, 1, 1, 1, device=dev).uniform_(lo, hi)


def color_jitter(x, p=0.8, b=0.4, c=0.4, s=0.2, hue=0.1):
    B, dev = x.shape[0], x.device
    apply = (torch.rand(B, 1, 1, 1, device=dev) < p).float()
    y = x * _rand(B, dev, 1 - b, 1 + b)
    m = _gray(y).mean((1, 2, 3), keepdim=True)
    y = (y - m) * _rand(B, dev, 1 - c, 1 + c) + m
    g = _gray(y)
    y = (y - g) * _rand(B, dev, 1 - s, 1 + s) + g
    # hue: rotate chroma in YIQ space
    ang = _rand(B, dev, -hue, hue).view(B) * 2 * math.pi
    cos, sin = torch.cos(ang), torch.sin(ang)
    T = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=dev)
    Ti = torch.linalg.inv(T)
    R = torch.zeros(B, 3, 3, device=dev)
    R[:, 0, 0] = 1
    R[:, 1, 1], R[:, 1, 2], R[:, 2, 1], R[:, 2, 2] = cos, -sin, sin, cos
    M = Ti.unsqueeze(0) @ R @ T.unsqueeze(0)
    y = torch.einsum("bij,bjhw->bihw", M, y)
    y = y.clamp(0, 1)
    return apply * y + (1 - apply) * x


def random_grayscale(x, p=0.2):
    m = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) < p).float()
    return m * _gray(x).expand_as(x) + (1 - m) * x


def gaussian_blur(x, p, sigma=(0.1, 2.0), k=9):
    B, C, H, W = x.shape
    dev = x.device
    sig = torch.empty(B, device=dev).uniform_(*sigma) * (H / 128.0)  # scale sigma with resolution
    ax = torch.arange(k, device=dev).float() - k // 2
    ker = torch.exp(-ax[None] ** 2 / (2 * sig[:, None] ** 2))
    ker = ker / ker.sum(1, keepdim=True)  # (B,k)
    ker = ker.repeat_interleave(C, 0)  # (B*C,k)
    y = x.reshape(1, B * C, H, W)
    y = F.pad(y, (k // 2, k // 2, k // 2, k // 2), mode="reflect")
    y = F.conv2d(y, ker.view(B * C, 1, 1, k), groups=B * C)
    y = F.conv2d(y, ker.view(B * C, 1, k, 1), groups=B * C)
    y = y.view(B, C, H, W)
    m = (torch.rand(B, 1, 1, 1, device=dev) < p).float()
    return m * y + (1 - m) * x


def solarize(x, p):
    m = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) < p).float()
    return m * torch.where(x >= 0.5, 1 - x, x) + (1 - m) * x


def ssl_view(x, out, scale, blur_p, sol_p=0.0, cj=(0.4, 0.4, 0.2, 0.1)):
    x = random_resized_crop(x, out, scale)
    x = color_jitter(x, 0.8, *cj)
    x = random_grayscale(x)
    x = gaussian_blur(x, blur_p, k=9 if out >= 96 else 5)
    if sol_p > 0:
        x = solarize(x, sol_p)
    return normalize(x)


def to_float(xu8):
    """uint8 (B,H,W,3) on device -> float (B,3,H,W) in [0,1]"""
    return xu8.permute(0, 3, 1, 2).float().div_(255.0)
