"""ADM-style UNet (written from scratch) used by both stages of the cascade.

* base stage:  3-channel 64x64 input, conditioned on text through cross-attention (per-token features)
               and through the time embedding (pooled text vector).
* upsampler:   3 (noisy 256x256) + 3 (bicubic-upsampled 64x64 image) input channels, no text; the noise
               level used to corrupt the low-resolution conditioning image is added to the time embedding.
Residual blocks use scale/shift conditioning (FiLM); attention blocks are small transformer layers
(self-attention, optional cross-attention, GEGLU feed-forward) on the flattened feature map.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


def gn(c):
    return nn.GroupNorm(max(g for g in range(1, 33) if c % g == 0), c)


def zero(m):
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


def timestep_embedding(t, dim, max_period=10000.0):
    """t in [0, 1] -> sinusoidal features (scaled to the usual 0..1000 range)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim, dropout=0.0):
        super().__init__()
        self.norm1, self.conv1 = gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * cout)
        self.norm2, self.drop = gn(cout), nn.Dropout(dropout)
        self.conv2 = zero(nn.Conv2d(cout, cout, 3, padding=1))
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        s, b = self.emb(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + s) + b
        return self.skip(x) + self.conv2(self.drop(F.silu(h)))


class Attention(nn.Module):
    def __init__(self, dim, heads, ctx_dim=None):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(ctx_dim or dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim)

    def forward(self, x, ctx=None, mask=None):
        b, n, d = x.shape
        ctx = x if ctx is None else ctx
        q = self.q(x).view(b, n, self.heads, -1).transpose(1, 2)
        k, v = self.kv(ctx).view(b, ctx.shape[1], 2, self.heads, -1).permute(2, 0, 3, 1, 4)
        am = None if mask is None else mask[:, None, None, :]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=am)
        return self.out(o.transpose(1, 2).reshape(b, n, d))


class AttnBlock(nn.Module):
    def __init__(self, c, head_ch=64, ctx_dim=None, ff_mult=2):
        super().__init__()
        heads = max(h for h in range(1, max(1, c // head_ch) + 1) if c % h == 0)
        self.norm = gn(c)
        self.proj_in = nn.Linear(c, c)
        self.ln1, self.self_attn = nn.LayerNorm(c), Attention(c, heads)
        self.cross = ctx_dim is not None
        if self.cross:
            self.ln2, self.cross_attn = nn.LayerNorm(c), Attention(c, heads, ctx_dim)
        self.ln3 = nn.LayerNorm(c)
        self.ff_in, self.ff_out = nn.Linear(c, 2 * ff_mult * c), nn.Linear(ff_mult * c, c)
        self.proj_out = zero(nn.Linear(c, c))

    def forward(self, x, ctx=None, mask=None):
        b, c, h, w = x.shape
        t = self.proj_in(self.norm(x).flatten(2).transpose(1, 2))
        t = t + self.self_attn(self.ln1(t))
        if self.cross:
            t = t + self.cross_attn(self.ln2(t), ctx, mask)
        a, g = self.ff_in(self.ln3(t)).chunk(2, dim=-1)
        t = t + self.ff_out(a * F.gelu(g))
        return x + self.proj_out(t).transpose(1, 2).reshape(b, c, h, w)


class Down(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=3, ch=128, mults=(1, 2, 2, 3), num_res=2, attn_res=(16, 8), res=64,
                 ctx_dim=None, pooled_dim=None, aug_cond=False, head_ch=64, dropout=0.0):
        super().__init__()
        self.config = dict(in_ch=in_ch, out_ch=out_ch, ch=ch, mults=tuple(mults), num_res=num_res,
                           attn_res=tuple(attn_res), res=res, ctx_dim=ctx_dim, pooled_dim=pooled_dim,
                           aug_cond=aug_cond, head_ch=head_ch, dropout=dropout)
        emb = 4 * ch
        self.time = nn.Sequential(nn.Linear(ch, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.pooled = nn.Linear(pooled_dim, emb) if pooled_dim else None
        self.aug = nn.Sequential(nn.Linear(ch, emb), nn.SiLU(), nn.Linear(emb, emb)) if aug_cond else None
        self.ch = ch
        self.inp = nn.Conv2d(in_ch, ch, 3, padding=1)

        def attn(c, r):
            return AttnBlock(c, head_ch, ctx_dim) if r in attn_res else None

        self.down, chans, c, r = nn.ModuleList(), [ch], ch, res
        for lvl, m in enumerate(mults):
            for _ in range(num_res):
                self.down.append(nn.ModuleList([ResBlock(c, ch * m, emb, dropout), attn(ch * m, r)]))
                c = ch * m
                chans.append(c)
            if lvl < len(mults) - 1:
                self.down.append(nn.ModuleList([Down(c)]))
                chans.append(c)
                r //= 2
        self.mid = nn.ModuleList([ResBlock(c, c, emb, dropout),
                                  AttnBlock(c, head_ch, ctx_dim) if attn_res else None,
                                  ResBlock(c, c, emb, dropout)])
        self.up = nn.ModuleList()
        for lvl, m in reversed(list(enumerate(mults))):
            for i in range(num_res + 1):
                self.up.append(nn.ModuleList([ResBlock(c + chans.pop(), ch * m, emb, dropout), attn(ch * m, r)]))
                c = ch * m
            if lvl > 0:
                self.up.append(nn.ModuleList([Up(c)]))
                r *= 2
        self.out = nn.Sequential(gn(c), nn.SiLU(), zero(nn.Conv2d(c, out_ch, 3, padding=1)))

    def forward(self, x, t, ctx=None, mask=None, pooled=None, aug_level=None):
        emb = self.time(timestep_embedding(t, self.ch).to(x.dtype))
        if self.pooled is not None:
            emb = emb + self.pooled(pooled)
        if self.aug is not None:
            emb = emb + self.aug(timestep_embedding(aug_level, self.ch).to(x.dtype))

        def run(block, h):
            if isinstance(block[0], (Down, Up)):
                return block[0](h)
            h = block[0](h, emb)
            return block[1](h, ctx, mask) if block[1] is not None else h

        h = self.inp(x)
        hs = [h]
        for blk in self.down:
            h = run(blk, h)
            hs.append(h)
        h = self.mid[0](h, emb)
        if self.mid[1] is not None:
            h = self.mid[1](h, ctx, mask)
        h = self.mid[2](h, emb)
        for blk in self.up:
            if isinstance(blk[0], Up):
                h = blk[0](h)
            else:
                h = run(blk, torch.cat([h, hs.pop()], dim=1))
        return self.out(h)
