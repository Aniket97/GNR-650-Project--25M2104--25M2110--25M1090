"""Two-stage text-to-image cascade trained with flow matching (rectified flow), all from scratch.

    prompt --Tokenizer/TextEncoder--> tokens --BaseModel (64x64, CFG)--> 64px image
           --bicubic x4 + small noise--> Upsampler (256x256) --> 256px image

Flow-matching convention: x_t = (1 - t) * x0 + t * noise, t in [0, 1]; the network predicts the velocity
v = noise - x0, and sampling integrates dx/dt = v from t = 1 (noise) to t = 0 (image).
"""
import torch
import torch.nn.functional as F
from torch import nn

from .text import BOS, PAD, TextEncoder, Tokenizer
from .unet import UNet

BASE_DEFAULT = dict(ch=96, mults=(1, 2, 2, 2), num_res=2, attn_res=(16, 8), res=64)
TEXT_DEFAULT = dict(dim=256, depth=6, heads=4, ff_mult=4)
SR_DEFAULT = dict(ch=48, mults=(1, 1, 2, 4), num_res=1, attn_res=(), res=256)


class BaseModel(nn.Module):
    def __init__(self, vocab_size, max_len=64, text=None, unet=None):
        super().__init__()
        text = {**TEXT_DEFAULT, **(text or {})}
        unet = {**BASE_DEFAULT, **(unet or {})}
        self.config = dict(vocab_size=vocab_size, max_len=max_len, text=text, unet=unet)
        self.text = TextEncoder(vocab_size, max_len=max_len, **text)
        self.unet = UNet(in_ch=3, out_ch=3, ctx_dim=text["dim"], pooled_dim=text["dim"], **unet)

    def encode(self, ids):
        return self.text(ids)

    def forward(self, x, t, cond):
        ctx, mask, pooled = cond
        return self.unet(x, t, ctx=ctx, mask=mask, pooled=pooled)


class Upsampler(nn.Module):
    def __init__(self, unet=None):
        super().__init__()
        unet = {**SR_DEFAULT, **(unet or {})}
        self.config = dict(unet=unet)
        self.unet = UNet(in_ch=6, out_ch=3, aug_cond=True, **unet)

    def forward(self, x, t, low_up, aug_level):
        return self.unet(torch.cat([x, low_up], dim=1), t, aug_level=aug_level)


# --------------------------------------------------------------------------------- flow matching
def sample_t(n, device, mean=0.0, std=1.0):
    """Logit-normal timesteps (SD3): more training signal at intermediate noise levels."""
    return torch.sigmoid(torch.randn(n, device=device) * std + mean)


def fm_loss(pred_fn, x0, t):
    noise = torch.randn_like(x0)
    tt = t.view(-1, 1, 1, 1)
    xt = (1 - tt) * x0 + tt * noise
    v = pred_fn(xt, t)
    return F.mse_loss(v.float(), (noise - x0).float())


def degrade(hi, low_res, aug_level):
    """High-res batch -> the upsampler's conditioning: downsample, bicubic back up, add noise."""
    low = F.interpolate(hi, size=(low_res, low_res), mode="bicubic", antialias=True, align_corners=False)
    return upsample_cond(low.clamp(-1, 1), hi.shape[-1], aug_level)


def upsample_cond(low, size, aug_level):
    up = F.interpolate(low, size=(size, size), mode="bicubic", align_corners=False).clamp(-1, 1)
    a = aug_level.view(-1, 1, 1, 1)
    return (1 - a) * up + a * torch.randn_like(up)


def timesteps(steps, shift=1.0, device="cpu"):
    """1 -> 0 grid; shift > 1 spends more steps at high noise (useful at higher resolution)."""
    t = torch.linspace(1, 0, steps + 1, device=device)
    return shift * t / (1 + (shift - 1) * t)


@torch.no_grad()
def euler(pred_fn, x, steps, shift=1.0):
    ts = timesteps(steps, shift, x.device)
    for i in range(steps):
        t = ts[i].expand(x.shape[0])
        x = x + (ts[i + 1] - ts[i]) * pred_fn(x, t)
    return x


# ------------------------------------------------------------------------------------ pipeline
class Pipeline:
    def __init__(self, tokenizer, base, upsampler=None, device="cpu", dtype=torch.float32):
        self.tok, self.base, self.sr = tokenizer, base.eval(), (upsampler.eval() if upsampler else None)
        self.device, self.dtype = device, dtype

    @classmethod
    def load(cls, path, device="cpu", dtype=torch.float32):
        b = torch.load(path, map_location="cpu", weights_only=False)
        tok = Tokenizer.from_state(b["tokenizer"])
        base = BaseModel(**b["base_config"])
        base.load_state_dict({k: v.float() for k, v in b["base"].items()})
        sr = None
        if b.get("sr") is not None:
            sr = Upsampler(**b["sr_config"])
            sr.load_state_dict({k: v.float() for k, v in b["sr"].items()})
        p = cls(tok, base.to(device, dtype), sr.to(device, dtype) if sr else None, device, dtype)
        p.defaults = b.get("sampling", {})
        return p

    @torch.no_grad()
    def generate(self, prompts, seed=0, base_steps=30, cfg=7.0, sr_steps=16, aug_level=0.1, base_shift=1.0,
                 sr_shift=1.0, out_size=256):
        dev, n = self.device, len(prompts)
        g = torch.Generator(device="cpu").manual_seed(seed)
        ids = self.tok(prompts).to(dev)
        null = torch.full_like(ids, PAD)
        null[:, 0] = BOS
        with torch.autocast(device_type=dev.type if hasattr(dev, "type") else str(dev).split(":")[0],
                            dtype=self.dtype, enabled=self.dtype != torch.float32):
            ctx, mask, pooled = self.base.encode(torch.cat([ids, null]))

            def base_fn(x, t):
                v = self.base(torch.cat([x, x]), torch.cat([t, t]), (ctx, mask, pooled))
                vc, vu = v.float().chunk(2)
                return vu + cfg * (vc - vu)

            r = self.base.config["unet"]["res"]
            x = torch.randn(n, 3, r, r, generator=g).to(dev)
            low = euler(base_fn, x, base_steps, base_shift).clamp(-1, 1)
            if self.sr is None or out_size <= r:
                img = low if out_size == r else F.interpolate(low, size=(out_size, out_size), mode="bicubic")
            else:
                R = self.sr.config["unet"]["res"]
                a = torch.full((n,), aug_level, device=dev)
                noise_c = torch.randn(n, 3, R, R, generator=g).to(dev)
                up = F.interpolate(low, size=(R, R), mode="bicubic", align_corners=False).clamp(-1, 1)
                cond = (1 - aug_level) * up + aug_level * noise_c
                x = torch.randn(n, 3, R, R, generator=g).to(dev)
                img = euler(lambda x, t: self.sr(x, t, cond, a).float(), x, sr_steps, sr_shift).clamp(-1, 1)
                if out_size != R:
                    img = F.interpolate(img, size=(out_size, out_size), mode="bicubic", antialias=True)
        img = ((img.float().clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
        return img.permute(0, 2, 3, 1).cpu().numpy()


def count_params(m):
    return sum(p.numel() for p in m.parameters())
