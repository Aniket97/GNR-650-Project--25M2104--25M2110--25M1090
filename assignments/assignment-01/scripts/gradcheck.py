#!/usr/bin/env python
"""Numerical gradient check for the hand-derived backward passes.

Since no autodiff framework is used anywhere in this project, every
backward() method's correctness is verified here by comparing it against
central-difference finite-difference gradients on a tiny random model.
Run: python scripts/gradcheck.py

This check always runs on the NumPy (CPU) backend, regardless of whether
CuPy is active elsewhere: it perturbs individual scalar elements in a tight
Python loop (fine for these toy sizes but not something you'd want doing
per-element device round-trips on a GPU array), and float64 -- needed to
keep finite-difference truncation error down -- is what NumPy gives for
free. The layer code itself is backend-agnostic (see src/vit/backend.py),
so a check that passes here is exercising the same formulas CuPy would run.
"""
import os
import sys

os.environ.setdefault("VIT_DISABLE_CUPY", "1")

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from vit import VisionTransformer, softmax_cross_entropy  # noqa: E402
from vit.layers import LayerNorm, Linear, GELU  # noqa: E402
from vit.attention import MultiHeadSelfAttention  # noqa: E402


def to_double(module):
    """Finite-difference checks need double precision -- float32 loses too
    many significant digits once h is small enough to keep truncation error
    down, causing false-positive mismatches. Production training/inference
    still runs in float32; this helper is only used for verification."""
    for p in module.parameters():
        p.data = p.data.astype(np.float64)
        p.grad = p.grad.astype(np.float64)
    return module


def numerical_grad(f, x, h=1e-5):
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + h
        fp = f()
        x[idx] = orig - h
        fm = f()
        x[idx] = orig
        grad[idx] = (fp - fm) / (2 * h)
        it.iternext()
    return grad


def check_module(name, module, x, atol=1e-4, rtol=1e-3):
    print(f"--- {name} ---")
    to_double(module)
    x = x.astype(np.float64)

    np.random.seed(0)
    out = module.forward(x.copy())
    dout = np.random.randn(*out.shape)

    def loss_fn():
        o = module.forward(x)
        return float((o * dout).sum())

    # analytic
    for p in module.parameters():
        p.zero_grad()
    module.forward(x)
    dx_analytic = module.backward(dout)

    # check dx
    dx_numeric = numerical_grad(loss_fn, x)
    ok_x = np.allclose(dx_analytic, dx_numeric, atol=atol, rtol=rtol)
    max_err = np.abs(dx_analytic - dx_numeric).max()
    print(f"  dInput   : {'OK' if ok_x else 'MISMATCH'} (max abs err={max_err:.2e})")

    # check every param tensor
    for p_name, p in zip(_param_names(module), module.parameters()):
        for pp in module.parameters():
            pp.zero_grad()
        module.forward(x)
        module.backward(dout)
        analytic = p.grad.copy()

        numeric = numerical_grad(loss_fn, p.data)
        ok = np.allclose(analytic, numeric, atol=atol, rtol=rtol)
        max_err = np.abs(analytic - numeric).max()
        print(f"  d{p_name:10s}: {'OK' if ok else 'MISMATCH'} (max abs err={max_err:.2e})")


def _param_names(module):
    names = []
    for k, v in vars(module).items():
        from vit.layers import Parameter
        if isinstance(v, Parameter):
            names.append(k)
        elif hasattr(v, "parameters"):
            names.extend(f"{k}.{n}" for n in _param_names(v))
    return names


def main():
    np.random.seed(0)

    B, N, D = 2, 5, 8
    x = np.random.randn(B, N, D).astype(np.float32) * 0.5

    check_module("LayerNorm", LayerNorm(D), x)
    check_module("Linear", Linear(D, D + 2), x)
    check_module("GELU", GELU(), x)
    check_module("MultiHeadSelfAttention", MultiHeadSelfAttention(D, num_heads=2), x)
    check_module("MultiHeadSelfAttention(fused_qkv)",
                 MultiHeadSelfAttention(D, num_heads=2, fused_qkv=True), x)

    print("\n--- Full VisionTransformer (tiny config, end-to-end) ---")
    model = VisionTransformer(
        image_size=8, patch_size=4, in_channels=1, num_classes=3,
        embed_dim=8, depth=2, num_heads=2, mlp_ratio=2.0, dropout=0.0, emb_dropout=0.0,
    )
    to_double(model)
    imgs = np.random.randn(2, 1, 8, 8)
    labels = np.array([0, 2])

    def full_loss():
        logits = model.forward(imgs)
        loss, _, _ = softmax_cross_entropy(logits, labels)
        return loss

    for p in model.parameters():
        p.zero_grad()
    logits = model.forward(imgs)
    loss, dlogits, _ = softmax_cross_entropy(logits, labels)
    model.backward(dlogits)

    # Spot-check a few parameter tensors across the whole model.
    checked = 0
    for name, p in zip(_param_names(model), model.parameters()):
        if p.data.size > 64:
            continue  # keep the check fast
        analytic = p.grad.copy()
        numeric = numerical_grad(full_loss, p.data)
        ok = np.allclose(analytic, numeric, atol=1e-4, rtol=1e-3)
        max_err = np.abs(analytic - numeric).max()
        print(f"  d{name:30s}: {'OK' if ok else 'MISMATCH'} (max abs err={max_err:.2e})")
        checked += 1
        if checked >= 15:
            break

    print("\nGradient check complete.")


if __name__ == "__main__":
    main()
