"""Softmax + cross-entropy, forward and analytic backward combined
(the combined gradient dL/dlogits = softmax(logits) - one_hot(labels)
is the standard, numerically-stable closed form)."""
import numpy as np

from .backend import xp, to_device


def softmax_cross_entropy(logits, labels, label_smoothing=0.0):
    """
    logits: (B, C) array on the active backend (output of model.forward)
    labels: (B,) int array of class indices (plain NumPy from the
            DataLoader, or already on-device -- moved to match `logits`)
    label_smoothing: if > 0, targets are (1-eps)*one_hot + eps/C (uniform)
    returns: (loss: float, dlogits: (B,C) on the active backend, accuracy: float)
    """
    B, C = logits.shape
    labels = to_device(labels, dtype=np.int64)
    idx = xp.arange(B)

    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = xp.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)

    if label_smoothing > 0.0:
        eps = label_smoothing
        targets = xp.full((B, C), eps / C, dtype=probs.dtype)
        targets[idx, labels] += 1.0 - eps
        loss = float(-(targets * xp.log(xp.clip(probs, 1e-12, None))).sum(axis=1).mean())
        dlogits = (probs - targets) / B
    else:
        correct_logprobs = -xp.log(xp.clip(probs[idx, labels], 1e-12, None))
        loss = float(correct_logprobs.mean())
        dlogits = probs.copy()
        dlogits[idx, labels] -= 1.0
        dlogits /= B

    preds = probs.argmax(axis=1)
    acc = float((preds == labels).mean())
    return loss, dlogits, acc
