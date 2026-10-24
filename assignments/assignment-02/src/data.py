"""Shared image loading. The SAME function is used for the training cache and for test.py."""
import numpy as np
from PIL import Image

CACHE_SIZE = 160  # short side resized to this, then centre-cropped to CACHE_SIZE x CACHE_SIZE


def load_image(path, size=CACHE_SIZE):
    """Any PNG (gray / RGBA / palette) -> uint8 array (size, size, 3)."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    im = im.resize((nw, nh), Image.BICUBIC)
    l, t = (nw - size) // 2, (nh - size) // 2
    return np.array(im.crop((l, t, l + size, t + size)), dtype=np.uint8)
