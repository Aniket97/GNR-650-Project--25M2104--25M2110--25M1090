"""
Split the input image into non-overlapping patches and convert each patch into a feature embedding.
Each patch is flattened first and then passed through a linear projection to create the patch tokens 
used by the Vision Transformer.
"""

from .backend import xp
from .layers import Module, Linear


class PatchEmbed(Module):
    def __init__(self, image_size, patch_size, in_channels, embed_dim):
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by patch_size ({patch_size})"
            )
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.grid = image_size // patch_size
        self.num_patches = self.grid * self.grid
        patch_dim = in_channels * patch_size * patch_size
        self.proj = Linear(patch_dim, embed_dim)
        self._input_shape = None

    def _patchify(self, x):
        # x: (B, C, H, W) -> (B, num_patches, C*P*P)
        B, C, H, W = x.shape
        P = self.patch_size
        nH, nW = H // P, W // P
        x = x.reshape(B, C, nH, P, nW, P)
        x = x.transpose(0, 2, 4, 1, 3, 5)  # B, nH, nW, C, P, P
        x = x.reshape(B, nH * nW, C * P * P)
        return xp.ascontiguousarray(x)

    def _unpatchify_grad(self, dpatches, shape):
        B, C, H, W = shape
        P = self.patch_size
        nH, nW = H // P, W // P
        d = dpatches.reshape(B, nH, nW, C, P, P)
        d = d.transpose(0, 3, 1, 4, 2, 5)  # B, C, nH, P, nW, P
        d = d.reshape(B, C, H, W)
        return xp.ascontiguousarray(d)

    def forward(self, x):
        self._input_shape = x.shape
        patches = self._patchify(x)
        return self.proj.forward(patches)

    def backward(self, dout):
        dpatches = self.proj.backward(dout)
        return self._unpatchify_grad(dpatches, self._input_shape)
