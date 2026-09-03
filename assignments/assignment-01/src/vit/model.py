"""Full Vision Transformer: patch tokenizer + [CLS] token + learnable
positional embeddings + a stack of pre-norm Transformer blocks + a linear
classification head on the final [CLS] representation.
"""
import numpy as np

from .backend import xp, to_device, to_host
from .layers import Module, Parameter, LayerNorm, Linear, Dropout
from .patch_embed import PatchEmbed
from .block import TransformerBlock


class VisionTransformer(Module):
    def __init__(
        self,
        image_size=64,
        patch_size=8,
        in_channels=3,
        num_classes=10,
        embed_dim=192,
        depth=6,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=0.1,
        emb_dropout=0.1,
        fused_qkv=False,
    ):
        self.config = dict(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            emb_dropout=emb_dropout,
            fused_qkv=fused_qkv,
        )

        self.patch_embed = PatchEmbed(image_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = Parameter(np.random.randn(1, 1, embed_dim).astype(np.float32) * 0.02)
        self.pos_embed = Parameter(
            np.random.randn(1, num_patches + 1, embed_dim).astype(np.float32) * 0.02
        )
        self.emb_drop = Dropout(emb_dropout)

        self.blocks = [
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout, fused_qkv=fused_qkv)
            for _ in range(depth)
        ]
        self.norm = LayerNorm(embed_dim)
        self.head = Linear(embed_dim, num_classes)

        self._cls_out_shape = None

    def forward(self, x):
        x = to_device(x, dtype=np.float32)  # accept plain NumPy batches from the DataLoader
        B = x.shape[0]
        patches = self.patch_embed.forward(x)  # B, num_patches, D
        cls = xp.tile(self.cls_token.data, (B, 1, 1))
        tokens = xp.concatenate([cls, patches], axis=1)
        tokens = tokens + self.pos_embed.data
        h = self.emb_drop.forward(tokens)

        for blk in self.blocks:
            h = blk.forward(h)

        h = self.norm.forward(h)
        self._cls_out_shape = h.shape
        cls_out = h[:, 0, :]
        logits = self.head.forward(cls_out)
        return logits

    def backward(self, dlogits):
        dcls_out = self.head.backward(dlogits)

        dh = xp.zeros(self._cls_out_shape, dtype=dcls_out.dtype)
        dh[:, 0, :] = dcls_out
        dh = self.norm.backward(dh)

        for blk in reversed(self.blocks):
            dh = blk.backward(dh)

        dh = self.emb_drop.backward(dh)

        # split gradient: positional embedding (broadcast over batch),
        # cls token (broadcast over batch), and patch tokens.
        self.pos_embed.grad += dh.sum(axis=0, keepdims=True)
        self.cls_token.grad += dh[:, 0:1, :].sum(axis=0, keepdims=True)
        dpatches = dh[:, 1:, :]

        dx = self.patch_embed.backward(dpatches)
        return dx

    def num_parameters(self):
        return int(sum(p.data.size for p in self.parameters()))

    def state_dict(self):
        """Flat name -> host NumPy ndarray mapping (always NumPy, regardless
        of the active backend, so checkpoints are portable across CuPy/NumPy
        machines and can be saved directly with np.savez)."""
        state = {}

        def add(prefix, module):
            for name, v in vars(module).items():
                if isinstance(v, Parameter):
                    state[f"{prefix}.{name}"] = to_host(v.data)
                elif isinstance(v, Module):
                    add(f"{prefix}.{name}", v)
                elif isinstance(v, (list, tuple)):
                    for i, item in enumerate(v):
                        if isinstance(item, Module):
                            add(f"{prefix}.{name}.{i}", item)

        add("model", self)
        return state

    def _reconcile_qkv(self, state):
        """Convert an attention state dict between the split
        (q_proj/k_proj/v_proj) and fused (qkv) layouts so a checkpoint saved
        with either loads into this model. W_qkv == [W_q | W_k | W_v] is an
        exact re-view of the same weights (see src/vit/attention.py)."""
        fused = self.config.get("fused_qkv", False)
        out = dict(state)
        for i in range(self.config["depth"]):
            p = f"model.blocks.{i}.attn"
            has_split = f"{p}.q_proj.W" in state
            has_fused = f"{p}.qkv.W" in state
            if fused and has_split and not has_fused:
                out[f"{p}.qkv.W"] = np.concatenate(
                    [state[f"{p}.{s}.W"] for s in ("q_proj", "k_proj", "v_proj")], axis=1)
                out[f"{p}.qkv.b"] = np.concatenate(
                    [state[f"{p}.{s}.b"] for s in ("q_proj", "k_proj", "v_proj")], axis=0)
                for s in ("q_proj", "k_proj", "v_proj"):
                    out.pop(f"{p}.{s}.W", None)
                    out.pop(f"{p}.{s}.b", None)
            elif not fused and has_fused and not has_split:
                D = self.config["embed_dim"]
                W, b = state[f"{p}.qkv.W"], state[f"{p}.qkv.b"]
                for j, s in enumerate(("q_proj", "k_proj", "v_proj")):
                    out[f"{p}.{s}.W"] = W[:, j * D:(j + 1) * D]
                    out[f"{p}.{s}.b"] = b[j * D:(j + 1) * D]
                out.pop(f"{p}.qkv.W", None)
                out.pop(f"{p}.qkv.b", None)
        return out

    def load_state_dict(self, state):
        """`state` values may be plain NumPy (e.g. freshly loaded from a
        .npz checkpoint) or already on-device; either way they are moved to
        the active backend before being written into the parameter."""
        state = self._reconcile_qkv(state)

        def load(prefix, module):
            for name, v in vars(module).items():
                key = f"{prefix}.{name}"
                if isinstance(v, Parameter):
                    v.data[...] = to_device(state[key], dtype=np.float32)
                elif isinstance(v, Module):
                    load(key, v)
                elif isinstance(v, (list, tuple)):
                    for i, item in enumerate(v):
                        if isinstance(item, Module):
                            load(f"{key}.{i}", item)

        load("model", self)
