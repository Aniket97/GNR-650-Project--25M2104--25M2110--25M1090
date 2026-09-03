"""Multi-head self-attention implemented with a manually written backward pass.

In the forward pass, the input is first projected into query, key, and value matrices. These are split across the attention heads, and scaled dot-product attention is then computed.

The main steps are:

```
Q, K, V = xW_q, xW_k, xW_v
scores = (Q K^T) / sqrt(head_dim)
A = softmax(scores)
O = A V
out = O W_o
```

Dropout can optionally be applied to the attention weights and to the final output.

The backward pass is implemented manually using the chain rule. Gradients are propagated from the output back through the value
multiplication, softmax, attention scores, and finally to Q, K, and V.

When `fused_qkv=True`, Q, K, and V are computed using a single `Linear(D -> 3D)` layer instead of three separate `Linear(D -> D)` operations.

This does not change the attention calculation mathematically. The fused weight matrix simply contains the Q, K, and V
projection weights together. The main purpose is to reduce the number of CuPy kernel launches and improve batch-size-1 
inference latency.

The fused implementation also avoids some unnecessary contiguous-array copies during the head reshaping operations.

`VisionTransformer.load_state_dict` handles conversion between fused and separate QKV weights automatically, 
so checkpoints created using either version can be loaded without any changes.
"""

from .backend import xp
from .layers import Module, Linear, Dropout


class MultiHeadSelfAttention(Module):
    def __init__(self, embed_dim, num_heads, attn_dropout=0.0, proj_dropout=0.0,
                 fused_qkv=False):
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_qkv = fused_qkv

        if fused_qkv:
            self.qkv = Linear(embed_dim, 3 * embed_dim)
        else:
            self.q_proj = Linear(embed_dim, embed_dim)
            self.k_proj = Linear(embed_dim, embed_dim)
            self.v_proj = Linear(embed_dim, embed_dim)
        self.out_proj = Linear(embed_dim, embed_dim)

        self.attn_drop = Dropout(attn_dropout)
        self.proj_drop = Dropout(proj_dropout)

        self._cache = None

    # -- head reshapes -----------------------------------------------------
    def _split_heads(self, x):
        B, N, D = x.shape
        x = x.reshape(B, N, self.num_heads, self.head_dim)
        return xp.ascontiguousarray(x.transpose(0, 2, 1, 3))  # B,H,N,hd

    def _merge_heads(self, x):
        B, H, N, hd = x.shape
        x = x.transpose(0, 2, 1, 3)
        return xp.ascontiguousarray(x.reshape(B, N, H * hd))

    # -- forward ---------------------------------------------------------
    def forward(self, x):
        B, N, D = x.shape
        H, hd = self.num_heads, self.head_dim

        if self.fused_qkv:
            qkv = self.qkv.forward(x)                       # B,N,3D
            # one reshape + one transpose -> (3,B,H,N,hd); views, no copy
            qkv = qkv.reshape(B, N, 3, H, hd).transpose(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]                # each B,H,N,hd (strided view)
        else:
            q = self._split_heads(self.q_proj.forward(x))
            k = self._split_heads(self.k_proj.forward(x))
            v = self._split_heads(self.v_proj.forward(x))

        scores = xp.matmul(q, k.swapaxes(-1, -2)) * self.scale  # B,H,N,N
        scores = scores - scores.max(axis=-1, keepdims=True)
        exp = xp.exp(scores)
        attn_probs = exp / exp.sum(axis=-1, keepdims=True)

        attn = self.attn_drop.forward(attn_probs)
        out = xp.matmul(attn, v)                            # B,H,N,hd

        if self.fused_qkv:
            out_merged = out.transpose(0, 2, 1, 3).reshape(B, N, D)
        else:
            out_merged = self._merge_heads(out)

        result = self.out_proj.forward(out_merged)
        result = self.proj_drop.forward(result)

        self._cache = (q, k, v, attn_probs, attn, B, N, D)
        return result

    # -- backward ------------------------------------------------------
    def backward(self, dout):
        q, k, v, attn_probs, attn, B, N, D = self._cache
        H, hd = self.num_heads, self.head_dim

        dresult = self.proj_drop.backward(dout)
        dout_merged = self.out_proj.backward(dresult)       # B,N,D

        dout_heads = dout_merged.reshape(B, N, H, hd).transpose(0, 2, 1, 3)  # B,H,N,hd
        if not self.fused_qkv:
            dout_heads = xp.ascontiguousarray(dout_heads)

        # out = attn @ v
        dv = xp.matmul(attn.swapaxes(-1, -2), dout_heads)   # B,H,N,hd
        dattn = xp.matmul(dout_heads, v.swapaxes(-1, -2))   # B,H,N,N

        dattn_probs = self.attn_drop.backward(dattn)

        # softmax backward: dscores_ij = A_ij * (dA_ij - sum_k(dA_ik * A_ik))
        sum_term = (dattn_probs * attn_probs).sum(axis=-1, keepdims=True)
        dscores = attn_probs * (dattn_probs - sum_term)
        dscores = dscores * self.scale

        dq = xp.matmul(dscores, k)                          # B,H,N,hd
        dk = xp.matmul(dscores.swapaxes(-1, -2), q)         # B,H,N,hd

        if self.fused_qkv:
            # stack the three head-grads and undo the forward reshape/transpose
            dqkv = xp.stack((dq, dk, dv), axis=0)           # 3,B,H,N,hd
            dqkv = dqkv.transpose(1, 3, 0, 2, 4).reshape(B, N, 3 * D)
            return self.qkv.backward(dqkv)

        dq = self._merge_heads(dq)
        dk = self._merge_heads(dk)
        dv = self._merge_heads(dv)
        dx_q = self.q_proj.backward(dq)
        dx_k = self.k_proj.backward(dk)
        dx_v = self.v_proj.backward(dv)
        return dx_q + dx_k + dx_v
