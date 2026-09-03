"""Pre-norm Transformer encoder block.

The input first goes through LayerNorm and multi-head self-attention, followed by a residual connection. 
After that, the result goes through another LayerNorm and the MLP block, which consists of Linear -> GELU -> Linear, 
followed by the second residual connection.

Flow:

```
x -> LN -> MHSA -> Add residual
  -> LN -> MLP -> Add residual
```

Pre-norm is used here instead of post-norm because it was more stable during training, especially 
when training the model from scratch without using learning-rate warmup.

In the experiments, the post-norm version became unstable and diverged for deeper model configurations, 
so pre-norm was used in the final implementation.
"""

from .layers import Module, LayerNorm, Linear, GELU, Dropout
from .attention import MultiHeadSelfAttention


class TransformerBlock(Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.0, attn_dropout=None,
                 fused_qkv=False):
        attn_dropout = dropout if attn_dropout is None else attn_dropout
        self.ln1 = LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, attn_dropout=attn_dropout,
                                           proj_dropout=dropout, fused_qkv=fused_qkv)
        self.ln2 = LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.fc1 = Linear(embed_dim, hidden)
        self.act = GELU()
        self.fc2 = Linear(hidden, embed_dim)
        self.drop = Dropout(dropout)

    def forward(self, x):
        h = self.ln1.forward(x)
        h = self.attn.forward(h)
        x1 = x + h  # residual 1

        h2 = self.ln2.forward(x1)
        h2 = self.fc1.forward(h2)
        h2 = self.act.forward(h2)
        h2 = self.fc2.forward(h2)
        h2 = self.drop.forward(h2)
        x2 = x1 + h2  # residual 2
        return x2

    def backward(self, dout):
        # residual 2: x2 = x1 + h2
        dh2 = self.drop.backward(dout)
        dh2 = self.fc2.backward(dh2)
        dh2 = self.act.backward(dh2)
        dh2 = self.fc1.backward(dh2)
        dh2 = self.ln2.backward(dh2)
        dx1 = dout + dh2

        # residual 1: x1 = x + h
        dh = self.attn.backward(dx1)
        dh = self.ln1.backward(dh)
        dx = dx1 + dh
        return dx
