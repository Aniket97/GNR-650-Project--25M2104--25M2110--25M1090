"""Word-level tokenizer and a small Transformer text encoder, both trained from scratch.

The vocabulary is built from the training captions only. At test time an unknown word is mapped to a
known form when a simple rule finds one (plural -> singular, British/American spelling is left alone),
otherwise to <unk>. A <bos> token is always present, so the empty prompt used for classifier-free
guidance still has one token to attend to.
"""
import re
from collections import Counter

import torch
from torch import nn

PAD, BOS, UNK = 0, 1, 2
SPECIALS = ["<pad>", "<bos>", "<unk>"]
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\sa-z0-9]")


def words(text):
    return _WORD.findall(text.lower())


class Tokenizer:
    def __init__(self, vocab, max_len=64):
        self.itos = list(vocab)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.max_len = max_len

    @classmethod
    def build(cls, texts, min_count=3, max_size=8192, max_len=64):
        c = Counter(w for t in texts for w in words(t))
        common = [w for w, n in c.most_common(max_size - len(SPECIALS)) if n >= min_count]
        return cls(SPECIALS + common, max_len)

    def _id(self, w):
        i = self.stoi.get(w)
        if i is not None:
            return i
        for cand in (w[:-1] if w.endswith("s") else None, w[:-2] if w.endswith("es") else None,
                     w[:-3] + "y" if w.endswith("ies") else None):
            if cand and cand in self.stoi:
                return self.stoi[cand]
        return UNK

    def encode(self, text):
        ids = [BOS] + [self._id(w) for w in words(text)][: self.max_len - 1]
        return ids + [PAD] * (self.max_len - len(ids))

    def __call__(self, texts):
        return torch.tensor([self.encode(t) for t in texts], dtype=torch.long)

    def unk_rate(self, texts):
        ids = [self._id(w) for t in texts for w in words(t)]
        return sum(i == UNK for i in ids) / max(1, len(ids))

    def state(self):
        return {"vocab": self.itos, "max_len": self.max_len}

    @classmethod
    def from_state(cls, s):
        return cls(s["vocab"], s["max_len"])


class TextEncoder(nn.Module):
    """Pre-LN Transformer encoder. Returns per-token features, a key mask and a pooled vector."""

    def __init__(self, vocab_size, dim=256, depth=6, heads=4, max_len=64, ff_mult=4, dropout=0.0):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, dim)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos, std=0.01)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * ff_mult, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.dim = dim

    def forward(self, ids):
        mask = ids != PAD                                       # True = real token
        x = self.tok(ids) + self.pos[:, : ids.shape[1]]
        x = self.norm(self.enc(x, src_key_padding_mask=~mask))
        m = mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1)
        return x, mask, pooled
