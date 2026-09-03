"""AdamW optimizer (Loshchilov & Hutter, 2019) implemented from scratch --
Adam moment estimates plus decoupled weight decay (decay applied directly
to the weights, not folded into the gradient)."""
from .backend import xp


class AdamW:
    def __init__(self, params, lr=3e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05):
        self.params = list(params)
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        # p.data already lives on the active backend (GPU or CPU), so
        # zeros_like naturally allocates the moment buffers there too.
        self.m = [xp.zeros_like(p.data) for p in self.params]
        self.v = [xp.zeros_like(p.data) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def set_lr(self, lr):
        self.lr = lr

    def step(self):
        self.t += 1
        b1, b2, eps = self.b1, self.b2, self.eps
        bias_c1 = 1.0 - b1 ** self.t
        bias_c2 = 1.0 - b2 ** self.t

        for i, p in enumerate(self.params):
            g = p.grad
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * (g * g)

            mhat = self.m[i] / bias_c1
            vhat = self.v[i] / bias_c2

            if self.wd:
                p.data -= self.lr * self.wd * p.data  # decoupled weight decay

            p.data -= self.lr * mhat / (xp.sqrt(vhat) + eps)
