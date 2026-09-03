"""Basic building blocks used to implement the Vision Transformer from scratch.

This project does not use any automatic differentiation or autograd framework. 
Each layer implements its own `forward()` and `backward()` functions manually.

The `forward()` function performs the normal layer computation, while the `backward()` 
function takes the gradient coming from the next layer and calculates the gradient with respect to the current layer's input.

All gradient calculations are derived manually using the chain rule and implemented directly in code.
"""

import numpy as np

from .backend import xp, to_device


class Parameter:
    """A learnable tensor plus its accumulated gradient.

    `data` always lives on the active backend (GPU if CuPy is usable, host
    NumPy otherwise) -- callers may pass in a plain NumPy array (e.g. from a
    NumPy-based init routine) and it is transferred once here.
    """

    __slots__ = ("data", "grad")

    def __init__(self, data):
        self.data = to_device(data, dtype=np.float32)
        self.grad = xp.zeros_like(self.data)

    def zero_grad(self):
        self.grad.fill(0.0)


class Module:
    """Minimal layer base class: forward/backward + parameter collection."""

    def parameters(self):
        params = []
        for v in vars(self).values():
            if isinstance(v, Parameter):
                params.append(v)
            elif isinstance(v, Module):
                params.extend(v.parameters())
            elif isinstance(v, (list, tuple)): # if it is a list of modules, take params of each one
                for item in v:
                    if isinstance(item, Module):
                        params.extend(item.parameters())
        return params

    def train(self):
        for v in vars(self).values():
            if isinstance(v, Module):
                v.train()
            elif isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, Module):
                        item.train()

    def eval(self):
        for v in vars(self).values():
            if isinstance(v, Module):
                v.eval()
            elif isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, Module):
                        item.eval()

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def backward(self, dout):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Linear(Module):
    """y = x @ W + b, applied over the last dimension of x."""

    def __init__(self, in_features, out_features, bias=True):
        # Glorot/Xavier-uniform init. Randomness is always drawn from NumPy
        # on the host (regardless of active backend) so weight init is
        # reproducible from a NumPy seed whether or not CuPy is active;
        # Parameter() moves the result to the active device.
        limit = np.sqrt(6.0 / (in_features + out_features))
        W = np.random.uniform(-limit, limit, size=(in_features, out_features))
        self.W = Parameter(W)
        self.use_bias = bias
        if bias:
            self.b = Parameter(np.zeros(out_features))
        self._x = None

    def forward(self, x):
        self._x = x
        out = x @ self.W.data
        if self.use_bias:
            out = out + self.b.data
        return out

    def backward(self, dout):
        x = self._x
        in_shape = x.shape
        x2 = x.reshape(-1, in_shape[-1])
        dout2 = dout.reshape(-1, dout.shape[-1])

        self.W.grad += x2.T @ dout2
        if self.use_bias:
            self.b.grad += dout2.sum(axis=0) # summed across the batches

        dx = dout2 @ self.W.data.T
        return dx.reshape(in_shape)


class LayerNorm(Module):
    """Normalizes over the last dimension; per-channel learnable affine."""

    def __init__(self, dim, eps=1e-5):
        self.gamma = Parameter(np.ones(dim))
        self.beta = Parameter(np.zeros(dim))
        self.eps = eps
        self._cache = None

    def forward(self, x):
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        std_inv = 1.0 / xp.sqrt(var + self.eps)
        xhat = (x - mu) * std_inv
        out = self.gamma.data * xhat + self.beta.data
        self._cache = (xhat, std_inv)
        return out

    def backward(self, dout):
        xhat, std_inv = self._cache
        N = dout.shape[-1]

        self.gamma.grad += (dout * xhat).reshape(-1, N).sum(axis=0)
        self.beta.grad += dout.reshape(-1, N).sum(axis=0)

        dxhat = dout * self.gamma.data
        # Standard LayerNorm backward (Ba et al., 2016):
        # dx = (1/N) * std_inv * (N*dxhat - sum(dxhat) - xhat*sum(dxhat*xhat))
        sum_dxhat = dxhat.sum(axis=-1, keepdims=True)
        sum_dxhat_xhat = (dxhat * xhat).sum(axis=-1, keepdims=True)
        dx = (1.0 / N) * std_inv * (N * dxhat - sum_dxhat - xhat * sum_dxhat_xhat)
        return dx


class GELU(Module):
    """GELU activation, tanh approximation (as used in the original ViT/BERT)."""

    _C = np.sqrt(2.0 / np.pi)

    def __init__(self):
        self._x = None
        self._tanh = None

    def forward(self, x):
        self._x = x
        inner = self._C * (x + 0.044715 * x ** 3)
        t = xp.tanh(inner)
        self._tanh = t
        return 0.5 * x * (1.0 + t)

    def backward(self, dout):
        x, t = self._x, self._tanh
        dinner_dx = self._C * (1.0 + 3.0 * 0.044715 * x ** 2)
        dtanh = (1.0 - t ** 2) * dinner_dx
        dgelu_dx = 0.5 * (1.0 + t) + 0.5 * x * dtanh
        return dout * dgelu_dx


class Dropout(Module):
    """Inverted dropout; identity in eval mode."""

    def __init__(self, p=0.0):
        self.p = p
        self.training = True
        self._mask = None

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def forward(self, x):
        if not self.training or self.p <= 0.0:
            self._mask = None
            return x

        self._mask = (xp.random.rand(*x.shape) > self.p).astype(x.dtype) / (1.0 - self.p)
        return x * self._mask

    def backward(self, dout):
        if self._mask is None:
            return dout
        return dout * self._mask
