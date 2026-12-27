"""Linear layers with AlphaFold's initialisers, gated multi-head attention, shared dropout."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Linear(nn.Linear):
    """init: 'default' (LeCun), 'relu' (He), 'glorot', 'gating' (w=0, b=1), 'final' (zeros)."""

    def __init__(self, c_in, c_out, bias=True, init="default"):
        super().__init__(c_in, c_out, bias=bias)
        with torch.no_grad():
            if init == "default":
                # truncated normal at +-2 std, rescaled so the post-truncation std is 1/sqrt(fan_in)
                std = math.sqrt(1.0 / c_in) / 0.87962566
                nn.init.trunc_normal_(self.weight, std=std, a=-2 * std, b=2 * std)
            elif init == "relu":
                nn.init.kaiming_normal_(self.weight, nonlinearity="relu")
            elif init == "glorot":
                nn.init.xavier_uniform_(self.weight)
            elif init in ("gating", "final"):
                self.weight.zero_()
            else:
                raise ValueError(init)
            if bias:
                self.bias.fill_(1.0 if init == "gating" else 0.0)


class Attention(nn.Module):
    """Gated multi-head attention (supplementary 1.6): q,k,v from inputs, optional additive biases."""

    def __init__(self, c_q, c_kv, c_hidden, n_heads, c_out, gating=True):
        super().__init__()
        self.h, self.c = n_heads, c_hidden
        self.q = Linear(c_q, n_heads * c_hidden, bias=False, init="glorot")
        self.k = Linear(c_kv, n_heads * c_hidden, bias=False, init="glorot")
        self.v = Linear(c_kv, n_heads * c_hidden, bias=False, init="glorot")
        self.g = Linear(c_q, n_heads * c_hidden, init="gating") if gating else None
        self.o = Linear(n_heads * c_hidden, c_out, init="final")

    def forward(self, x_q, x_kv, biases=()):
        """x_q [*, Q, c_q], x_kv [*, K, c_kv], biases broadcastable to [*, H, Q, K]."""
        q = self.q(x_q).unflatten(-1, (self.h, self.c)).transpose(-2, -3)  # [*,H,Q,c]
        k = self.k(x_kv).unflatten(-1, (self.h, self.c)).transpose(-2, -3)
        v = self.v(x_kv).unflatten(-1, (self.h, self.c)).transpose(-2, -3)
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.c)
        for b in biases:
            logits = logits + b
        o = (torch.softmax(logits, -1) @ v).transpose(-2, -3).flatten(-2)  # [*,Q,H*c]
        if self.g is not None:
            o = o * torch.sigmoid(self.g(x_q))
        return self.o(o)


class SharedDropout(nn.Module):
    """Dropout whose mask is shared along one axis (rows or columns), supplementary 1.11.6."""

    def __init__(self, p, shared_dim):
        super().__init__()
        self.p, self.shared_dim = p, shared_dim

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        shape = list(x.shape)
        shape[self.shared_dim] = 1
        mask = x.new_empty(shape).bernoulli_(1 - self.p) / (1 - self.p)
        return x * mask


def one_hot_bins(x, lo, hi, n):
    """Bin x into n bins with edges linspace(lo, hi, n-1); returns one-hot [..., n]."""
    x = x.float()  # bin in fp32 even under mixed precision
    edges = torch.linspace(lo, hi, n - 1, device=x.device)
    return F.one_hot(torch.bucketize(x, edges), n).to(x.dtype)
