"""Evoformer and Extra-MSA stacks (supplementary Algorithms 6-19).

m: MSA representation [B, S, L, c_m]; z: pair representation [B, L, L, c_z].
"""
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from alphafold.model.primitives import Attention, Linear, SharedDropout


class MSARowAttentionWithPairBias(nn.Module):  # Alg. 7
    def __init__(self, c_m, c_z, c_hidden, n_heads):
        super().__init__()
        self.ln_m, self.ln_z = nn.LayerNorm(c_m), nn.LayerNorm(c_z)
        self.bias = Linear(c_z, n_heads, bias=False)
        self.att = Attention(c_m, c_m, c_hidden, n_heads, c_m)

    def forward(self, m, z):
        m = self.ln_m(m)
        b = self.bias(self.ln_z(z)).permute(0, 3, 1, 2).unsqueeze(1)  # [B,1,H,L,L]
        return self.att(m, m, [b])


class MSAColumnAttention(nn.Module):  # Alg. 8
    def __init__(self, c_m, c_hidden, n_heads):
        super().__init__()
        self.ln = nn.LayerNorm(c_m)
        self.att = Attention(c_m, c_m, c_hidden, n_heads, c_m)

    def forward(self, m):
        m = self.ln(m.transpose(1, 2))
        return self.att(m, m).transpose(1, 2)


class MSAColumnGlobalAttention(nn.Module):  # Alg. 19
    def __init__(self, c_m, c_hidden, n_heads):
        super().__init__()
        self.h, self.c = n_heads, c_hidden
        self.ln = nn.LayerNorm(c_m)
        self.q = Linear(c_m, n_heads * c_hidden, bias=False, init="glorot")
        self.k = Linear(c_m, c_hidden, bias=False, init="glorot")
        self.v = Linear(c_m, c_hidden, bias=False, init="glorot")
        self.g = Linear(c_m, n_heads * c_hidden, init="gating")
        self.o = Linear(n_heads * c_hidden, c_m, init="final")

    def forward(self, m):
        m = self.ln(m.transpose(1, 2))  # [B,L,S,c]
        q = self.q(m.mean(2)).unflatten(-1, (self.h, self.c))  # [B,L,H,c]
        k, v = self.k(m), self.v(m)  # [B,L,S,c]
        a = torch.softmax(torch.einsum("blhc,blsc->blhs", q, k) / math.sqrt(self.c), -1)
        o = torch.einsum("blhs,blsc->blhc", a, v)  # [B,L,H,c]
        g = torch.sigmoid(self.g(m)).unflatten(-1, (self.h, self.c))  # [B,L,S,H,c]
        return self.o((g * o.unsqueeze(2)).flatten(-2)).transpose(1, 2)


class Transition(nn.Module):  # Alg. 9 / 15
    def __init__(self, c, n):
        super().__init__()
        self.ln = nn.LayerNorm(c)
        self.l1 = Linear(c, n * c, init="relu")
        self.l2 = Linear(n * c, c, init="final")

    def forward(self, x):
        return self.l2(torch.relu(self.l1(self.ln(x))))


class OuterProductMean(nn.Module):  # Alg. 10
    def __init__(self, c_m, c_z, c_hidden):
        super().__init__()
        self.ln = nn.LayerNorm(c_m)
        self.a, self.b = Linear(c_m, c_hidden), Linear(c_m, c_hidden)
        self.o = Linear(c_hidden * c_hidden, c_z, init="final")

    def forward(self, m):
        m = self.ln(m)
        a, b = self.a(m), self.b(m)
        o = torch.einsum("bsic,bsjd->bijcd", a, b) / m.shape[1]
        return self.o(o.flatten(-2))


class TriangleMultiplication(nn.Module):  # Alg. 11 (outgoing) / 12 (incoming)
    def __init__(self, c_z, c_hidden, outgoing=True):
        super().__init__()
        self.outgoing = outgoing
        self.ln_in, self.ln_out = nn.LayerNorm(c_z), nn.LayerNorm(c_hidden)
        self.a_p, self.a_g = Linear(c_z, c_hidden), Linear(c_z, c_hidden, init="gating")
        self.b_p, self.b_g = Linear(c_z, c_hidden), Linear(c_z, c_hidden, init="gating")
        self.g = Linear(c_z, c_z, init="gating")
        self.o = Linear(c_hidden, c_z, init="final")

    def forward(self, z):
        z = self.ln_in(z)
        a = torch.sigmoid(self.a_g(z)) * self.a_p(z)
        b = torch.sigmoid(self.b_g(z)) * self.b_p(z)
        if self.outgoing:
            x = torch.einsum("bikc,bjkc->bijc", a, b)
        else:
            x = torch.einsum("bkic,bkjc->bijc", a, b)
        return torch.sigmoid(self.g(z)) * self.o(self.ln_out(x))


class TriangleAttention(nn.Module):  # Alg. 13 (starting node) / 14 (ending node)
    def __init__(self, c_z, c_hidden, n_heads, starting=True):
        super().__init__()
        self.starting = starting
        self.ln = nn.LayerNorm(c_z)
        self.bias = Linear(c_z, n_heads, bias=False)
        self.att = Attention(c_z, c_z, c_hidden, n_heads, c_z)

    def forward(self, z):
        if not self.starting:
            z = z.transpose(1, 2)
        z = self.ln(z)
        b = self.bias(z).permute(0, 3, 1, 2).unsqueeze(1)  # [B,1,H,L,L]
        out = self.att(z, z, [b])
        return out if self.starting else out.transpose(1, 2)


class PairStackBlock(nn.Module):
    """Triangle updates + pair transition (the pair half of an Evoformer block)."""

    def __init__(self, c_z, cfg, template_order=False):
        super().__init__()
        self.template_order = template_order
        self.tri_mul_out = TriangleMultiplication(c_z, cfg.c_hidden_mul, outgoing=True)
        self.tri_mul_in = TriangleMultiplication(c_z, cfg.c_hidden_mul, outgoing=False)
        self.tri_att_start = TriangleAttention(c_z, cfg.c_hidden_pair, cfg.pair_heads, starting=True)
        self.tri_att_end = TriangleAttention(c_z, cfg.c_hidden_pair, cfg.pair_heads, starting=False)
        self.transition = Transition(c_z, cfg.transition_n)
        self.drop_row = SharedDropout(cfg.pair_dropout, 1)
        self.drop_col = SharedDropout(cfg.pair_dropout, 2)

    def forward(self, z):
        mul = [lambda z: self.drop_row(self.tri_mul_out(z)), lambda z: self.drop_row(self.tri_mul_in(z))]
        att = [lambda z: self.drop_row(self.tri_att_start(z)), lambda z: self.drop_col(self.tri_att_end(z))]
        for f in (att + mul if self.template_order else mul + att):
            z = z + f(z)
        return z + self.transition(z)


class EvoformerBlock(nn.Module):  # Alg. 6 (and Alg. 18 when global_column=True)
    def __init__(self, c_m, c_z, cfg, global_column=False):
        super().__init__()
        self.row_att = MSARowAttentionWithPairBias(c_m, c_z, cfg.c_hidden_msa, cfg.msa_heads)
        self.col_att = (MSAColumnGlobalAttention if global_column else MSAColumnAttention)(
            c_m, cfg.c_hidden_msa, cfg.msa_heads)
        self.msa_transition = Transition(c_m, cfg.transition_n)
        self.opm = OuterProductMean(c_m, c_z, cfg.c_hidden_opm)
        self.pair = PairStackBlock(c_z, cfg)
        self.drop_msa = SharedDropout(cfg.msa_dropout, 1)

    def forward(self, m, z):
        m = m + self.drop_msa(self.row_att(m, z))
        m = m + self.col_att(m)
        m = m + self.msa_transition(m)
        z = z + self.opm(m)
        return m, self.pair(z)


class EvoformerStack(nn.Module):
    def __init__(self, c_m, c_z, c_s, cfg, global_column=False, single_out=True, grad_ckpt=False):
        super().__init__()
        self.blocks = nn.ModuleList(EvoformerBlock(c_m, c_z, cfg, global_column) for _ in range(cfg.num_blocks))
        self.single = Linear(c_m, c_s) if single_out else None
        self.grad_ckpt = grad_ckpt

    def forward(self, m, z):
        for blk in self.blocks:
            if self.grad_ckpt and self.training:
                m, z = checkpoint(blk, m, z, use_reentrant=False)
            else:
                m, z = blk(m, z)
        s = self.single(m[:, 0]) if self.single is not None else None
        return m, z, s
