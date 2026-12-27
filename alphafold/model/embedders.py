"""Input, recycling and template embedders (supplementary Algorithms 3, 4, 16, 17, 32)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from alphafold.model.evoformer import PairStackBlock
from alphafold.model.primitives import Attention, Linear, one_hot_bins


class InputEmbedder(nn.Module):  # Alg. 3 + relpos (Alg. 4)
    def __init__(self, cfg):
        super().__init__()
        self.k = cfg.relpos_k
        self.a = Linear(cfg.target_feat_dim, cfg.c_z)
        self.b = Linear(cfg.target_feat_dim, cfg.c_z)
        self.relpos = Linear(2 * self.k + 1, cfg.c_z)
        self.m_msa = Linear(cfg.msa_feat_dim, cfg.c_m)
        self.m_tf = Linear(cfg.target_feat_dim, cfg.c_m)

    def forward(self, target_feat, residue_index, msa_feat):
        z = self.a(target_feat)[:, :, None] + self.b(target_feat)[:, None, :]
        d = (residue_index[:, :, None] - residue_index[:, None, :]).clamp(-self.k, self.k) + self.k
        z = z + self.relpos(F.one_hot(d, 2 * self.k + 1).to(z.dtype))
        m = self.m_msa(msa_feat) + self.m_tf(target_feat)[:, None]
        return m, z


class RecyclingEmbedder(nn.Module):  # Alg. 32
    def __init__(self, cfg):
        super().__init__()
        self.ln_m, self.ln_z = nn.LayerNorm(cfg.c_m), nn.LayerNorm(cfg.c_z)
        self.dist = Linear(cfg.recycle_bins, cfg.c_z)
        self.lo, self.hi, self.n = cfg.recycle_min_bin, cfg.recycle_max_bin, cfg.recycle_bins

    def forward(self, m_first_row, z, x_pseudo_beta):
        d = torch.cdist(x_pseudo_beta, x_pseudo_beta)
        return self.ln_m(m_first_row), self.ln_z(z) + self.dist(one_hot_bins(d, self.lo, self.hi, self.n))


class TemplateEmbedder(nn.Module):  # Alg. 16 / 17
    def __init__(self, cfg):
        super().__init__()
        t = cfg.template
        self.pair_in = Linear(t.pair_feat_dim, cfg.c_t)
        self.blocks = nn.ModuleList(PairStackBlock(cfg.c_t, t, template_order=True) for _ in range(t.num_blocks))
        self.ln = nn.LayerNorm(cfg.c_t)
        self.pointwise = Attention(cfg.c_z, cfg.c_t, t.c_hidden_pointwise, t.pointwise_heads, cfg.c_z, gating=False)
        self.angle_1 = Linear(t.angle_feat_dim, cfg.c_m, init="relu")
        self.angle_2 = Linear(cfg.c_m, cfg.c_m)

    def forward(self, z, template_pair_feat, template_angle_feat):
        B, T, L = template_pair_feat.shape[:3]
        t = self.pair_in(template_pair_feat).flatten(0, 1)  # [B*T,L,L,c_t]
        for blk in self.blocks:
            t = blk(t)
        t = self.ln(t).unflatten(0, (B, T)).permute(0, 2, 3, 1, 4)  # [B,L,L,T,c_t]
        z_update = self.pointwise(z.unsqueeze(-2), t).squeeze(-2)
        m_extra = self.angle_2(torch.relu(self.angle_1(template_angle_feat)))  # [B,T,L,c_m]
        return z_update, m_extra
