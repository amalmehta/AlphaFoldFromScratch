"""Structure module with Invariant Point Attention (supplementary Algorithms 20-24).

Backbone frames are kept in nanometres internally (as in AlphaFold) and scaled by
`position_scale` (10) to Angstrom for outputs and losses.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from alphafold import geometry
from alphafold.model.primitives import Linear
from alphafold.rigid import Rigid, quat_to_rot


def _expand(T, n):
    """Rigid [B,L] -> broadcastable over n extra trailing (non-vector) dims."""
    rot, trans = T.rot, T.trans
    for _ in range(n):
        rot, trans = rot.unsqueeze(-3), trans.unsqueeze(-2)
    return Rigid(rot, trans)


class InvariantPointAttention(nn.Module):  # Alg. 22
    def __init__(self, c_s, c_z, c_hidden, n_heads, n_qk_points, n_v_points):
        super().__init__()
        self.h, self.c, self.pq, self.pv = n_heads, c_hidden, n_qk_points, n_v_points
        self.q = Linear(c_s, n_heads * c_hidden, bias=False)
        self.k = Linear(c_s, n_heads * c_hidden, bias=False)
        self.v = Linear(c_s, n_heads * c_hidden, bias=False)
        self.q_pts = Linear(c_s, n_heads * n_qk_points * 3)
        self.k_pts = Linear(c_s, n_heads * n_qk_points * 3)
        self.v_pts = Linear(c_s, n_heads * n_v_points * 3)
        self.bias = Linear(c_z, n_heads, bias=False)
        # softplus(x) = 1 at init, so the point term starts with unit weight
        self.head_weights = nn.Parameter(torch.full((n_heads,), math.log(math.e - 1)))
        self.o = Linear(n_heads * (c_z + c_hidden + n_v_points * 4), c_s, init="final")
        self.w_c = math.sqrt(2.0 / (9.0 * n_qk_points))
        self.w_l = math.sqrt(1.0 / 3.0)

    def forward(self, s, z, T):
        B, L, _ = s.shape
        q = self.q(s).view(B, L, self.h, self.c)
        k = self.k(s).view(B, L, self.h, self.c)
        v = self.v(s).view(B, L, self.h, self.c)
        Tg = _expand(T, 2)  # [B,L,1,1]
        q_pts = Tg.apply(self.q_pts(s).view(B, L, self.h, self.pq, 3))
        k_pts = Tg.apply(self.k_pts(s).view(B, L, self.h, self.pq, 3))
        v_pts = Tg.apply(self.v_pts(s).view(B, L, self.h, self.pv, 3))

        logits = torch.einsum("bihc,bjhc->bhij", q, k) / math.sqrt(self.c)
        logits = logits + self.bias(z).permute(0, 3, 1, 2)
        d2 = ((q_pts[:, :, None] - k_pts[:, None, :]) ** 2).sum((-1, -2))  # [B,i,j,H]
        gamma = F.softplus(self.head_weights)
        logits = logits - 0.5 * self.w_c * gamma[None, :, None, None] * d2.permute(0, 3, 1, 2)
        a = torch.softmax(self.w_l * logits, -1)  # [B,H,i,j]

        o = torch.einsum("bhij,bjhc->bihc", a, v)
        o_pts = torch.einsum("bhij,bjhpx->bihpx", a, v_pts)
        o_pts = _expand(T, 2).invert_apply(o_pts)  # back to the local frame of i
        o_norm = torch.sqrt((o_pts ** 2).sum(-1) + 1e-8)
        o_pair = torch.einsum("bhij,bijc->bihc", a, z)
        feats = [o.flatten(2), o_pts.flatten(2), o_norm.flatten(2), o_pair.flatten(2)]
        return self.o(torch.cat(feats, -1))


class BackboneUpdate(nn.Module):  # Alg. 23
    def __init__(self, c_s):
        super().__init__()
        self.lin = Linear(c_s, 6, init="final")

    def forward(self, s):
        u = self.lin(s)
        quat = torch.cat([torch.ones_like(u[..., :1]), u[..., :3]], -1)
        return Rigid(quat_to_rot(quat), u[..., 3:])


class AngleResnet(nn.Module):  # Alg. 20 lines 11-14
    def __init__(self, c_s, c_hidden, n_blocks, n_angles=7):
        super().__init__()
        self.lin_s, self.lin_init = Linear(c_s, c_hidden), Linear(c_s, c_hidden)
        self.blocks = nn.ModuleList(
            nn.ModuleList([Linear(c_hidden, c_hidden, init="relu"), Linear(c_hidden, c_hidden, init="final")])
            for _ in range(n_blocks))
        self.out = Linear(c_hidden, n_angles * 2)
        self.n = n_angles

    def forward(self, s, s_init):
        a = self.lin_s(torch.relu(s)) + self.lin_init(torch.relu(s_init))
        for l1, l2 in self.blocks:
            a = a + l2(torch.relu(l1(torch.relu(a))))
        unnorm = self.out(torch.relu(a)).unflatten(-1, (self.n, 2))
        norm = unnorm / torch.sqrt((unnorm ** 2).sum(-1, keepdim=True).clamp(min=1e-12))
        return unnorm, norm


class StructureModule(nn.Module):  # Alg. 20
    def __init__(self, cfg):
        super().__init__()
        sc = cfg.structure
        self.n_layers, self.scale = sc.num_layers, sc.position_scale
        self.ln_s, self.ln_z = nn.LayerNorm(cfg.c_s), nn.LayerNorm(cfg.c_z)
        self.lin_in = Linear(cfg.c_s, cfg.c_s)
        self.ipa = InvariantPointAttention(cfg.c_s, cfg.c_z, sc.c_ipa, sc.ipa_heads, sc.qk_points, sc.v_points)
        self.drop = nn.Dropout(sc.dropout)
        self.ln_ipa = nn.LayerNorm(cfg.c_s)
        self.transition = nn.Sequential(
            Linear(cfg.c_s, cfg.c_s, init="relu"), nn.ReLU(),
            Linear(cfg.c_s, cfg.c_s, init="relu"), nn.ReLU(),
            Linear(cfg.c_s, cfg.c_s, init="final"))
        self.ln_tr = nn.LayerNorm(cfg.c_s)
        self.bb_update = BackboneUpdate(cfg.c_s)
        self.angles = AngleResnet(cfg.c_s, sc.c_resnet, sc.num_resnet_blocks)

    def forward(self, s, z, aatype):
        s_init = self.ln_s(s)
        z = self.ln_z(z)
        s = self.lin_in(s_init)
        B, L = aatype.shape
        T = Rigid.identity((B, L), s.device, s.dtype)
        out = {"frames": [], "angles": [], "unnorm_angles": []}
        for i in range(self.n_layers):  # weights shared across layers
            s = s + self.ipa(s, z, T)
            s = self.ln_ipa(self.drop(s))
            s = s + self.transition(s)
            s = self.ln_tr(self.drop(s))
            T = T.compose(self.bb_update(s))
            unnorm, angles = self.angles(s, s_init)
            T_ang = T.scale_trans(self.scale)
            out["frames"].append(T_ang.to_tensor())
            out["angles"].append(angles)
            out["unnorm_angles"].append(unnorm)
            if i < self.n_layers - 1:
                T = T.detach_rot()  # stop rotation gradients between layers (Alg. 20 line 20)
        groups = geometry.torsions_to_frames(T_ang, angles, aatype)
        out = {k: torch.stack(v) for k, v in out.items()}  # [layers,B,L,...]
        out["sidechain_frames"] = groups.to_tensor()  # [B,L,8,4,4]
        out["atom14"] = geometry.frames_to_atom14(groups, aatype)  # [B,L,14,3]
        out["single"] = s
        return out
