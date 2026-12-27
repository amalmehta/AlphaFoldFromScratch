"""The full AlphaFold model (supplementary Algorithm 2) with recycling (Algorithm 30)."""
import torch
import torch.nn as nn

from alphafold import geometry
from alphafold.model.embedders import InputEmbedder, RecyclingEmbedder, TemplateEmbedder
from alphafold.model.evoformer import EvoformerStack
from alphafold.model.primitives import Linear
from alphafold.model.structure_module import StructureModule


class Heads(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg.heads
        self.plddt = nn.Sequential(nn.LayerNorm(cfg.c_s), Linear(cfg.c_s, h.c_plddt, init="relu"), nn.ReLU(),
                                   Linear(h.c_plddt, h.c_plddt, init="relu"), nn.ReLU(),
                                   Linear(h.c_plddt, h.plddt_bins, init="final"))
        self.distogram = Linear(cfg.c_z, h.distogram_bins, init="final")
        self.masked_msa = Linear(cfg.c_m, 23, init="final")
        self.resolved = Linear(cfg.c_s, 37, init="final")
        self.pae = Linear(cfg.c_z, h.pae_bins, init="final")

    def forward(self, m, z, s_sm):
        d = self.distogram(z)
        return {
            "plddt_logits": self.plddt(s_sm),
            "distogram_logits": d + d.transpose(1, 2),
            "masked_msa_logits": self.masked_msa(m),
            "resolved_logits": self.resolved(s_sm),
            "pae_logits": self.pae(z),
        }


class AlphaFold(nn.Module):
    def __init__(self, cfg, grad_ckpt=False):
        super().__init__()
        self.cfg = cfg
        self.input_embedder = InputEmbedder(cfg)
        self.recycling_embedder = RecyclingEmbedder(cfg)
        self.template_embedder = TemplateEmbedder(cfg) if cfg.template.enabled else None
        self.extra_msa_embedder = Linear(cfg.extra_msa_feat_dim, cfg.c_e)
        self.extra_msa_stack = EvoformerStack(cfg.c_e, cfg.c_z, cfg.c_s, cfg.extra_msa, global_column=True,
                                              single_out=False, grad_ckpt=grad_ckpt)
        self.evoformer = EvoformerStack(cfg.c_m, cfg.c_z, cfg.c_s, cfg.evoformer, grad_ckpt=grad_ckpt)
        self.structure_module = StructureModule(cfg)
        self.heads = Heads(cfg)

    def iteration(self, f, prev):
        m, z = self.input_embedder(f["target_feat"], f["residue_index"], f["msa_feat"])
        n_clust = m.shape[1]
        m1, dz = self.recycling_embedder(prev["m1"], prev["z"], prev["x"])
        m = torch.cat([m[:, :1] + m1[:, None], m[:, 1:]], 1)
        z = z + dz
        if self.template_embedder is not None and "template_pair_feat" in f:
            dz, m_t = self.template_embedder(z, f["template_pair_feat"], f["template_angle_feat"])
            z = z + dz * f["template_present"][:, None, None, None]
            m = torch.cat([m, m_t], 1)
        e = self.extra_msa_embedder(f["extra_msa_feat"])
        _, z, _ = self.extra_msa_stack(e, z)
        m, z, s = self.evoformer(m, z)
        # under mixed precision the trunk runs in bf16; geometry and heads stay in fp32
        m, z, s = m.float(), z.float(), s.float()
        with torch.autocast(device_type=m.device.type, enabled=False):
            sm = self.structure_module(s, z, f["aatype"])
            out = self.heads(m[:, :n_clust], z, sm["single"])
        out.update(sm)
        out["m1"], out["z"] = m[:, 0], z
        return out

    def forward(self, feats, num_iters=None):
        """feats: dict of tensors; MSA-derived entries carry a leading recycle dim [R, B, ...].

        Runs `num_iters` (default R) recycling iterations; only the last one keeps gradients.
        """
        R = feats["msa_feat"].shape[0]
        num_iters = R if num_iters is None else num_iters
        B, L = feats["aatype"].shape
        dev, dt = feats["msa_feat"].device, feats["msa_feat"].dtype
        prev = {"m1": torch.zeros(B, L, self.cfg.c_m, device=dev, dtype=dt),
                "z": torch.zeros(B, L, L, self.cfg.c_z, device=dev, dtype=dt),
                "x": torch.zeros(B, L, 3, device=dev, dtype=dt)}
        per_recycle = ("msa_feat", "extra_msa_feat")
        for it in range(num_iters):
            last = it == num_iters - 1
            f = {k: (v[it] if k in per_recycle else v) for k, v in feats.items()}
            with torch.set_grad_enabled(last and torch.is_grad_enabled()):
                out = self.iteration(f, prev)
            if not last:
                x37, m37 = geometry.atom14_to_atom37(f["aatype"], out["atom14"])
                x_cb, _ = geometry.pseudo_beta(f["aatype"], x37, m37)
                prev = {"m1": out["m1"].detach(), "z": out["z"].detach(), "x": x_cb.detach()}
        out["num_iters"] = num_iters
        return out
