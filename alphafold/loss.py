"""Training losses (supplementary 1.9): FAPE, torsions, distogram, masked MSA, pLDDT,
experimentally-resolved, structural violations and predicted aligned error."""
import torch
import torch.nn.functional as F

from alphafold import residue_constants as rc
from alphafold.rigid import Rigid


def _masked_mean(x, mask, dims=None, eps=1e-8):
    mask = mask.expand_as(x)
    if dims is None:
        return (x * mask).sum() / (mask.sum() + eps)
    return (x * mask).sum(dims) / (mask.sum(dims) + eps)


# --------------------------------------------------------------------------- FAPE
def fape(pred_frames, true_frames, frames_mask, pred_pos, true_pos, pos_mask,
         clamp=10.0, length_scale=10.0, eps=1e-4):
    """Supplementary Alg. 28. Frames [*, F], positions [*, A, 3]; returns [*]."""
    def local(frames, pos):
        rot = frames.rot[..., :, None, :, :]
        trans = frames.trans[..., :, None, :]
        return Rigid(rot, trans).invert_apply(pos[..., None, :, :])  # [*, F, A, 3]

    d = torch.sqrt(((local(pred_frames, pred_pos) - local(true_frames, true_pos)) ** 2).sum(-1) + eps)
    if clamp is not None:
        d = d.clamp(max=clamp)
    mask = frames_mask[..., :, None] * pos_mask[..., None, :]
    return (d * mask).sum((-1, -2)) / (mask.sum((-1, -2)) + 1e-8) / length_scale


def rename_symmetric_atoms(pred_x14, b):
    """Supplementary Alg. 26: pick, per residue, the naming of symmetric atoms that best matches."""
    gt, alt = b["atom14_gt_positions"], b["atom14_alt_gt_positions"]
    exists, amb = b["atom14_gt_exists"], b["atom14_is_ambiguous"]
    B, L = exists.shape[:2]

    def pdist(x):
        x = x.reshape(B, L * 14, 3)
        return torch.sqrt(((x[:, :, None] - x[:, None]) ** 2).sum(-1) + 1e-10).reshape(B, L, 14, L, 14)

    pd, gd, ad = pdist(pred_x14), pdist(gt), pdist(alt)
    mask = (exists * amb)[:, :, :, None, None] * (exists * (1 - amb))[:, None, None]
    err_gt = (torch.abs(pd - gd) * mask).sum((2, 3, 4))
    err_alt = (torch.abs(pd - ad) * mask).sum((2, 3, 4))
    use_alt = (err_alt < err_gt).float()  # [B, L]
    a = use_alt[..., None, None]
    return {
        "atom14_gt_positions": (1 - a) * gt + a * alt,
        "atom14_gt_exists": (1 - use_alt[..., None]) * exists + use_alt[..., None] * b["atom14_alt_gt_exists"],
        "rigidgroups_gt_frames": torch.where(use_alt[..., None, None, None].bool(),
                                             b["rigidgroups_alt_gt_frames"], b["rigidgroups_gt_frames"]),
        "use_alt": use_alt,
    }


def backbone_fape(out, b, cfg, clamped=True):
    pred = Rigid.from_tensor(out["frames"])  # [layers, B, L]
    true = Rigid.from_tensor(b["rigidgroups_gt_frames"][:, :, 0])  # [B, L]
    mask = b["rigidgroups_gt_exists"][:, :, 0]
    l = fape(pred, true, mask, pred.trans, true.trans, mask,
             clamp=cfg.fape_clamp if clamped else None, length_scale=cfg.fape_length_scale)
    return l.mean(0)  # average over layers -> [B]


def sidechain_fape(out, renamed, b, cfg):
    B, L = b["aatype"].shape
    pred_frames = Rigid.from_tensor(out["sidechain_frames"].reshape(B, L * 8, 4, 4))
    true_frames = Rigid.from_tensor(renamed["rigidgroups_gt_frames"].reshape(B, L * 8, 4, 4))
    return fape(pred_frames, true_frames, b["rigidgroups_gt_exists"].reshape(B, L * 8),
                out["atom14"].reshape(B, L * 14, 3), renamed["atom14_gt_positions"].reshape(B, L * 14, 3),
                renamed["atom14_gt_exists"].reshape(B, L * 14),
                clamp=cfg.fape_clamp, length_scale=cfg.fape_length_scale)


# --------------------------------------------------------------------------- torsions
def torsion_loss(out, b, cfg):
    """Supplementary Alg. 27, averaged over structure-module layers."""
    pred, unnorm = out["angles"], out["unnorm_angles"]  # [layers, B, L, 7, 2]
    true, alt, mask = b["torsion_sincos"], b["torsion_alt_sincos"], b["torsion_mask"]
    d = torch.minimum(((pred - true) ** 2).sum(-1), ((pred - alt) ** 2).sum(-1))
    l_torsion = _masked_mean(d, mask, dims=(-1, -2))
    norm = torch.sqrt((unnorm ** 2).sum(-1) + 1e-8)
    l_norm = _masked_mean(torch.abs(norm - 1), b["seq_mask"][..., None], dims=(-1, -2))
    return (l_torsion + cfg.angle_norm_weight * l_norm).mean(0)


# --------------------------------------------------------------------------- heads
def distogram_loss(out, b, model_cfg):
    h = model_cfg.heads
    edges = torch.linspace(h.distogram_min, h.distogram_max, h.distogram_bins - 1, device=out["atom14"].device)
    x, m = b["pseudo_beta"], b["pseudo_beta_mask"]
    d2 = ((x[:, :, None] - x[:, None]) ** 2).sum(-1)
    target = (d2[..., None] > edges ** 2).sum(-1)
    ce = F.cross_entropy(out["distogram_logits"].permute(0, 3, 1, 2), target, reduction="none")
    return _masked_mean(ce, m[:, :, None] * m[:, None], dims=(-1, -2))


def masked_msa_loss(out, b):
    ce = F.cross_entropy(out["masked_msa_logits"].permute(0, 3, 1, 2), b["true_msa"], reduction="none")
    return _masked_mean(ce, b["bert_mask"], dims=(-1, -2))


def lddt_ca(pred_ca, true_ca, mask, cutoff=15.0):
    """Per-residue lDDT of C-alpha atoms (no stereochemistry checks). Returns [B, L] in [0, 1]."""
    dt = torch.cdist(true_ca, true_ca)
    dp = torch.cdist(pred_ca, pred_ca)
    L = mask.shape[-1]
    pair = (dt < cutoff).float() * mask[:, :, None] * mask[:, None] * (1 - torch.eye(L, device=mask.device))
    err = torch.abs(dt - dp)
    score = sum((err < t).float() for t in (0.5, 1.0, 2.0, 4.0)) / 4
    return (score * pair).sum(-1) / (pair.sum(-1) + 1e-10)


def _resolution_ok(b, cfg):
    r = b["resolution"]
    return ((r >= cfg.min_resolution) & (r <= cfg.max_resolution)).float()


def plddt_loss(out, b, cfg, n_bins):
    ca = 1
    pred = out["atom14"][:, :, ca].detach()
    true = b["atom14_gt_positions"][:, :, ca]
    mask = b["atom14_gt_exists"][:, :, ca]
    lddt = lddt_ca(pred, true, mask)
    target = (lddt * n_bins).long().clamp(max=n_bins - 1)
    ce = F.cross_entropy(out["plddt_logits"].permute(0, 2, 1), target, reduction="none")
    return _masked_mean(ce, mask, dims=-1) * _resolution_ok(b, cfg), lddt


def experimentally_resolved_loss(out, b, cfg):
    exists37 = torch.as_tensor(rc.tables["restype_atom37_mask"], device=b["aatype"].device)[b["aatype"]]
    bce = F.binary_cross_entropy_with_logits(out["resolved_logits"], b["all_atom_mask"], reduction="none")
    return _masked_mean(bce, exists37, dims=(-1, -2)) * _resolution_ok(b, cfg)


def pae_loss(out, b, model_cfg):
    h = model_cfg.heads
    pred = Rigid.from_tensor(out["frames"][-1])
    true = Rigid.from_tensor(b["rigidgroups_gt_frames"][:, :, 0])
    mask = b["rigidgroups_gt_exists"][:, :, 0]

    def aligned(T):
        return Rigid(T.rot[:, :, None], T.trans[:, :, None]).invert_apply(T.trans[:, None])

    e2 = ((aligned(pred) - aligned(true)) ** 2).sum(-1).detach()
    edges = torch.linspace(0, h.pae_max, h.pae_bins - 1, device=e2.device)
    target = (e2[..., None] > edges ** 2).sum(-1)
    ce = F.cross_entropy(out["pae_logits"].permute(0, 3, 1, 2), target, reduction="none")
    return _masked_mean(ce, mask[:, :, None] * mask[:, None], dims=(-1, -2))


# --------------------------------------------------------------------------- violations
def _bond_tables(device):
    """Intra-residue lower/upper distance bounds [21, 14, 14] from the measured geometry."""
    geom = rc.load_ideal_geometry()
    n = len(rc.resnames)
    lower = torch.zeros(n, 14, 14)
    upper = torch.full((n, 14, 14), 1e10)
    elem = torch.as_tensor(rc.tables["atom14_element"])
    vdw = torch.tensor([rc.van_der_waals_radius[e] for e in "CNOS"])
    for r, name in enumerate(rc.resnames):
        names = rc.restype_name_to_atom14_names[name]
        for i, a in enumerate(names):
            for j, c in enumerate(names):
                if a and c and i != j:
                    lower[r, i, j] = vdw[elem[r, i]] + vdw[elem[r, j]] - 1.5
        for a, c, mean, std in geom["bonds"][name]:
            i, j = names.index(a), names.index(c)
            tol = 12 * max(std, 0.01)
            lower[r, i, j] = lower[r, j, i] = mean - tol
            upper[r, i, j] = upper[r, j, i] = mean + tol
    return lower.to(device), upper.to(device)


def violation_loss(x14, b, atom_mask=None, tol_sigma=12.0, clash_tol=1.5):
    """Bond-length / angle violations across peptide bonds plus steric clashes. Returns (loss, metrics).

    atom_mask defaults to every atom the residue type has (right for predictions)."""
    aatype, res_idx = b["aatype"], b["residue_index"]
    exists = b["atom14_atom_exists"] if atom_mask is None else atom_mask
    N, CA, C = 0, 1, 2
    connected = ((res_idx[:, 1:] - res_idx[:, :-1]) == 1).float() * exists[:, :-1, C] * exists[:, 1:, N]
    c, n_next = x14[:, :-1, C], x14[:, 1:, N]
    ca, ca_next = x14[:, :-1, CA], x14[:, 1:, CA]
    bond = torch.sqrt(((c - n_next) ** 2).sum(-1) + 1e-8)
    is_pro = (aatype[:, 1:] == rc.restype_order["P"]).float()
    mu = is_pro * rc.between_res_bond_length_c_n_pro[0] + (1 - is_pro) * rc.between_res_bond_length_c_n[0]
    sd = is_pro * rc.between_res_bond_length_c_n_pro[1] + (1 - is_pro) * rc.between_res_bond_length_c_n[1]
    bond_err = F.relu(torch.abs(bond - mu) - tol_sigma * sd)

    def cos(a, b_, c_):
        u, v = a - b_, c_ - b_
        return (u * v).sum(-1) / torch.sqrt((u ** 2).sum(-1) * (v ** 2).sum(-1) + 1e-8)

    ang1 = F.relu(torch.abs(cos(ca, c, n_next) - rc.between_res_cos_angles_ca_c_n[0])
                  - tol_sigma * rc.between_res_cos_angles_ca_c_n[1])
    ang2 = F.relu(torch.abs(cos(c, n_next, ca_next) - rc.between_res_cos_angles_c_n_ca[0])
                  - tol_sigma * rc.between_res_cos_angles_c_n_ca[1])
    peptide = _masked_mean(bond_err + ang1 + ang2, connected, dims=-1)

    # clashes between residues
    B, L = aatype.shape
    elem = torch.as_tensor(rc.tables["atom14_element"], device=x14.device)[aatype]
    vdw = torch.tensor([rc.van_der_waals_radius[e] for e in "CNOS"], device=x14.device)[elem]
    xf, ef, vf = x14.reshape(B, L * 14, 3), exists.reshape(B, L * 14), vdw.reshape(B, L * 14)
    d = torch.sqrt(((xf[:, :, None] - xf[:, None]) ** 2).sum(-1) + 1e-10)
    res = torch.arange(L, device=x14.device).repeat_interleave(14)
    atom = torch.arange(14, device=x14.device).repeat(L)
    pair = ef[:, :, None] * ef[:, None] * (res[:, None] < res[None, :]).float()
    # the peptide bond C(i)-N(i+1) is not a clash; neither are disulfides
    peptide_pair = (res[None, :] == res[:, None] + 1) & (atom[:, None] == C) & (atom[None, :] == N)
    sg = torch.as_tensor(rc.restype_name_to_atom14_names["CYS"].index("SG"))
    is_cys_sg = (aatype == rc.restype_order["C"]).repeat_interleave(14, -1) & (atom == sg)
    disulfide = is_cys_sg[:, :, None] & is_cys_sg[:, None]
    pair = pair * (~peptide_pair).float() * (~disulfide).float()
    clash = F.relu(vf[:, :, None] + vf[:, None] - clash_tol - d) * pair
    clash_loss = clash.sum((-1, -2)) / (ef.sum(-1) + 1e-6)

    # within-residue bounds
    lower, upper = _bond_tables(x14.device)
    lo, up = lower[aatype], upper[aatype]
    dr = torch.sqrt(((x14[:, :, :, None] - x14[:, :, None]) ** 2).sum(-1) + 1e-10)
    m = exists[:, :, :, None] * exists[:, :, None]
    within = ((F.relu(lo - dr) + F.relu(dr - up)) * m).sum((-1, -2, -3)) / (exists.sum((-1, -2)) + 1e-6)

    metrics = {"violations_peptide": peptide.detach(), "violations_clash": clash_loss.detach(),
               "violations_within": within.detach()}
    return peptide + clash_loss + within, metrics


# --------------------------------------------------------------------------- total
def alphafold_loss(out, b, cfg, model_cfg, clamp_fape=True):
    """Weighted sum (supplementary eq. 7). Returns (scalar loss, dict of metrics)."""
    renamed = rename_symmetric_atoms(out["atom14"], b)
    terms = {
        "fape_bb": backbone_fape(out, b, cfg, clamped=clamp_fape),
        "fape_sc": sidechain_fape(out, renamed, b, cfg),
        "torsion": torsion_loss(out, b, cfg),
        "distogram": distogram_loss(out, b, model_cfg),
        "masked_msa": masked_msa_loss(out, b),
    }
    terms["plddt"], lddt = plddt_loss(out, b, cfg, model_cfg.heads.plddt_bins)
    total = (cfg.fape_weight * terms["fape_sc"]
             + cfg.aux_weight * (terms["fape_bb"] + terms["torsion"])
             + cfg.distogram_weight * terms["distogram"]
             + cfg.masked_msa_weight * terms["masked_msa"]
             + cfg.plddt_weight * terms["plddt"])
    if cfg.experimentally_resolved_weight > 0:
        terms["resolved"] = experimentally_resolved_loss(out, b, cfg)
        total = total + cfg.experimentally_resolved_weight * terms["resolved"]
    if cfg.violation_weight > 0:
        terms["violation"], vm = violation_loss(out["atom14"], b)
        terms.update(vm)
        total = total + cfg.violation_weight * terms["violation"]
    if cfg.pae_weight > 0:
        terms["pae"] = pae_loss(out, b, model_cfg)
        total = total + cfg.pae_weight * terms["pae"]
    mask = b["atom14_gt_exists"][:, :, 1]
    terms["lddt_ca"] = _masked_mean(lddt, mask, dims=-1)
    metrics = {k: v.detach().mean().item() for k, v in terms.items()}
    return total.mean(), metrics
