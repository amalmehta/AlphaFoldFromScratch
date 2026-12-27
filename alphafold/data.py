"""Feature pipeline: protein chain (+ optional MSA / templates) -> model inputs and loss targets."""
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from alphafold import geometry
from alphafold import residue_constants as rc
from alphafold.model.primitives import one_hot_bins
from alphafold.rigid import Rigid


# --------------------------------------------------------------------------- MSA I/O
def parse_a3m(text):
    """Returns msa [N, L] int (msa_alphabet indices) and deletion counts [N, L]."""
    seqs, cur = [], None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(">"):
            if cur is not None:
                seqs.append(cur)
            cur = ""
        elif line and cur is not None:
            cur += line
    if cur:
        seqs.append(cur)
    msa, dels = [], []
    for s in seqs:
        row, d, n = [], [], 0
        for ch in s:
            if ch.islower():
                n += 1
                continue
            row.append(rc.msa_alphabet.index(ch) if ch in rc.msa_alphabet else rc.unk_restype_index)
            d.append(n)
            n = 0
        msa.append(row)
        dels.append(d)
    return np.array(msa, np.int64), np.array(dels, np.float32)


def load_example(npz_path, msa_dir=None, max_msa_rows=None):
    """max_msa_rows keeps the query plus the first (best-scoring) rows, bounding memory."""
    with np.load(npz_path) as d:
        ex = {k: d[k] for k in ("aatype", "all_atom_positions", "all_atom_mask", "residue_index")}
        ex["resolution"] = float(d["resolution"])
    ex["name"] = os.path.basename(npz_path)[:-4]
    a3m = os.path.join(msa_dir, ex["name"] + ".a3m") if msa_dir else None
    if a3m and os.path.exists(a3m):
        with open(a3m) as f:
            msa, dels = parse_a3m(f.read())
        msa, dels = msa[:max_msa_rows], dels[:max_msa_rows]
    else:  # single-sequence mode
        msa = ex["aatype"][None].copy()
        dels = np.zeros_like(msa, dtype=np.float32)
    # compact storage: indices < 23 and deletion counts clipped to 255 fit in uint8
    ex["msa"] = msa.astype(np.uint8)
    ex["deletion_matrix"] = np.minimum(dels, 255).astype(np.uint8)
    return ex


# --------------------------------------------------------------------------- ground truth
def ground_truth_features(aatype, x37, m37, residue_index):
    """All structure targets, computed on the full chain (before cropping)."""
    aatype, x37, m37 = (torch.as_tensor(v) for v in (aatype, x37, m37))
    residue_index = torch.as_tensor(residue_index)
    x37 = x37.float()
    m37 = m37.float()
    x14, m14 = geometry.atom37_to_atom14(aatype, x37, m37)
    swap = torch.as_tensor(rc.tables["atom14_swap_index"])[aatype]
    alt_x14 = torch.gather(x14, 1, swap[..., None].expand(-1, -1, 3))
    alt_m14 = torch.gather(m14, 1, swap)
    frames, frame_mask, alt_frames = geometry.gt_rigid_groups(aatype, x37, m37)
    sincos, alt_sincos, tmask = geometry.torsion_angles(aatype, x37, m37, residue_index)
    pb, pb_mask = geometry.pseudo_beta(aatype, x37, m37)
    return {
        "all_atom_positions": x37, "all_atom_mask": m37,
        "atom14_gt_positions": x14, "atom14_gt_exists": m14,
        "atom14_alt_gt_positions": alt_x14, "atom14_alt_gt_exists": alt_m14,
        "atom14_atom_exists": torch.as_tensor(rc.tables["restype_atom14_mask"])[aatype],
        "atom14_is_ambiguous": torch.as_tensor(rc.tables["atom14_is_ambiguous"])[aatype],
        "rigidgroups_gt_frames": frames.to_tensor(), "rigidgroups_gt_exists": frame_mask,
        "rigidgroups_alt_gt_frames": alt_frames.to_tensor(),
        "torsion_sincos": sincos, "torsion_alt_sincos": alt_sincos, "torsion_mask": tmask,
        "pseudo_beta": pb, "pseudo_beta_mask": pb_mask,
    }


# --------------------------------------------------------------------------- MSA features
def _deletion_value(d):
    return torch.atan(d / 3.0) * (2.0 / math.pi)


def sample_msa_features(msa, deletions, cfg, gen, train=True):
    """One recycling iteration's MSA sample (supplementary 1.2.7).

    Returns msa_feat [N_clust, L, 49], extra_msa_feat [N_extra, L, 25], bert_mask, true_msa.
    """
    N, L = msa.shape
    order = torch.cat([torch.zeros(1, dtype=torch.long), 1 + torch.randperm(N - 1, generator=gen)]) \
        if train else torch.arange(N)
    n_clust = min(N, cfg.max_msa_clusters)
    clust, extra = order[:n_clust], order[n_clust:n_clust + cfg.max_extra_msa]
    c_msa, c_del = msa[clust], deletions[clust]
    e_msa, e_del = msa[extra], deletions[extra]

    # BERT-style masking of the cluster centres
    true_msa = c_msa.clone()
    bert_mask = torch.zeros(n_clust, L)
    if train and cfg.masked_msa_prob > 0:
        profile = F.one_hot(msa, 22).float().mean(0)  # column frequencies over the full MSA
        probs = torch.cat([torch.full((22,), 0.1 / 20), torch.zeros(1)])
        probs[20:22] = 0  # uniform over the 20 amino acids only
        probs = probs[None, None] + 0.1 * F.pad(profile, (0, 1))[None]
        same = 0.1 * F.one_hot(c_msa, 23).float()
        probs = probs + same
        probs[..., rc.msa_mask_index] += 0.7
        probs = probs / probs.sum(-1, keepdim=True)
        replaced = torch.multinomial(probs.reshape(-1, 23), 1, generator=gen).reshape(n_clust, L)
        bert_mask = (torch.rand(n_clust, L, generator=gen) < cfg.masked_msa_prob).float()
        c_msa = torch.where(bert_mask.bool(), replaced, c_msa)

    # assign each extra sequence to its nearest cluster centre (gaps/mask carry no weight)
    weights = torch.cat([torch.ones(21), torch.zeros(2)])
    c_oh = F.one_hot(c_msa, 23).float()
    if len(extra):
        e_oh = F.one_hot(e_msa, 23).float()
        agreement = torch.einsum("elc,nlc->en", e_oh * weights, c_oh)
        assign = agreement.argmax(1)
        counts = torch.ones(n_clust).index_add_(0, assign, torch.ones(len(extra)))
        prof = c_oh.clone().index_add_(0, assign, e_oh)
        del_mean = _deletion_value(c_del).index_add_(0, assign, _deletion_value(e_del))
    else:
        counts, prof, del_mean = torch.ones(n_clust), c_oh.clone(), _deletion_value(c_del)
    prof = prof / counts[:, None, None]
    del_mean = del_mean / counts[:, None]

    msa_feat = torch.cat([c_oh, (c_del > 0).float()[..., None], _deletion_value(c_del)[..., None],
                          prof, del_mean[..., None]], -1)
    if len(extra) == 0:  # keep the extra-MSA stack well defined in single-sequence mode
        e_msa, e_del = msa[:1], deletions[:1]
    extra_feat = torch.cat([F.one_hot(e_msa, 23).float(), (e_del > 0).float()[..., None],
                            _deletion_value(e_del)[..., None]], -1)
    return msa_feat, extra_feat, bert_mask, true_msa


# --------------------------------------------------------------------------- templates
def template_features(t_aatype, t_x37, t_m37):
    """Template pair [L,L,88] and angle [L,57] features for one template aligned to the query."""
    t_aatype, t_x37, t_m37 = (torch.as_tensor(v) for v in (t_aatype, t_x37, t_m37))
    t_x37, t_m37 = t_x37.float(), t_m37.float()
    L = t_aatype.shape[0]
    pb, pb_m = geometry.pseudo_beta(t_aatype, t_x37, t_m37)
    dist = one_hot_bins(torch.cdist(pb, pb), 3.25, 50.75, 39)
    pb_pair = pb_m[:, None] * pb_m[None, :]
    aa = F.one_hot(t_aatype, 22).float()
    bb = geometry.backbone_frames(t_x37)
    bb_m = t_m37[:, 0] * t_m37[:, 1] * t_m37[:, 2]
    bb_pair = bb_m[:, None] * bb_m[None, :]
    ca = t_x37[:, geometry.CA_IDX]
    local = Rigid(bb.rot[:, None], bb.trans[:, None]).invert_apply(ca[None, :])  # CA_j in frame i
    unit = local / torch.sqrt((local ** 2).sum(-1, keepdim=True) + 1e-8) * bb_pair[..., None]
    pair = torch.cat([dist * pb_pair[..., None], pb_pair[..., None], aa[None].expand(L, -1, -1),
                      aa[:, None].expand(-1, L, -1), unit, bb_pair[..., None]], -1)
    sincos, alt, tmask = geometry.torsion_angles(t_aatype, t_x37, t_m37, torch.arange(L))
    angle = torch.cat([aa, sincos.flatten(-2), alt.flatten(-2), tmask], -1)
    return pair, angle


# --------------------------------------------------------------------------- assembly
CROPPED_KEYS_L = ("aatype", "residue_index")


def make_features(ex, cfg, num_recycles, train=True, seed=None, templates=None):
    """ex: dict from load_example. Returns batched (B=1) tensors ready for the model and loss."""
    gen = torch.Generator()
    gen.manual_seed(seed if seed is not None else int(torch.randint(0, 2 ** 31, (1,))))
    aatype = torch.as_tensor(ex["aatype"])
    L = aatype.shape[0]
    gt = ground_truth_features(ex["aatype"], ex["all_atom_positions"], ex["all_atom_mask"], ex["residue_index"])
    msa = torch.as_tensor(ex["msa"]).long()
    deletions = torch.as_tensor(ex["deletion_matrix"]).float()

    start = 0
    crop = min(L, cfg.crop_size) if train else L
    if crop < L:
        start = int(torch.randint(0, L - crop + 1, (1,), generator=gen))
    sl = slice(start, start + crop)

    f = {"aatype": aatype[sl], "residue_index": torch.as_tensor(ex["residue_index"])[sl]}
    f.update({k: v[sl] for k, v in gt.items()})
    msa, deletions = msa[:, sl], deletions[:, sl]
    keep = (msa != rc.msa_gap_index).any(1)  # drop rows that are all gap inside the crop
    keep[0] = True
    msa, deletions = msa[keep], deletions[keep]

    f["target_feat"] = torch.cat([torch.zeros(crop, 1), F.one_hot(f["aatype"], 21).float()], -1)
    feats = [sample_msa_features(msa, deletions, cfg, gen, train) for _ in range(num_recycles)]
    f["msa_feat"] = torch.stack([x[0] for x in feats])  # [R, S, L, 49]
    f["extra_msa_feat"] = torch.stack([x[1] for x in feats])
    f["bert_mask"], f["true_msa"] = feats[-1][2], feats[-1][3]  # loss uses the final iteration
    f["seq_mask"] = torch.ones(crop)
    f["resolution"] = torch.tensor(ex.get("resolution", 0.0))
    if templates:
        tf = [template_features(t["aatype"][sl], t["all_atom_positions"][sl], t["all_atom_mask"][sl])
              for t in templates[:cfg.max_templates]]
        f["template_pair_feat"] = torch.stack([p for p, _ in tf])
        f["template_angle_feat"] = torch.stack([a for _, a in tf])
        f["template_present"] = torch.tensor(1.0)

    per_recycle = ("msa_feat", "extra_msa_feat")
    return {k: (v.unsqueeze(1) if k in per_recycle else v.unsqueeze(0)) for k, v in f.items()}
