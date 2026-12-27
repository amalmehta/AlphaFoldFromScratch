"""All-atom geometry: torsion angles, rigid-group frames and atom coordinates.

Torsion convention (used everywhere): for atoms (A, B, C, D) build the frame with origin C,
x-axis along B->C and A in the xy-plane (y > 0). The torsion is atan2(z, y) of D in that
frame, so rotating the default frame about x by the torsion puts D on the +y half-plane.

Torsions: 0 omega (CA-1, C-1, N, CA), 1 phi (C-1, N, CA, C), 2 psi (N, CA, C, O), 3..6 chi1..4.
"""
import functools

import numpy as np
import torch

from alphafold import residue_constants as rc
from alphafold.rigid import Rigid, frame_from_3_points, frame_from_axis, rot_x

N_IDX, CA_IDX, C_IDX, CB_IDX, O_IDX = (rc.atom_order[a] for a in ("N", "CA", "C", "CB", "O"))


def _np_frame_from_axis(origin, axis_from, ref):
    r = frame_from_axis(torch.tensor(origin, dtype=torch.float64), torch.tensor(axis_from, dtype=torch.float64),
                        torch.tensor(ref, dtype=torch.float64))
    return r.to_tensor().numpy()


@functools.lru_cache(maxsize=None)
def _literature_tables():
    """Default group frames [21,8,4,4] and atom14 positions in their group frame [21,14,3]."""
    geom = rc.load_ideal_geometry()["positions"]
    n = len(rc.resnames)
    default_frames = np.tile(np.eye(4), (n, rc.NUM_GROUPS, 1, 1))
    lit_pos = np.zeros((n, 14, 3))
    for r, name in enumerate(rc.resnames):
        pos = {a: np.array(v[1:]) for a, v in geom[name].items()}
        for i, a in enumerate(rc.restype_name_to_atom14_names[name]):
            if a:
                lit_pos[r, i] = pos[a]
        # phi frame: origin N, x along CA->N, C in the xy-plane (carries no atoms)
        default_frames[r, 2] = _np_frame_from_axis(pos["N"], pos["CA"], pos["C"])
        # psi frame: origin C, x along CA->C, N in the xy-plane
        default_frames[r, 3] = _np_frame_from_axis(pos["C"], pos["CA"], pos["N"])
        chis = rc.chi_angles_atoms[name]
        if chis:  # chi1: origin CB, x along CA->CB, N in the xy-plane (backbone coordinates)
            default_frames[r, 4] = _np_frame_from_axis(pos["CB"], pos["CA"], pos["N"])
        for k in range(1, len(chis)):
            # chi k+1 in chi k coordinates: origin at chi k's D atom, x along C->D, B at (-1,0,0)
            d_atom = chis[k - 1][3]
            default_frames[r, 4 + k] = _np_frame_from_axis(pos[d_atom], np.zeros(3), np.array([-1.0, 0, 0]))
    return (torch.tensor(default_frames, dtype=torch.float32), torch.tensor(lit_pos, dtype=torch.float32))


def _t(name, device):
    return torch.as_tensor(rc.tables[name], device=device)


def batched_gather(x, idx, dim):
    """x [..., N, *rest] gathered along `dim` with idx [..., M] (same leading dims)."""
    rest = x.shape[dim + 1:] if dim != -1 else ()
    idx_exp = idx.reshape(*idx.shape, *([1] * len(rest))).expand(*idx.shape, *rest)
    return torch.gather(x, dim, idx_exp)


# --------------------------------------------------------------------------- atom layouts
def atom37_to_atom14(aatype, x37, m37=None):
    idx = _t("restype_atom14_to_atom37", aatype.device)[aatype]  # [L,14]
    x14 = torch.gather(x37, -2, idx[..., None].expand(*idx.shape, 3))
    exists = _t("restype_atom14_mask", aatype.device)[aatype].to(x37.dtype)
    if m37 is None:
        return x14 * exists[..., None]
    m14 = torch.gather(m37, -1, idx) * exists
    return x14 * m14[..., None], m14


def atom14_to_atom37(aatype, x14):
    idx = _t("restype_atom37_to_atom14", aatype.device)[aatype]  # [L,37]
    x37 = torch.gather(x14, -2, idx[..., None].expand(*idx.shape, 3))
    m37 = _t("restype_atom37_mask", aatype.device)[aatype].to(x14.dtype)
    return x37 * m37[..., None], m37


def pseudo_beta(aatype, x37, m37):
    is_gly = aatype == rc.restype_order["G"]
    pos = torch.where(is_gly[..., None], x37[..., CA_IDX, :], x37[..., CB_IDX, :])
    mask = torch.where(is_gly, m37[..., CA_IDX], m37[..., CB_IDX])
    return pos, mask


# --------------------------------------------------------------------------- torsions
def _torsion(a, b, c, d):
    frame = frame_from_axis(c, b, a)
    loc = frame.invert_apply(d)
    sc = torch.stack([loc[..., 2], loc[..., 1]], -1)  # (sin, cos)
    return sc / torch.sqrt((sc ** 2).sum(-1, keepdim=True) + 1e-8)


def torsion_angles(aatype, x37, m37, residue_index):
    """Ground-truth torsions. Returns sin/cos [L,7,2], alt sin/cos [L,7,2], mask [L,7]."""
    dev = aatype.device
    prev_x = torch.cat([torch.zeros_like(x37[:1]), x37[:-1]], 0)
    prev_m = torch.cat([torch.zeros_like(m37[:1]), m37[:-1]], 0)
    consecutive = torch.cat([torch.zeros(1, device=dev), (residue_index[1:] - residue_index[:-1] == 1).float()])

    quads = [
        (prev_x[:, CA_IDX], prev_x[:, C_IDX], x37[:, N_IDX], x37[:, CA_IDX]),
        (prev_x[:, C_IDX], x37[:, N_IDX], x37[:, CA_IDX], x37[:, C_IDX]),
        (x37[:, N_IDX], x37[:, CA_IDX], x37[:, C_IDX], x37[:, O_IDX]),
    ]
    masks = [
        prev_m[:, CA_IDX] * prev_m[:, C_IDX] * m37[:, N_IDX] * m37[:, CA_IDX] * consecutive,
        prev_m[:, C_IDX] * m37[:, N_IDX] * m37[:, CA_IDX] * m37[:, C_IDX] * consecutive,
        m37[:, N_IDX] * m37[:, CA_IDX] * m37[:, C_IDX] * m37[:, O_IDX],
    ]
    chi_idx = _t("chi_atom_indices", dev)[aatype]  # [L,4,4]
    chi_pos = torch.gather(x37[:, None].expand(-1, 4, -1, -1), 2, chi_idx[..., None].expand(-1, -1, -1, 3))
    chi_m = torch.gather(m37[:, None].expand(-1, 4, -1), 2, chi_idx).prod(-1)
    chi_m = chi_m * _t("chi_angles_mask", dev)[aatype]
    bb = torch.stack([_torsion(*q) for q in quads], 1)
    chi = _torsion(chi_pos[..., 0, :], chi_pos[..., 1, :], chi_pos[..., 2, :], chi_pos[..., 3, :])
    sincos = torch.cat([bb, chi], 1)
    mask = torch.cat([torch.stack(masks, 1), chi_m], 1)
    sincos = sincos * mask[..., None]
    # alternative (pi-shifted) chis for symmetric groups
    flip = torch.cat([torch.zeros(len(aatype), 3, device=dev), _t("chi_pi_periodic", dev)[aatype]], 1)
    alt = sincos * (1 - 2 * flip)[..., None]
    return sincos, alt, mask


# --------------------------------------------------------------------------- frames
def backbone_frames(x37):
    return frame_from_3_points(x37[..., N_IDX, :], x37[..., CA_IDX, :], x37[..., C_IDX, :])


def gt_rigid_groups(aatype, x37, m37):
    """Ground-truth frames for the 8 rigid groups [L,8], their mask, and pi-flipped alternatives."""
    dev = aatype.device
    L = aatype.shape[0]
    bb = backbone_frames(x37)
    bb_mask = m37[:, N_IDX] * m37[:, CA_IDX] * m37[:, C_IDX]
    psi = frame_from_axis(x37[:, C_IDX], x37[:, CA_IDX], x37[:, O_IDX])
    psi_mask = bb_mask * m37[:, O_IDX]
    chi_idx = _t("chi_atom_indices", dev)[aatype]
    chi_pos = torch.gather(x37[:, None].expand(-1, 4, -1, -1), 2, chi_idx[..., None].expand(-1, -1, -1, 3))
    chi_frames = frame_from_axis(chi_pos[..., 2, :], chi_pos[..., 1, :], chi_pos[..., 3, :])  # [L,4]
    chi_m = torch.gather(m37[:, None].expand(-1, 4, -1), 2, chi_idx).prod(-1) * _t("chi_angles_mask", dev)[aatype]

    rots = torch.cat([bb.rot[:, None], bb.rot[:, None], bb.rot[:, None], psi.rot[:, None], chi_frames.rot], 1)
    trans = torch.cat([bb.trans[:, None], bb.trans[:, None], bb.trans[:, None], psi.trans[:, None],
                       chi_frames.trans], 1)
    mask = torch.cat([bb_mask[:, None], torch.zeros(L, 2, device=dev), psi_mask[:, None], chi_m], 1)
    mask = mask * _t("restype_rigidgroup_mask", dev)[aatype]
    # pi-rotated alternatives for symmetric groups
    flip = torch.cat([torch.zeros(L, 4, device=dev), _t("chi_pi_periodic", dev)[aatype]], 1)
    diag = torch.stack([torch.ones_like(flip), 1 - 2 * flip, 1 - 2 * flip], -1)
    alt_rots = rots * diag[..., None, :]  # flips the frame's y and z axes (columns)
    eye_fix = torch.eye(3, device=dev)
    rots = torch.where(mask[..., None, None] > 0, rots, eye_fix)
    alt_rots = torch.where(mask[..., None, None] > 0, alt_rots, eye_fix)
    return Rigid(rots, trans), mask, Rigid(alt_rots, trans)


def torsions_to_frames(bb, sincos, aatype):
    """Supplementary Alg. 24: backbone frames [*,L] + torsions [*,L,7,2] -> group frames [*,L,8]."""
    default_frames, _ = _literature_tables()
    default = Rigid.from_tensor(default_frames.to(sincos.device, sincos.dtype)[aatype])  # [*,L,8]
    s, c = sincos[..., 0], sincos[..., 1]
    s = torch.cat([torch.zeros_like(s[..., :1]), s], -1)  # group 0 has no torsion
    c = torch.cat([torch.ones_like(c[..., :1]), c], -1)
    local = default.compose(Rigid(rot_x(s, c), torch.zeros(*s.shape, 3, device=s.device, dtype=s.dtype)))
    frames = [bb]
    for g in range(1, 5):  # omega, phi, psi, chi1 hang off the backbone
        frames.append(bb.compose(local[..., g]))
    for g in range(5, 8):  # chi2..4 hang off the previous chi
        frames.append(frames[-1].compose(local[..., g]))
    return Rigid.stack(frames, -1)


def frames_to_atom14(frames, aatype):
    """Place literature atom positions with their group frames. frames [*,L,8] -> [*,L,14,3]."""
    _, lit_pos = _literature_tables()
    lit = lit_pos.to(frames.trans.device, frames.trans.dtype)[aatype]  # [*,L,14,3]
    group = _t("restype_atom14_group", aatype.device)[aatype]  # [*,L,14]
    rot = torch.gather(frames.rot, -3, group[..., None, None].expand(*group.shape, 3, 3))
    trans = torch.gather(frames.trans, -2, group[..., None].expand(*group.shape, 3))
    x = Rigid(rot, trans).apply(lit)
    return x * _t("restype_atom14_mask", aatype.device)[aatype][..., None].to(x.dtype)
