import glob
import os

import numpy as np
import pytest
import torch

from alphafold import geometry
from alphafold.config import model_config
from alphafold.data import load_example, make_features, parse_a3m
from alphafold.loss import alphafold_loss, fape, rename_symmetric_atoms, violation_loss
from alphafold.model.alphafold import AlphaFold
from alphafold.model.structure_module import InvariantPointAttention
from alphafold.rigid import Rigid, random_rotation

ROOT = os.path.join(os.path.dirname(__file__), "..")
FILES = sorted(glob.glob(os.path.join(ROOT, "data", "processed", "*.npz")))
pytestmark = pytest.mark.skipif(not FILES, reason="run scripts/fetch_pdb.py first")


def _example(i=0):
    return load_example(FILES[i])


def _gt(ex):
    from alphafold.data import ground_truth_features
    return ground_truth_features(ex["aatype"], ex["all_atom_positions"], ex["all_atom_mask"], ex["residue_index"])


def test_torsions_roundtrip_reconstruct_atoms():
    """true backbone frames + true torsions -> idealised atoms should match the crystal structure."""
    errs = []
    for i in range(10):
        ex = _example(i)
        gt = _gt(ex)
        aatype = torch.as_tensor(ex["aatype"])
        bb = Rigid.from_tensor(gt["rigidgroups_gt_frames"][:, 0])
        frames = geometry.torsions_to_frames(bb, gt["torsion_sincos"], aatype)
        x14 = geometry.frames_to_atom14(frames, aatype)
        # only residues whose torsions are all defined
        ok = gt["atom14_gt_exists"].sum(-1) == gt["atom14_atom_exists"].sum(-1)
        m = gt["atom14_gt_exists"][ok]
        d = ((x14[ok] - gt["atom14_gt_positions"][ok]) ** 2).sum(-1).sqrt()
        errs.append((d * m).sum() / m.sum())
    assert torch.stack(errs).mean() < 0.25, errs  # idealised geometry vs. real: sub-0.25 A


def test_gt_frames_match_reconstructed_frames():
    ex = _example(1)
    gt = _gt(ex)
    aatype = torch.as_tensor(ex["aatype"])
    bb = Rigid.from_tensor(gt["rigidgroups_gt_frames"][:, 0])
    frames = geometry.torsions_to_frames(bb, gt["torsion_sincos"], aatype)
    mask = gt["rigidgroups_gt_exists"]
    true = Rigid.from_tensor(gt["rigidgroups_gt_frames"])
    # frame origins should coincide up to idealisation error
    d = ((frames.trans - true.trans) ** 2).sum(-1).sqrt()
    assert (d * mask).sum() / mask.sum() < 0.1


def test_ipa_invariance():
    torch.manual_seed(0)
    ipa = InvariantPointAttention(32, 8, 16, 4, 4, 8)
    for p in ipa.parameters():
        torch.nn.init.normal_(p, std=0.2)
    s, z = torch.randn(1, 10, 32), torch.randn(1, 10, 10, 8)
    T = Rigid(random_rotation(1, 10), torch.randn(1, 10, 3))
    G = Rigid(random_rotation(1, 1), torch.randn(1, 1, 3) * 5)
    out1 = ipa(s, z, T)
    out2 = ipa(s, z, G.compose(T))
    assert torch.allclose(out1, out2, atol=1e-4)


def test_fape_invariance_and_zero():
    torch.manual_seed(0)
    T = Rigid(random_rotation(20), torch.randn(20, 3) * 10)
    x = torch.randn(30, 3) * 10
    m_f, m_x = torch.ones(20), torch.ones(30)
    G = Rigid(random_rotation(), torch.randn(3) * 10)
    assert fape(T, T, m_f, x, x, m_x) < 0.002
    moved = Rigid(G.rot @ T.rot, G.apply(T.trans))
    x_noisy = x + torch.randn_like(x)
    a = fape(T, T, m_f, x_noisy, x, m_x)
    b = fape(moved, T, m_f, G.apply(x_noisy), x, m_x)
    assert torch.allclose(a, b, atol=1e-4)


def test_symmetric_renaming_prefers_matching_naming():
    ex = _example(2)
    cfg = model_config("tiny")
    b = make_features(ex, cfg.data, 1, train=False)
    pred = b["atom14_alt_gt_positions"].clone()  # prediction uses the swapped naming
    renamed = rename_symmetric_atoms(pred, b)
    m = renamed["atom14_gt_exists"]
    assert torch.allclose(renamed["atom14_gt_positions"] * m[..., None], pred * m[..., None], atol=1e-5)


def test_violations_low_on_crystal_structure():
    ex = _example(3)
    b = make_features(ex, model_config("tiny").data, 1, train=False)
    loss, metrics = violation_loss(b["atom14_gt_positions"], b, b["atom14_gt_exists"])
    assert loss.item() < 0.05, metrics


def test_a3m_parsing():
    msa, dels = parse_a3m(">q\nACD-E\n>h\nAaCDkk-E\n")
    assert msa.shape == (2, 5)
    assert dels[1].tolist() == [0, 1, 0, 2, 0]


@pytest.mark.parametrize("templates", [False, True])
def test_model_forward_backward(templates):
    torch.manual_seed(0)
    cfg = model_config("tiny", data={"crop_size": 24})
    cfg.model.template.enabled = templates
    model = AlphaFold(cfg.model)
    ex = _example(0)
    tmpl = [dict(aatype=ex["aatype"], all_atom_positions=ex["all_atom_positions"],
                 all_atom_mask=ex["all_atom_mask"])] if templates else None
    b = make_features(ex, cfg.data, num_recycles=2, train=True, seed=0, templates=tmpl)
    out = model(b)
    assert out["atom14"].shape == (1, 24, 14, 3)
    loss, metrics = alphafold_loss(out, b, cfg.loss, cfg.model)
    assert torch.isfinite(loss), metrics
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
