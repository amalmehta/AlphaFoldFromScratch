"""Measure ideal residue geometry from high-resolution structures -> alphafold/ideal_geometry.json.

For every residue type and heavy atom, the atom's position is expressed in the frame of its
rigid group *with the group's own torsion undone*, and the per-coordinate median over all
observations is stored. Intra-residue bond lengths (mean, std) are measured the same way.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from alphafold import residue_constants as rc  # noqa: E402
from alphafold.rigid import frame_from_3_points, frame_from_axis, rot_x  # noqa: E402


def local_positions(name, x):
    """x: {atom: [N,3] tensor}. Returns {atom: [N,3]} in the group frame at zero torsion."""
    out = {}
    bb = frame_from_3_points(x["N"], x["CA"], x["C"])
    for a in ("N", "CA", "C", "CB"):
        if a in x:
            out[a] = bb.invert_apply(x[a])
    groups = {3: (x["N"], x["CA"], x["C"], x["O"])}
    for k, ch in enumerate(rc.chi_angles_atoms[name]):
        groups[4 + k] = tuple(x[a] for a in ch)
    for g, (a, b, c, d) in groups.items():
        f = frame_from_axis(c, b, a)
        dl = f.invert_apply(d)
        ang = torch.atan2(dl[:, 2], dl[:, 1])
        undo = rot_x(torch.sin(-ang), torch.cos(-ang))
        for atom in rc.residue_atoms[name]:
            if rc.atom_rigid_group(name, atom) == g:
                out[atom] = torch.einsum("nij,nj->ni", undo, f.invert_apply(x[atom]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.data_dir, "*.npz")))
    obs = {n: [] for n in rc.resnames[:20]}
    for fn in files:
        with np.load(fn) as d:
            aatype, mask, pos = d["aatype"], d["all_atom_mask"], d["all_atom_positions"]
        full = (mask >= rc.tables["restype_atom37_mask"][aatype]).all(-1)
        for i, r in enumerate(aatype):
            if r < 20 and full[i]:
                obs[rc.resnames[r]].append(pos[i])
    positions, bonds = {}, {}
    for name, xs in obs.items():
        xs = torch.tensor(np.stack(xs), dtype=torch.float64)
        x = {a: xs[:, rc.atom_order[a]] for a in rc.residue_atoms[name]}
        loc = local_positions(name, x)
        positions[name] = {a: [rc.atom_rigid_group(name, a)] + [round(float(v), 3) for v in loc[a].median(0).values]
                           for a in rc.residue_atoms[name]}
        # bonds: atom pairs closer than 2.0 A in (almost) every observation
        atoms = rc.residue_atoms[name]
        for i in range(len(atoms)):
            for j in range(i + 1, len(atoms)):
                dist = (x[atoms[i]] - x[atoms[j]]).norm(dim=-1)
                if dist.median() < 2.0:
                    bonds.setdefault(name, []).append(
                        [atoms[i], atoms[j], round(float(dist.mean()), 4), round(float(dist.std()), 4)])
        print(f"{name}: {len(xs)} residues")
    positions["UNK"] = {a: positions["GLY"][a] for a in ("N", "CA", "C", "O")}
    bonds["UNK"] = [b for b in bonds["GLY"]]
    out = os.path.join(os.path.dirname(__file__), "..", "alphafold", "ideal_geometry.json")
    with open(out, "w") as f:
        json.dump({"source": f"median over {len(files)} PDB chains", "positions": positions, "bonds": bonds},
                  f, indent=1)
    print("wrote", os.path.abspath(out))


if __name__ == "__main__":
    main()
