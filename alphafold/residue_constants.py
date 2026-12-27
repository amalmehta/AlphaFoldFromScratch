"""Chemistry constants: residue/atom vocabularies, chi-angle definitions, rigid groups.

Ideal side-chain geometry (atom positions inside each rigid group) is *not* hand-typed:
it is measured from high-resolution PDB structures by scripts/derive_geometry.py and
stored in ideal_geometry.json next to this file.
"""
import json
import os

import numpy as np

restypes = list("ARNDCQEGHILKMFPSTWYV")
restype_order = {r: i for i, r in enumerate(restypes)}
restype_num = 20  # index 20 = unknown ("X")
unk_restype_index = 20

restype_1to3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU",
    "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE",
    "P": "PRO", "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}
restype_3to1 = {v: k for k, v in restype_1to3.items()}
resnames = [restype_1to3[r] for r in restypes] + ["UNK"]
# common modified residues mapped to their parent
modified_residues = {"MSE": "MET", "SEP": "SER", "TPO": "THR", "PTR": "TYR", "CSO": "CYS",
                     "HYP": "PRO", "MLY": "LYS", "KCX": "LYS", "CME": "CYS", "LLP": "LYS"}

# MSA alphabet: 20 aa, X, gap. The model adds a 23rd "mask" token.
msa_alphabet = "ARNDCQEGHILKMFPSTWYVX-"
msa_gap_index = 21
msa_mask_index = 22
msa_num_classes = 23

atom_types = [
    "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG", "CD", "CD1", "CD2",
    "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1", "CE2", "CE3", "NE", "NE1", "NE2", "OE1",
    "OE2", "CH2", "NH1", "NH2", "OH", "CZ", "CZ2", "CZ3", "NZ", "OXT",
]
atom_order = {a: i for i, a in enumerate(atom_types)}
atom_type_num = 37

# Compact per-residue atom layout (max 14 heavy atoms per residue).
residue_atoms = {
    "ALA": ["N", "CA", "C", "O", "CB"],
    "ARG": ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    "ASN": ["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"],
    "ASP": ["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"],
    "CYS": ["N", "CA", "C", "O", "CB", "SG"],
    "GLN": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"],
    "GLU": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"],
    "GLY": ["N", "CA", "C", "O"],
    "HIS": ["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"],
    "ILE": ["N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"],
    "LEU": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"],
    "LYS": ["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"],
    "MET": ["N", "CA", "C", "O", "CB", "CG", "SD", "CE"],
    "PHE": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "PRO": ["N", "CA", "C", "O", "CB", "CG", "CD"],
    "SER": ["N", "CA", "C", "O", "CB", "OG"],
    "THR": ["N", "CA", "C", "O", "CB", "OG1", "CG2"],
    "TRP": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "TYR": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
    "VAL": ["N", "CA", "C", "O", "CB", "CG1", "CG2"],
    "UNK": ["N", "CA", "C", "O"],
}
restype_name_to_atom14_names = {k: v + [""] * (14 - len(v)) for k, v in residue_atoms.items()}

# Chi angles: four atoms (A, B, C, D) each. The torsion rotates about the B->C axis.
chi_angles_atoms = {
    "ALA": [], "GLY": [], "UNK": [],
    "ARG": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"], ["CB", "CG", "CD", "NE"], ["CG", "CD", "NE", "CZ"]],
    "ASN": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "OD1"]],
    "ASP": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "OD1"]],
    "CYS": [["N", "CA", "CB", "SG"]],
    "GLN": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"], ["CB", "CG", "CD", "OE1"]],
    "GLU": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"], ["CB", "CG", "CD", "OE1"]],
    "HIS": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "ND1"]],
    "ILE": [["N", "CA", "CB", "CG1"], ["CA", "CB", "CG1", "CD1"]],
    "LEU": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "LYS": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"], ["CB", "CG", "CD", "CE"], ["CG", "CD", "CE", "NZ"]],
    "MET": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "SD"], ["CB", "CG", "SD", "CE"]],
    "PHE": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "PRO": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"]],
    "SER": [["N", "CA", "CB", "OG"]],
    "THR": [["N", "CA", "CB", "OG1"]],
    "TRP": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "TYR": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "VAL": [["N", "CA", "CB", "CG1"]],
}
# chi angles whose rigid group is symmetric under a 180 degree flip
chi_pi_periodic = {"ASP": [0, 1, 0, 0], "GLU": [0, 0, 1, 0], "PHE": [0, 1, 0, 0], "TYR": [0, 1, 0, 0]}
# atoms that swap names under that flip
residue_atom_renaming_swaps = {
    "ASP": {"OD1": "OD2"}, "GLU": {"OE1": "OE2"},
    "PHE": {"CD1": "CD2", "CE1": "CE2"}, "TYR": {"CD1": "CD2", "CE1": "CE2"},
}

# Rigid groups: 0 backbone, 1 pre-omega, 2 phi, 3 psi, 4..7 chi1..chi4.
# The 7 torsions (omega, phi, psi, chi1..4) drive groups 1..7.
NUM_GROUPS = 8
NUM_TORSIONS = 7


# Bonded parent of each side-chain atom that is not itself a chi "D" atom.
_side_chain_parent = {
    "ARG": {"NH1": "CZ", "NH2": "CZ"},
    "ASN": {"ND2": "CG"},
    "ASP": {"OD2": "CG"},
    "GLN": {"NE2": "CD"},
    "GLU": {"OE2": "CD"},
    "HIS": {"CD2": "CG", "CE1": "ND1", "NE2": "CD2"},
    "ILE": {"CG2": "CB"},
    "LEU": {"CD2": "CG"},
    "PHE": {"CD2": "CG", "CE1": "CD1", "CE2": "CD2", "CZ": "CE1"},
    "THR": {"CG2": "CB"},
    "TRP": {"CD2": "CG", "NE1": "CD1", "CE2": "CD2", "CE3": "CD2", "CZ2": "CE2", "CZ3": "CE3", "CH2": "CZ2"},
    "TYR": {"CD2": "CG", "CE1": "CD1", "CE2": "CD2", "CZ": "CE1", "OH": "CZ"},
    "VAL": {"CG2": "CB"},
    "PRO": {}, "LYS": {}, "MET": {}, "SER": {}, "CYS": {},
}


def _group_of(resname, atom):
    """Rigid group assignment (simple, explicit rule).

    backbone: N CA C CB; psi: O; chi k: the chi-k 'D' atom plus every atom whose
    bonded parent is the chi-k 'C' atom or which hangs off another chi-k atom
    without defining a later chi.
    """
    if atom in ("N", "CA", "C", "CB"):
        return 0
    if atom == "O":
        return 3
    chis = chi_angles_atoms[resname]
    for k, ch in enumerate(chis):
        if atom == ch[3]:
            return 4 + k
    parent = _side_chain_parent[resname][atom]
    for k, ch in enumerate(chis):
        if parent == ch[2]:
            return 4 + k
    return _group_of(resname, parent)


atom_rigid_group = _group_of

# van der Waals radii (Angstrom), for clash detection
van_der_waals_radius = {"C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8}

# Peptide-bond geometry (Engh & Huber): mean, stddev
between_res_bond_length_c_n = (1.329, 0.014)
between_res_bond_length_c_n_pro = (1.341, 0.016)
between_res_cos_angles_ca_c_n = (-0.4473, 0.0311)
between_res_cos_angles_c_n_ca = (-0.5203, 0.0353)

_GEOMETRY_FILE = os.path.join(os.path.dirname(__file__), "ideal_geometry.json")


def load_ideal_geometry():
    if not os.path.exists(_GEOMETRY_FILE):
        raise FileNotFoundError(
            f"{_GEOMETRY_FILE} missing; run `python scripts/derive_geometry.py` first.")
    with open(_GEOMETRY_FILE) as f:
        return json.load(f)


def _build_tables():
    """Index tables in residue-type order (20 aa + UNK)."""
    t = {}
    n = len(resnames)
    t["restype_atom14_to_atom37"] = np.zeros((n, 14), np.int64)
    t["restype_atom37_to_atom14"] = np.zeros((n, 37), np.int64)
    t["restype_atom14_mask"] = np.zeros((n, 14), np.float32)
    t["restype_atom37_mask"] = np.zeros((n, 37), np.float32)
    t["restype_atom14_group"] = np.zeros((n, 14), np.int64)
    t["chi_angles_mask"] = np.zeros((n, 4), np.float32)
    t["chi_pi_periodic"] = np.zeros((n, 4), np.float32)
    t["chi_atom_indices"] = np.zeros((n, 4, 4), np.int64)  # atom37 indices
    t["atom14_is_ambiguous"] = np.zeros((n, 14), np.float32)
    t["atom14_swap_index"] = np.tile(np.arange(14), (n, 1))  # renaming permutation
    t["atom14_element"] = np.zeros((n, 14), np.int64)  # 0 C,1 N,2 O,3 S
    for r, name in enumerate(resnames):
        names = restype_name_to_atom14_names[name]
        for i, a in enumerate(names):
            if not a:
                continue
            t["restype_atom14_to_atom37"][r, i] = atom_order[a]
            t["restype_atom37_to_atom14"][r, atom_order[a]] = i
            t["restype_atom14_mask"][r, i] = 1
            t["restype_atom37_mask"][r, atom_order[a]] = 1
            t["restype_atom14_group"][r, i] = _group_of(name, a)
            t["atom14_element"][r, i] = "CNOS".index(a[0])
        for k, ch in enumerate(chi_angles_atoms[name]):
            t["chi_angles_mask"][r, k] = 1
            t["chi_atom_indices"][r, k] = [atom_order[a] for a in ch]
        t["chi_pi_periodic"][r] = chi_pi_periodic.get(name, [0, 0, 0, 0])
        for a, b in residue_atom_renaming_swaps.get(name, {}).items():
            i, j = names.index(a), names.index(b)
            t["atom14_swap_index"][r, i], t["atom14_swap_index"][r, j] = j, i
            t["atom14_is_ambiguous"][r, i] = t["atom14_is_ambiguous"][r, j] = 1
    # rigid group existence: backbone & psi always, chis per residue (omega/phi frames carry no atoms)
    t["restype_rigidgroup_mask"] = np.zeros((n, NUM_GROUPS), np.float32)
    t["restype_rigidgroup_mask"][:, 0] = 1
    t["restype_rigidgroup_mask"][:, 3] = 1
    t["restype_rigidgroup_mask"][:, 4:] = t["chi_angles_mask"]
    return t


tables = _build_tables()
