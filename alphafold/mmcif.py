"""Minimal mmCIF reader: the full SEQRES sequence of one protein chain plus its atom37 coordinates.

Unresolved residues are kept in the sequence with an all-zero atom mask, as in AlphaFold.
"""
import re

import numpy as np

from alphafold import residue_constants as rc

_TOKEN = re.compile(r"'(?:[^']|'(?=\S))*'|\"[^\"]*\"|\S+")


def _tokenize(text):
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(";"):  # multi-line text field
            buf = [line[1:]]
            i += 1
            while i < len(lines) and not lines[i].startswith(";"):
                buf.append(lines[i])
                i += 1
            yield "\n".join(buf).strip()
        elif not line.startswith("#"):
            for t in _TOKEN.findall(line):
                yield t[1:-1] if t[0] in "'\"" and len(t) > 1 else t
        i += 1


def parse_cif(text):
    """Return {category: {field: [values]}} (key-value pairs become one-element lists)."""
    data = {}
    toks = list(_tokenize(text))
    i = 0
    while i < len(toks):
        t = toks[i]
        if t == "loop_":
            i += 1
            fields = []
            while i < len(toks) and toks[i].startswith("_"):
                fields.append(toks[i])
                i += 1
            vals = []
            while i < len(toks) and not toks[i].startswith("_") and toks[i] != "loop_" \
                    and not toks[i].startswith("data_"):
                vals.append(toks[i])
                i += 1
            n = len(fields)
            for j, f in enumerate(fields):
                cat, key = f[1:].split(".", 1)
                data.setdefault(cat, {})[key] = vals[j::n]
        elif t.startswith("_") and "." in t:
            cat, key = t[1:].split(".", 1)
            data.setdefault(cat, {})[key] = [toks[i + 1]] if i + 1 < len(toks) else [""]
            i += 2
        else:
            i += 1
    return data


def _resolution(d):
    for cat, key in (("refine", "ls_d_res_high"), ("reflns", "d_resolution_high"),
                     ("em_3d_reconstruction", "resolution")):
        try:
            return float(d[cat][key][0])
        except (KeyError, ValueError, IndexError):
            continue
    return 0.0


def protein_chain_from_cif(text, chain=None):
    """Parse one protein chain (label_asym_id; default: first protein chain).

    Returns dict: sequence (str), aatype [L], all_atom_positions [L,37,3],
    all_atom_mask [L,37], residue_index [L], resolution (float), chain (str).
    """
    d = parse_cif(text)
    poly_types = dict(zip(d["entity_poly"]["entity_id"], d["entity_poly"]["type"]))
    site = d["atom_site"]
    asym_entity = {}
    for a, e in zip(site["label_asym_id"], site["label_entity_id"]):
        asym_entity.setdefault(a, e)
    protein_chains = [a for a, e in asym_entity.items() if "polypeptide(L)" in poly_types.get(e, "")]
    if chain is None:
        chain = protein_chains[0]
    entity = asym_entity[chain]

    eps = d["entity_poly_seq"]
    seq3 = {}
    for e, num, mon in zip(eps["entity_id"], eps["num"], eps["mon_id"]):
        if e == entity and int(num) not in seq3:  # first choice under microheterogeneity
            seq3[int(num)] = mon
    nums = sorted(seq3)
    pos = {n: i for i, n in enumerate(nums)}
    L = len(nums)
    seq = ""
    for n in nums:
        name = rc.modified_residues.get(seq3[n], seq3[n])
        seq += rc.restype_3to1.get(name, "X")

    xyz = np.zeros((L, 37, 3), np.float32)
    mask = np.zeros((L, 37), np.float32)
    model = site.get("pdbx_PDB_model_num", ["1"] * len(site["label_atom_id"]))
    first_model = model[0]
    altloc_chosen = {}
    for k in range(len(site["label_atom_id"])):
        if site["label_asym_id"][k] != chain or model[k] != first_model:
            continue
        sid = site["label_seq_id"][k]
        if sid in (".", "?"):
            continue
        i = pos.get(int(sid))
        if i is None:
            continue
        resname = site["label_comp_id"][k]
        if rc.modified_residues.get(resname, resname) != rc.restype_1to3.get(seq[i], "UNK"):
            continue  # alternative residue at a microheterogeneity site
        alt = site["label_alt_id"][k]
        if alt not in (".", "?"):
            if altloc_chosen.setdefault(i, alt) != alt:
                continue
        atom = site["label_atom_id"][k]
        if resname == "MSE" and atom == "SE":
            atom = "SD"
        if atom not in rc.atom_order:
            continue
        j = rc.atom_order[atom]
        xyz[i, j] = [float(site["Cartn_x"][k]), float(site["Cartn_y"][k]), float(site["Cartn_z"][k])]
        mask[i, j] = 1.0

    aatype = np.array([rc.restype_order.get(c, rc.unk_restype_index) for c in seq], np.int64)
    mask *= rc.tables["restype_atom37_mask"][aatype]  # drop atoms the residue type cannot have
    return {
        "sequence": seq, "aatype": aatype, "all_atom_positions": xyz, "all_atom_mask": mask,
        "residue_index": np.arange(L, dtype=np.int64), "resolution": _resolution(d), "chain": chain,
    }


def to_pdb(aatype, atom37_positions, atom37_mask, b_factors=None, chain="A"):
    """Write a PDB string. b_factors: per-residue values (e.g. pLDDT)."""
    lines = []
    n = 1
    for i, r in enumerate(aatype):
        resname = rc.resnames[r]
        for j, atom in enumerate(rc.atom_types):
            if atom37_mask[i, j] < 0.5:
                continue
            x, y, z = atom37_positions[i, j]
            b = 0.0 if b_factors is None else float(b_factors[i])
            name = atom if len(atom) == 4 else " " + atom
            lines.append(f"ATOM  {n:5d} {name:<4s} {resname:3s} {chain}{i + 1:4d}    "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{b:6.2f}          {atom[0]:>2s}")
            n += 1
    lines += ["TER", "END"]
    return "\n".join(lines) + "\n"
