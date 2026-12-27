"""Build a non-redundant training set of single-chain X-ray structures from the PDB.

Queries RCSB for protein entities (<= --max_res Angstrom, length range), clustered at
30% sequence identity (one representative per cluster), downloads mmCIF files and
stores each chain as data/processed/<ID>.npz.
"""
import argparse
import gzip
import json
import os
import random
import sys
import ssl
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from alphafold.mmcif import protein_chain_from_cif  # noqa: E402

try:  # some Python builds ship without a CA bundle
    import certifi
    urllib.request.install_opener(urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=certifi.where()))))
except ImportError:
    pass

SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"


def search(n, min_len, max_len, max_res):
    def term(attr, op, value):
        return {"type": "terminal", "service": "text",
                "parameters": {"attribute": attr, "operator": op, "value": value}}
    q = {
        "query": {"type": "group", "logical_operator": "and", "nodes": [
            term("rcsb_entry_info.resolution_combined", "less_or_equal", max_res),
            term("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
            term("rcsb_entry_info.polymer_entity_count_nucleic_acid", "equals", 0),
            term("entity_poly.rcsb_entity_polymer_type", "exact_match", "Protein"),
            term("entity_poly.rcsb_sample_sequence_length", "range",
                 {"from": min_len, "to": max_len, "include_lower": True, "include_upper": True}),
        ]},
        "return_type": "polymer_entity",
        "request_options": {
            "group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": 30,
                         "ranking_criteria_type": {"sort_by": "rcsb_entry_info.resolution_combined",
                                                   "direction": "asc"}},
            "group_by_return_type": "representatives",
            "paginate": {"start": 0, "rows": n},
        },
    }
    req = urllib.request.Request(SEARCH, json.dumps(q).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return [x["identifier"] for x in json.load(r)["result_set"]]


def fetch(entity_id, out_dir, raw_dir):
    pdb_id, entity = entity_id.split("_")
    out = os.path.join(out_dir, f"{entity_id}.npz")
    if os.path.exists(out):
        return entity_id, "cached"
    raw = os.path.join(raw_dir, f"{pdb_id}.cif.gz")
    try:
        if not os.path.exists(raw):
            urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pdb_id}.cif.gz", raw)
        with gzip.open(raw, "rt") as f:
            text = f.read()
        from alphafold.mmcif import parse_cif
        d = parse_cif(text)
        site = d["atom_site"]
        chain = next(a for a, e in zip(site["label_asym_id"], site["label_entity_id"]) if e == entity)
        p = protein_chain_from_cif(text, chain)
        ca = p["all_atom_mask"][:, 1]
        if ca.mean() < 0.8 or (p["aatype"] == 20).mean() > 0.1:
            return entity_id, "skipped (unresolved or non-standard)"
        np.savez_compressed(out, aatype=p["aatype"], all_atom_positions=p["all_atom_positions"],
                            all_atom_mask=p["all_atom_mask"], residue_index=p["residue_index"],
                            resolution=p["resolution"], sequence=p["sequence"])
        return entity_id, "ok"
    except Exception as e:  # noqa: BLE001
        return entity_id, f"error {e!r}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--min_len", type=int, default=40)
    ap.add_argument("--max_len", type=int, default=200)
    ap.add_argument("--max_res", type=float, default=2.0)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--val_frac", type=float, default=0.05)
    args = ap.parse_args()
    out_dir, raw_dir = os.path.join(args.data_dir, "processed"), os.path.join(args.data_dir, "raw")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)
    ids = search(args.n, args.min_len, args.max_len, args.max_res)
    print(f"{len(ids)} cluster representatives")
    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(lambda i: fetch(i, out_dir, raw_dir), ids))
    ok = sorted(i for i, s in results if s in ("ok", "cached"))
    for i, s in results:
        if s not in ("ok", "cached"):
            print(i, s)
    random.Random(0).shuffle(ok)
    n_val = max(1, int(len(ok) * args.val_frac))
    split = {"val": sorted(ok[:n_val]), "train": sorted(ok[n_val:])}
    with open(os.path.join(args.data_dir, "split.json"), "w") as f:
        json.dump(split, f, indent=1)
    print(f"train {len(split['train'])}  val {len(split['val'])}")


if __name__ == "__main__":
    main()
