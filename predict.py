"""Predict a structure with a trained checkpoint.

  python predict.py --checkpoint runs/tiny/checkpoint.pt --sequence MQIFVKTLTG... --out pred.pdb
  python predict.py --checkpoint runs/tiny/checkpoint.pt --entry data/processed/1UBQ_1.npz   # also scores it
"""
import argparse

import numpy as np
import torch

from alphafold import geometry
from alphafold import residue_constants as rc
from alphafold.config import Config
from alphafold.data import load_example, make_features, parse_a3m
from alphafold.metrics import evaluate_structure, plddt_from_logits
from alphafold.mmcif import to_pdb
from alphafold.model.alphafold import AlphaFold


def example_from_sequence(seq, a3m=None):
    aatype = np.array([rc.restype_order.get(c, rc.unk_restype_index) for c in seq], np.int64)
    L = len(seq)
    ex = {"aatype": aatype, "residue_index": np.arange(L), "resolution": 0.0, "name": "query",
          "all_atom_positions": np.zeros((L, 37, 3), np.float32), "all_atom_mask": np.zeros((L, 37), np.float32)}
    if a3m:
        with open(a3m) as f:
            ex["msa"], ex["deletion_matrix"] = parse_a3m(f.read())
    else:
        ex["msa"], ex["deletion_matrix"] = aatype[None], np.zeros((1, L), np.float32)
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--sequence")
    ap.add_argument("--a3m")
    ap.add_argument("--entry", help="processed .npz: predict its sequence and score against its structure")
    ap.add_argument("--msa_dir")
    ap.add_argument("--recycles", type=int, default=None)
    ap.add_argument("--out", default="prediction.pdb")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.checkpoint, map_location=device)
    cfg = Config.wrap(ck["config"])
    model = AlphaFold(cfg.model).to(device)
    model.load_state_dict(ck["ema"])
    model.eval()

    ex = load_example(args.entry, args.msa_dir) if args.entry else example_from_sequence(args.sequence, args.a3m)
    n_iter = (args.recycles if args.recycles is not None else cfg.data.max_recycling_iters) + 1
    b = make_features(ex, cfg.data, n_iter, train=False, seed=0)
    b = {k: v.to(device) for k, v in b.items()}
    with torch.no_grad():
        out = model(b)
    plddt = plddt_from_logits(out["plddt_logits"][0]).cpu()
    x37, m37 = (t.cpu() for t in geometry.atom14_to_atom37(b["aatype"][0], out["atom14"][0]))
    with open(args.out, "w") as f:
        f.write(to_pdb(b["aatype"][0].cpu().numpy(), x37.numpy(), m37.numpy(), b_factors=plddt.numpy()))
    print(f"wrote {args.out}  (L={len(plddt)}, mean pLDDT {plddt.mean():.1f})")
    if args.entry:
        print("  ".join(f"{k} {v:.3f}" for k, v in evaluate_structure(out, b).items()))


if __name__ == "__main__":
    main()
