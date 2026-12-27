# AlphaFold 2, from scratch

A PyTorch reimplementation of AlphaFold 2 (Jumper et al., *Nature* 2021), written directly from
the paper's Supplementary Information. No code, weights or constant tables were copied from
DeepMind or OpenFold. Even the ideal side-chain geometry is *measured* from the training PDB
structures (`scripts/derive_geometry.py`), and it reproduces the published literature values
to within ~0.005 Å.

## What's implemented

| Component | Supplementary ref | File |
|---|---|---|
| mmCIF parsing (full SEQRES, unresolved residues masked) | 1.2.1 | `alphafold/mmcif.py` |
| MSA clustering, BERT masking, cluster profiles, extra MSA, cropping | 1.2.6–1.2.8 | `alphafold/data.py` |
| Template pair (88-d) and angle (57-d) features | 1.2.9 | `alphafold/data.py` |
| Input embedder + relative position encoding | Alg. 3–5 | `model/embedders.py` |
| Evoformer: row attention w/ pair bias, column attention, transitions, outer product mean, triangle multiplication (out/in), triangle attention (start/end), shared dropout | Alg. 6–15 | `model/evoformer.py` |
| Template pair stack + pointwise attention | Alg. 16–17 | `model/embedders.py` |
| Extra-MSA stack with global column attention | Alg. 18–19 | `model/evoformer.py` |
| Structure module, **Invariant Point Attention**, quaternion backbone update, angle ResNet, shared weights, rotation stop-gradient | Alg. 20–23 | `model/structure_module.py` |
| Torsions → rigid-group frames → all-atom coordinates | Alg. 24–25 | `alphafold/geometry.py` |
| Symmetric ground-truth renaming | Alg. 26 | `alphafold/loss.py` |
| FAPE (backbone per layer + all-atom), torsion + angle-norm loss | Alg. 27–28 | `alphafold/loss.py` |
| pLDDT head + lDDT-Cα, distogram, masked MSA, experimentally resolved, PAE heads/losses | Alg. 29, 1.9 | `model/alphafold.py`, `loss.py` |
| Structural violation loss (peptide bonds/angles, clashes, intra-residue bounds) | 1.9.11 | `alphafold/loss.py` |
| Recycling (random #iterations, gradients through last only, MSA re-sampled per cycle) | Alg. 2, 30–32 | `model/alphafold.py` |
| Training: Adam, warm-up + step decay, grad clipping, EMA of weights | 1.11 | `train.py` |

Configs (`alphafold/config.py`): `full` (paper sizes: 48 Evoformer blocks, c_m=256, c_z=128,
~93M parameters), `finetune` (adds violation/PAE/resolved losses, crop 384) and `tiny` (0.75M
parameters, 4 blocks) for CPU experiments.

Simplifications vs. the paper: batch size 1 without padding masks; no self-distillation set;
no genetic/template search pipeline (bring your own `.a3m` files and template structures); no
TM-score head fine-tuning schedule or multimer.

## Usage

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python torch "numpy<2" certifi pytest
.venv/bin/python scripts/fetch_pdb.py            # ~1100 non-redundant (30% id) X-ray chains, <=2.0 A
.venv/bin/python scripts/derive_geometry.py      # measure ideal residue geometry
.venv/bin/python -m pytest -q                    # geometry round-trip, IPA/FAPE invariance, forward/backward
.venv/bin/python train.py --overfit 1JCD_1 --steps 800     # sanity check: memorise one protein
.venv/bin/python train.py --config tiny --steps 20000 --out runs/tiny
.venv/bin/python predict.py --checkpoint runs/tiny/checkpoint.pt --entry data/processed/1JCD_1.npz --out pred.pdb
```

MSAs: by default training is single-sequence. `scripts/fetch_msa.py` can fetch MSAs from the
public ColabFold MMseqs2 server (it sends sequences to a third-party service); pass
`--msa_dir data/msas` to `train.py` to use them.

## Training on a RunPod GPU

The `medium` config (12 Evoformer blocks, 6.6M parameters, 192-residue crops, MSAs, bf16)
is sized for one GPU. Any Ampere-or-newer card with 24 GB+ works (RTX 4090, L40S, A100, H100).

1. **Create a pod** at runpod.io: GPU of your choice, template **RunPod PyTorch 2.x**, and a
   volume mounted at `/workspace` (≥ 20 GB) so data and checkpoints survive restarts. Enable SSH
   (add your public key under Settings) or use the web terminal.
2. **Copy the code** (data and MSAs are fetched on the pod). From this folder on your machine:
   ```bash
   tar czf /tmp/alphafold_code.tgz --exclude .venv --exclude data --exclude runs --exclude '*.log' .
   ```
   then either `scp -P <port> /tmp/alphafold_code.tgz root@<pod-ip>:/workspace/` (port/IP from the
   pod's "Connect" panel) or `runpodctl send /tmp/alphafold_code.tgz` and `runpodctl receive <code>`
   on the pod.
3. **On the pod:**
   ```bash
   mkdir -p /workspace/alphafold && cd /workspace/alphafold && tar xzf ../alphafold_code.tgz
   bash scripts/runpod_setup.sh
   tmux attach -t train
   ```
   The script checks the GPU, downloads ~3000 PDB chains, runs the tests, starts fetching MSAs
   (tmux session `msa`; sends sequences to the public ColabFold server, batched 16 per job) and
   starts training (tmux session `train`). Training uses each chain's MSA as soon as it arrives.
   Re-running the script resumes from `runs/medium/checkpoint.pt`; `runs/medium/best.pt` keeps the
   best validation lDDT.
4. **Get results back:** `scp -P <port> root@<pod-ip>:/workspace/alphafold/runs/medium/best.pt .`
   then `python predict.py --checkpoint best.pt --sequence <SEQ> --out pred.pdb` (works on CPU).
   Stop the pod when done; billing runs while it is up.

Options: `CONFIG=full EXTRA_ARGS="--grad_ckpt" bash scripts/runpod_setup.sh` for the paper-size
model (needs an 80 GB card), `EXTRA_ARGS="--accum 4"` for larger effective batches,
`FETCH_MSAS=0` for single-sequence training.

## Results

See `RESULTS.md`.
