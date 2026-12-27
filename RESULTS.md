# Results

Two things to say up front.

**This does not fold proteins.** Nothing here was trained to convergence. Every run was on a shared
laptop CPU. Memorising a single chain (1JCD, 600 steps) reached lDDT-Cα 0.087 and 21.7 Å RMSD; the
tiny config on single sequences reached 0.067 and 14.4 Å. Those are failures, and they are the
honest state of the model.

**The checks below need no training.** They are necessary for a correct AlphaFold 2, not sufficient:
a bug that leaves the geometry intact, in the MSA featurisation or the loss weighting, would only
show up in a full training run.

## Verification without training

| Check | Result | Scope |
|---|---|---|
| Parameter count, full config with templates | 93.2 M | — |
| Measured ideal geometry vs. DeepMind's table: mean / max distance | 0.003 Å / 0.099 Å | 147 atoms |
| Rigid-group assignment differences vs. that table | 0 | 167 atoms |
| Torsion round trip, backbone atoms: mean error | 0.020 Å | 1,114 chains |
| Torsion round trip, side-chain atoms: mean error | 0.19 Å | 1,114 chains |
| Same round trip with every torsion sign flipped (negative control) | 2.21 Å | 1,114 chains |
| IPA output under a global rigid motion: max relative change | 6×10⁻¹⁵ | 50 motions, float64 |
| FAPE under a global rigid motion: max relative change | 5×10⁻¹⁶ | 50 motions, float64 |

The geometry check is the informative one. Instead of copying AlphaFold's hand-curated table of
ideal atom positions, `scripts/derive_geometry.py` measures it: every residue in 1,114
high-resolution chains, each atom expressed in its rigid group's frame with the group's own torsion
undone, per-coordinate median. An error in a frame convention, a rigid-group assignment or a torsion
sign would show up as a disagreement with DeepMind's table. 97.3% of atoms land within 0.01 Å. The
one clear outlier is proline CD at 0.099 Å, where the next largest is 0.017 Å; the likely cause is
ring puckering (crystal structures mix two puckers and a median lands between them, while the
literature table encodes one), but that is untested.

Reproduce with:

```bash
.venv/bin/python scripts/fetch_pdb.py
.venv/bin/python scripts/derive_geometry.py
.venv/bin/python -m pytest -q        # 9 tests: geometry round trip, IPA/FAPE invariance, forward/backward
```

## Clamped FAPE stalls on elongated chains

FAPE is clamped at d_clamp = 10 Å: past that an atom contributes a constant and no gradient.
AlphaFold leaves the loss unclamped in 10% of training examples.

Overfitting the tiny model to one elongated chain (1JCD, elongation 2.21) for 600 steps drove the
distogram loss to 0.07 nats, so the pair representation held the distances almost exactly, while
backbone FAPE stayed at 1.01 in units of Z = 10 Å, i.e. at the clamp.

To isolate the loss, the structure module alone (8 shared layers, 4 IPA heads, c_s = 128, c_z = 64)
was fit to one chain at a time, Adam at 1e-3, 300 steps: 16 chains of 50–110 residues spaced evenly
by elongation R_g / (2.2 L^0.38) from 0.90 to 2.91, two input regimes (random s, z; or oracle z
holding the true Cα distances in 64 bins), three schedules (clamped, AF2's mixed, unclamped), 3
seeds. 288 runs. All runs are scored the same way: the final layer's unclamped FAPE in Å.

Oracle inputs, averaged over the 16 chains:

| Schedule | Final FAPE (Å) | lDDT-Cα |
|---|---|---|
| Clamped | 22.1 | 0.67 |
| Mixed (AF2: 10% unclamped) | 11.7 | 0.63 |
| Unclamped | 5.5 | 0.73 |

- The clamped − unclamped gap correlates with elongation (Spearman ρ = 0.96) but not with chain
  length (ρ = 0.03).
- On the most compact chain (2BV2, elongation 0.90), clamped training ends at 5.0 Å against 2.4 Å
  unclamped. On the most elongated (1N7S, 2.91), 36.9 Å against 6.3 Å, having started at 39.3 Å.
- Random inputs give the same picture (21.7 / 11.2 / 5.0 Å; ρ = 0.96), so the stall comes from the
  loss, not from missing information: an exact distance map in z does not rescue clamped training.
- The mixed schedule closes 63% of the gap on average, but on elongated chains it is erratic: up to
  13.9 Å of across-seed standard deviation, against at most 5.0 Å for the other two schedules.
- lDDT-Cα, which only scores pairs within 15 Å, barely separates the schedules and even ranks the
  mixed one worst. Clamped training gets local structure right and the global arrangement of
  elongated chains wrong, which a superposition-free local score does not see.

Whether this matters inside full AlphaFold training, where the trunk and the loss co-evolve and
crops come from longer chains, is untested. This is a probe: one structure at a time, fixed inputs,
300 steps, 16 chains.

## Provenance

The code was written by an LLM coding agent in one session, from the prompt "replicate alphafold
from scratch", working from the AlphaFold 2 supplement. The agent's training data plausibly includes
the public AlphaFold and OpenFold code, so this is a reproduction that can be checked cheaply, not a
derivation from the paper alone. DeepMind's constants file was downloaded afterwards, only for the
geometry comparison above.
