# Algebraic Representability as the Limiting Regime of Grokking

Reproduction code for the paper
**"Algebraic Representability as the Limiting Regime of Grokking: An Exactly
Solvable Model with Holomorphic Activations."**

The paper studies a two-layer complex-valued network with a holomorphic monomial
activation `σ(z) = z^k`, trained on modular-arithmetic tasks under a
roots-of-unity encoding. For this architecture the expressible function class is
an exactly characterisable `(k+1)`-dimensional Fourier subspace, so a target is
representable if and only if its Fourier support lies on the line `m + n = k`.
Because this constraint bites at the level of *memorisation*, the network either
fits a task instantly (INST) or cannot fit it at all (FAIL) — the limiting case
of the capacity–grokking picture, with no memorisation-without-generalisation
regime. A learned-embedding ablation shows the obstruction is a property of the
architecture (a rank bound), not of the fixed encoding, with `ab` the sole
irreducible failure.

All experiments generate their own synthetic data; there are no external data
files to download.

## Installation

```bash
python -m pip install -r requirements.txt
```

Requires Python 3.9+ and PyTorch. A GPU is recommended for the full grids but not
required; every script also runs on CPU (more slowly). Complex-valued autograd
requires a recent PyTorch (≥ 2.0).

## Reproducing the paper

| Paper item | Command | Output |
|---|---|---|
| **Fig. 1** phase-diagram staircase, **Table 1** confusion matrix (585 runs), **Table 2** INST rates, plus the **ReLU baseline** behind **Fig. 2 / Fig. 3** | `python src/main_experiment.py` | prints the agreement rate, confusion matrix and per-`k` INST rates; writes `all_results.json`, `exp1_logs.json` |
| **Fig. 1** staircase figure (rendered) | `python src/encoding_ablation.py --mode fixed --out results/` | `results/phase_diagram.png` |
| **Fig. 4** encoding ablation (fixed vs learned embeddings, 3 panels) | `python src/encoding_ablation.py --mode all --out results/` | per-mode JSON + `results/phase_diagram.png` |
| **Fig. 5** train/test loss curves (gapless fit; `ab` at the spectral floor) | `python src/loss_curves.py` | `fig_curves.pdf`, `fig_curves.png` |
| **Table 3** bottleneck sweep (FAIL → MEM → GROK vs bottleneck width `d`) | `python src/bottleneck_sweep.py` | prints the gap-vs-`d` table; writes `bottleneck_logs.json` |
| SVD rank-barrier prediction (no training) | `python src/encoding_ablation.py --mode theory` | prints `rank(T) ≤ k+1` per task/`k` |

Default settings match the paper (`p = 97`, degrees `k ∈ {2,…,6}`, 3 seeds, 40%
training fraction, AdamW at lr `1e-3`, weight decay `1e-2`). The learned-embedding
runs need many optimisation steps to acquire a compatible representation; use a
larger `--steps` (e.g. `20000`–`40000`) for the full learned grids, as in the
paper.

The original exploratory notebook is included at
`notebooks/grokking_experiments.ipynb` for reference; the scripts in `src/`
supersede it and are the recommended entry point.

## Repository layout

```
src/
  main_experiment.py     # holomorphic 585-run grid + ReLU baseline (Fig 1-3, Tab 1-2)
  bottleneck_sweep.py    # bottleneck width sweep (Table 3)
  encoding_ablation.py   # fixed vs learned embeddings; SVD rank barrier (Fig 4)
  loss_curves.py         # fine-resolution train/test loss curves (Fig 5)
notebooks/
  grokking_experiments.ipynb   # original exploratory notebook
```

## Citation

If you use this code, please cite the paper. A BibTeX entry will be added on
publication.

## License

Released under the MIT License (see `LICENSE`).
