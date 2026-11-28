# gaspocket-sbp

**Forward modelling, inversion and identifiability analysis of sub-bottom profiler data over free gas in marine sediments.**

This repository contains the code, synthetic data and reproduction scripts of the article

> Elmorabie, K.M. Quantifying free gas in marine sediments from sub-bottom profiler data: an open-source forward-modelling, inversion and identifiability framework. *Computers & Geosciences* (submitted).

It answers a practical question: given sub-bottom profiler records over a gas-charged sediment pocket, which gas properties (gas fraction, bubble radius, layer thickness, frame shear modulus and viscosity, pocket radius) can actually be determined, and how precisely?

## What the code does

| Component | Method | Module |
|---|---|---|
| Bubbly sediment | Commander–Prosperetti effective medium with resonance, thermal, viscous and radiation damping and the shear modulus of the sediment frame; lognormal size distributions | `gaspocket/reflectivity.py` |
| Layered seabed | Plane-wave reflection recursion, Sommerfeld integral, Fourier synthesis | `gaspocket/reflectivity.py`, `gaspocket/edges.py` |
| Finite gas pocket | Kirchhoff integral over a disc with layered ray Green's functions; analytic arc-length reduction | `gaspocket/edges.py` |
| Internal multiples | Generalised rays (up to 7 reflections) with pocket masks at every bounce point | `gaspocket/multiples.py` |
| Parametric source | Product directivity of the primaries; angular-spectrum (near-field exact) transmit beam | `gaspocket/multiples.py` |
| Inversion | Separate one-dimensional normal-incidence ray model (no inverse crime); three-stage search for the multimodal thickness; trust-region least squares | `gaspocket/invmodel.py`, `gaspocket/invert.py` |
| Uncertainty | Exact Cramér–Rao bound including the bin correlation caused by time windowing; sandwich covariance; Gaussian priors; Fisher eigen-analysis; Monte Carlo | `gaspocket/invert.py`, `scripts/` |

Every component is verified against an independent solution (propagator matrix, Wood's limit, Minnaert resonance, image source, closed-form disc integral, infinite-pocket limit, exact beam-weighted wavenumber integral); see `scripts/checks*.py` and `tests/`.

## Installation

Requirements: Python ≥ 3.10, NumPy ≥ 2.0, SciPy ≥ 1.11, Matplotlib ≥ 3.7. No compiled extensions.

```bash
git clone https://github.com/<account>/gaspocket-sbp.git
cd gaspocket-sbp
python -m pip install -r requirements.txt      # or: conda env create -f environment.yml
python -m pip install -e .                       # optional; scripts also run without installing
```

Tested with Python 3.14, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11 on Windows 11; the code is pure Python and platform independent.

## Quick start

```bash
python tests/test_kernels.py                    # fast verification tests (about 1 min); pytest also works
python examples/01_bubbly_medium.py             # sound speed and attenuation of gassy sediment
python examples/02_layered_echo.py              # echo of a layered seabed with and without gas
python examples/03_finite_pocket.py             # small synthetic profile across a gas pocket (a few minutes)
python examples/04_invert_reference.py          # invert one noisy realisation of the shipped data set
python examples/05_identifiability.py           # error bounds and the viscosity null direction
```

```python
import numpy as np
from gaspocket import reflectivity as M

f = np.linspace(500, 20e3, 400)                          # Hz
k, rho = M.k_bubbly(f, phi=1e-3, a=1e-3, p=M.PAR)        # complex wavenumber and density
c = 2 * np.pi * f / k.real                               # phase speed, m/s
att = 8.686 * k.imag                                     # attenuation, dB/m
```

Tutorials with explanations are in [`docs/tutorials.md`](docs/tutorials.md); inputs, outputs and options of every public function are described in the [user guide](docs/user_guide.md).

## Reproducing the article

The synthetic data sets used in the article are included in `figures/` (about 45 MB), so all results can be reproduced without regenerating them:

```bash
cd scripts
python reproduce.py                  # all inversions, checks and figures (about 6-8 h on 4 cores)
python reproduce.py --stages A       # a single stage
python reproduce.py --generate-data  # also regenerate the synthetic data (adds 3-4 h per data set)
```

| Item in the article | Script (in `scripts/`) | Output (in `figures/`) |
|---|---|---|
| Fig. 1 geometry | `plot_geometry.py` | `F0_geometry.pdf` |
| Fig. 2 bubbly medium | `plot_medium.py` | `F1_effective_medium.pdf` |
| Fig. 3 software workflow | `plot_workflow.py` | `F_workflow.pdf` |
| Figs. 4–5 sections and trace | `run_profiles_mult.py`, `plot_multiples.py` | `F6_sections_multiples.pdf`, `F7_trace_centre.pdf` |
| Fig. 6, Table 3 Monte Carlo and bounds | `run_inversion.py 50`, `plot_inversion.py` | `F8_inversion_mc.pdf`, `summary_inversion.txt` |
| Fig. 7 robustness | `robustness.py`, `robustness.py lk sig`, `plot_robustness.py` | `F10_robustness.pdf`, `summary_robustness*.txt` |
| Fig. 8 viscosity | `eta_prior.py 30`, `plot_eta.py` | `F11_eta_ridge.pdf`, `summary_eta_prior.txt` |
| Fig. 9 parameter range | `gen_truth.py`, `inv_truth.py`, `plot_truth.py` | `F12_param_range.pdf`, `truth/` |
| Table 2 verification | `checks*.py`, `check_FB_asym.py` | console output |
| Table 4 identifiability | `review_checks.py fim` | `review/fim.txt` |
| Supplementary Material | `run_cases.py`, `plot_edges.py`, `plot_misfit_d.py`, `mc_extended.py`, `review_checks.py`, `crb_table.py` | `F2`–`F5`, `FS_misfit_d.pdf`, `review/` |

## Repository layout

```
gaspocket/    importable package (physics, forward models, inversion, error analysis)
scripts/      scripts that produce every figure and table; reproduce.py runs them all
examples/     tutorials (run from the repository root)
tests/        fast verification tests
docs/         user guide and tutorials
figures/      shipped synthetic data sets (*.npz) and all outputs
```

## Synthetic data sets

| File | Content |
|---|---|
| `figures/profiles_mult.npz` | reference truth (φ = 10⁻³, a = 1 mm, d = 4 m, b = 25 m, G = 1 MPa, η = 5 Pa s), 121 pings, both bands, with internal multiples and the parametric beam |
| `figures/profiles_prim.npz` | the same profile with primaries only, with the beam and omnidirectional |
| `figures/truth/profiles_<case>.npz` | φ = 10⁻⁴ and 10⁻², a = 0.5 and 2 mm; 31 pings in band A, 91 in band B |

Each file holds, per band (`'2-18 kHz'`, `'1-6 kHz'`), the time axis `<band>_t` (s, from the seabed echo), the complex analytic traces `<band>_z` (samples × pings) and the ship positions `xs` or `<band>_xs` (m). Noise is added at inversion time.

## Licence and citation

The code is released under the MIT licence (see `LICENSE`). If you use it, please cite the article above and the archived release (see `CITATION.cff`).

## Contact

Questions and bug reports: please open an issue in this repository.
