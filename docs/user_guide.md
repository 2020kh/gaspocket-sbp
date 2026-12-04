# User guide

This guide describes the inputs, outputs, options and expected behaviour of the public functions of `gaspocket`. The physics and the derivations are in the article (Sects. 2–4 and Appendices A–D); equation numbers below refer to it.

## 1. Conventions

* Time dependence `exp(-i ω t)`: `Im k > 0` means decay. (Prosperetti's thermal function is evaluated internally in his `exp(+i ω t)` convention and converted.)
* `z` points downward; reflection coefficients are pressure coefficients.
* SI units throughout: frequencies `f` in Hz, lengths in m, pressures in Pa, densities in kg m⁻³. Attenuations `K` are in dB m⁻¹ kHz⁻¹.
* All functions accept NumPy arrays for `f` and broadcast where stated.

## 2. The parameter dictionary `PAR`

Every model function takes a parameter dictionary `p`. Start from the reference values and override what you need:

```python
from gaspocket import reflectivity as M
p = dict(M.PAR, H=80.0, d=3.0, G=2e6)     # deeper water, thinner gas layer, stiffer frame
```

| Key | Meaning | Reference |
|---|---|---|
| `c0`, `rho0`, `H`, `T`, `S` | water sound speed, density, transducer height above the seabed, temperature (°C), salinity | 1500, 1025, 50, 10, 35 |
| `c1`, `rho1`, `h1`, `K1` | layer 1 (soft mud) | 1490, 1500, 5, 0.05 |
| `c2`, `rho2`, `h2`, `K2` | layer 2 (silty clay), also the host of the gas | 1650, 1800, 10, 0.10 |
| `d` | thickness of the gas-bearing interval | 4.0 |
| `c4`, `rho4`, `K4` | substrate half-space | 1750, 1950, 0.20 |
| `gam` | ratio of specific heats of the gas (methane) | 1.31 |
| `Dth_atm` | thermal diffusivity of the gas at 1 atm (m² s⁻¹); scaled by `patm/p_b` | 2.2e-5 |
| `sigma` | surface tension (N m⁻¹) | 0.072 |
| `G`, `eta` | shear modulus (Pa) and viscosity (Pa s) of the sediment frame (Kelvin–Voigt) | 1e6, 5.0 |
| `patm`, `g` | atmospheric pressure, gravity | 101325, 9.81 |
| `f1`, `f2`, `a_tr` | primary frequencies and transducer radius of the parametric source | 100e3, 110e3, 0.15 |
| `fc`, `BW` | centre frequency and full width at half maximum of the difference-frequency spectrum | 10e3, 8e3 (band A) |

The gas fraction `phi` and bubble radius `a` are passed as arguments, not through `p`.

## 3. Physical kernels — `gaspocket.reflectivity`

| Function | Inputs | Output |
|---|---|---|
| `k_bubbly(f, phi, a, p)` | `phi`, `a` scalars, or equal-length arrays of class fractions and radii for a size distribution | complex wavenumber `k_g(f)` (Eq. 2) and density `(1-Σφ)ρ₂` |
| `bubble_params(f, a, p)` | single radius | `ω₀²(f)` and damping `β(f)` (Eq. 3) |
| `phi_thermal(f, a, pb, p)` | gas pressure `pb` | Prosperetti's complex function Φ (Eq. A.2) |
| `gas_pressure(p)` | – | hydrostatic pore pressure at the gas top |
| `k_lossy(f, c, K)`, `k_water(f, p)` | – | wavenumber of a constant-Q sediment, of sea water (François–Garrison absorption) |
| `stack(f, phi, a, p, gas=True)` | – | lists `(rho, k, h)` of the five media: water, layer 1, layer 2, gas layer, substrate |
| `R_recursion(f, kr, rho, k, h)` | horizontal wavenumber `kr` (broadcasts with `f`) | seabed reflection coefficient (Eq. 4) |
| `R_propagator(...)` | same | independent 2×2 propagator solution (for checks; overflows for thick lossy layers) |
| `beam(u, p)` | `u = sin θ` | parametric transmit pattern `B(u)` (Eq. 6) |
| `source_spectrum(f, p)` | – | normalised difference-frequency spectrum `E(f)` |
| `response_dwi(f, phi, a, p)` | – | point-source echo of the uniform stack with the beam (Eq. 5) |
| `trace(phi, a, p, method='normal'|'dwi')` | – | time axis, real trace and envelope of the uniform stack |

## 4. Finite pocket and multiples — `gaspocket.edges`, `gaspocket.multiples`

The main entry point is

```python
P = multiples.response(f, xs_list, b, phi, a, p, beam=True, max_refl=7, thresh=1e-3, paths=None)
```

* `f` – frequencies (Hz), typically `np.arange(df, fmax, df)` restricted to where `source_spectrum > 1e-4`; `df = 12.5` Hz gives an 80-ms record.
* `xs_list` – ship positions (m) relative to the pocket centre; the survey line passes over the centre.
* `b` – pocket radius (m). Use a large value (e.g. 2000) for a laterally uniform gas layer.
* `phi`, `a` – gas fraction and bubble radius (or arrays for a size distribution).
* `beam` – `True`: parametric beam with the angular-spectrum representation (Eq. 7); `False`: omnidirectional source.
* `max_refl`, `thresh` – generalised rays with up to `max_refl` reflections and a normal-incidence amplitude above `thresh` relative to the seabed echo are kept (`select_paths`). `paths` overrides the selection, e.g. `[[0], [1], [2], [3]]` for primaries only (levels: 0 seabed, 1 layer-1/layer-2 interface, 2 gas top inside the pocket, 3 base of the host interval outside it).
* Returns the complex echo spectrum, array `(len(f), len(xs_list))`, without the source spectrum.

`edges.section(f, P1D, PK, p)` multiplies by the source spectrum and synthesises the analytic traces `z(t)` (time from the seabed echo); pass `P1D = np.zeros(len(f))` and `PK = P` when `P` already contains all rays.

`edges.dwi_point(f, Rfun, p, beam)` is the exact echo of a laterally uniform stack (`Rfun = edges.R_seabed_fun(phi, a, p, gas=True)`); it is the reference solution of the verification tests.

Options of the transmit beam: `multiples.BEAM_MODEL = 'angular'` (default, exact in the near field) or `'ray'` (far-field pattern at the ray angle; kept only for comparison, it is wrong where the beam footprint is smaller than the Fresnel zone). `multiples.UMAX` is the truncation of the angular spectrum (0.15).

Expected run time: about 5–10 s per distinct transmit path for the beam table plus 1–60 s per ray, depending on the number of ship positions and frequencies. A 121-ping profile with 71 rays in two bands takes 0.5–2.5 h on one core.

## 5. Inversion — `gaspocket.invmodel`, `gaspocket.invert`

### Data and model

```python
data = np.load('figures/profiles_mult.npz')
bands = [invert.Band(name, data, invert.P) for name in invert.BANDS]
```

`Band` reads one band of a profile file, converts the traces to spectra, defines the time windows (`invert.GAS_WIN`, default 16–45 ms; `invert.SB_WIN`, the seabed window), the stack (`|x_s| ≤ invert.X_STACK = 15` m) and builds the one-dimensional inversion model (`invmodel.Model1D`, Eq. 13–14). Methods:

* `B.observe(snr_db, rng)` – adds complex Gaussian noise to every ping at the given ping signal-to-noise ratio (`None` for noise-free), stacks, and returns the windowed gas and seabed spectra and the noise standard deviation per windowed bin.
* `B.model_windows(th)` – windowed spectra of the model for the unknowns `th`.
* `B.noise_sd(snr_db)` – per-bin noise standard deviation for a ping signal-to-noise ratio.

### Unknowns

`th = (log10 φ, log10 a, d, log10 G)`, optionally followed by extra unknowns selected with `invert.EXTRAS`:

| Name | Meaning | Bounds |
|---|---|---|
| `'lk'` | log10 of a common factor on the overburden attenuation K₁, K₂ | ±0.6 |
| `'sig'` | width of a volume-weighted lognormal size distribution (ln units) | 0–1 |
| `'leta'` | log10 of the frame viscosity | log10 0.3 – log10 100 |

Bounds of the four main unknowns: `invert.LOW`, `invert.HIGH` (φ 10⁻⁵–3×10⁻², a 0.2–6 mm, d 0.5–12 m, G 10⁴–10⁷ Pa). Gaussian priors on extra unknowns: `invert.PRIOR = {'leta': (mean, sd)}`.

### Search

```python
rng = np.random.default_rng(1)
obs, sds = [], []
for B in bands:
    d_gas, d_seabed, sd = B.observe(30.0, rng)        # ping SNR 30 dB
    obs.append((d_gas, d_seabed)); sds.append(sd)
sol, gains = invert.invert(bands, obs, sds, n_start=3, n_dmin=4)
```

`invert.invert` runs Algorithm 1: grid and trust-region iterations with `d` parked on the plateau, a scan of `d` in 5-cm steps keeping the `n_dmin` lowest minima, and refinement of all unknowns from each. Returns the SciPy `OptimizeResult` (`sol.x`, `sol.cost = ½ χ²`) and the calibrated gains. Expected run time: about 5 s with four unknowns.

### Error analysis

* `invert.crb_full(bands, th, sds, gains, s_stack)` – returns the exact Cramér–Rao covariance (Eq. 16, with the windowing operator and a pseudo-inverse) and the sandwich covariance of the least-squares estimator (Eq. 17). `s_stack` is the per-bin stacked noise level of each band, `B.noise_sd(snr) / sqrt(B.inside.sum())`.
* `invert.crb(...)` – the naive bound that treats the windowed bins as independent (for comparison only; too small by a factor of about 1.8 in standard deviation).
* `invert.posterior_cov(...)` – Laplace posterior covariance with the priors in `invert.PRIOR`.
* `invert.radius_from_profile(B, snr_db, rng)` – pocket radius from the −6 dB points of the gas-top echo energy along the profile (median filter over five pings).

## 6. Outputs of the scripts

All scripts write to `figures/`: PDF and PNG figures, `summary_*.txt` (human-readable results), `*.json` (all Monte Carlo estimates and bounds, for further analysis), `truth/inv_<case>.json|txt` (parameter range) and `review/*.txt` (identifiability, model-error decomposition, search and radius checks). `scripts/reproduce.py` writes the console output of every job to `figures/rerun_logs/`.

## 7. Limitations

The overburden is laterally uniform, the pocket is a disc with a vertical edge centred below the survey line, sea-surface multiples are not modelled, and the bubbly medium is a dilute effective medium (results at φ ≈ 10⁻² are conditional on it). The inversion model is laterally uniform and uses the pings near the pocket centre. See Sect. 7.3 of the article.
