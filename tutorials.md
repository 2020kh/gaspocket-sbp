# Tutorials

The tutorials are runnable scripts in `examples/`. Run them from the repository root; figures are written to `figures/`.

## 1. Acoustic properties of gassy sediment — `examples/01_bubbly_medium.py`

Computes the complex wavenumber of bubbly sediment with `reflectivity.k_bubbly` for gas fractions of 10⁻⁴, 10⁻³ and 10⁻², and plots the phase speed and the attenuation. It also prints the bubble resonance in the sediment (raised by the frame shear modulus `G`) and in free water (Minnaert), and shows how a lognormal size distribution (`invmodel.lognormal_bins`) broadens the resonance.

What to try: change `G` or `eta` in `p`, or the radius `a`, and watch the resonance move; note that the low-frequency sound speed depends on φ and G but hardly on `a` (Wood's limit), while far above resonance the bubble term depends only on φ/a².

## 2. Echo of a layered seabed — `examples/02_layered_echo.py`

Builds the five-medium stack with `reflectivity.stack`, computes the reflection coefficient with `R_recursion`, checks it against `R_propagator`, and synthesises normal-incidence traces with `trace` in both bands. In band A (2–18 kHz) the gas top is bright but the gas base is lost in the resonant attenuation; in band B (1–6 kHz), below resonance, the base is visible and delayed by the low sound speed in the gas.

## 3. Profile across a finite pocket — `examples/03_finite_pocket.py`

Computes a short band-B section across a 25-m pocket with `multiples.response`, which sums the generalised rays (primaries and internal multiples), each a Kirchhoff integral over the plane of its middle reflection with the pocket masks and the angular-spectrum beam. `multiples.select_paths` chooses the rays; `edges.section` synthesises the traces. The tutorial keeps 21 pings and the strongest rays, so it runs in a few minutes; `scripts/run_profiles_mult.py` makes the full 121-ping, two-band profile of the article.

## 4. Inversion of the shipped data — `examples/04_invert_reference.py`

Loads the shipped reference profile, adds noise at 30 dB with `Band.observe`, and runs the staged search `invert.invert` with the one-dimensional model, which is deliberately different from the model that made the data. It prints the estimates of φ, a, d and G with their exact Cramér–Rao bounds (`invert.crb_full`), the error of log₁₀(φ/a²), and the pocket radius from `invert.radius_from_profile`. Repeating with other seeds or signal-to-noise ratios reproduces the behaviour of Table 3: at 20 dB the thickness is often trapped in a neighbouring minimum.

## 5. Identifiability — `examples/05_identifiability.py`

Adds the frame viscosity as a fifth unknown (`invert.EXTRAS = ('leta',)`) and analyses the exact Fisher information: its eigenvector of smallest eigenvalue (the null direction, along which φ/a² is constant), the multiple correlation of every unknown, and the bounds on φ and φ/a² with η known and free. This is the computation behind Table 4 and Sect. 6.3 of the article. Use it to test another survey design: change the bands (`invert.BANDS`), the signal-to-noise ratio or the truth, and see which quantities become identifiable.
