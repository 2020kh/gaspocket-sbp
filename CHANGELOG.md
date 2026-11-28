# Changelog

## 1.0.0 (2026)

First public release, accompanying the article submitted to *Computers & Geosciences*.

Notes on the development history that affect reproducibility of earlier drafts:

* The transmit beam is represented by its angular spectrum (`multiples.BEAM_MODEL = 'angular'`, default). An earlier version weighted each ray by the far-field pattern at the ray angle (`'ray'`, kept for comparison); where the beam footprint is smaller than the Fresnel zone that weighting returns the complex conjugate of the correct footprint factor (phase errors of 40–150°).
* The footprint factor of the one-dimensional inversion model (`invmodel.beam_factor`) uses `beta = w (S_a + S_b) / (2 c0^2)`, the closed-form Kirchhoff integral of the angular-spectrum beam over a plane. A previous form was exact only for rays with equal transmit and receive paths (primaries); see `scripts/check_FB_asym.py`.
* The pocket radius is picked after a five-ping median filter; a running mean moved the −6 dB points outward by 0.6–0.8 m.
