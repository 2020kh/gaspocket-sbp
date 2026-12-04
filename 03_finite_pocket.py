"""Tutorial 3 -- a synthetic profile across a finite gas pocket.

Computes a short sub-bottom profiler section in band B (1-6 kHz) across a disc-shaped gas
pocket of radius 25 m, with the Kirchhoff integral over the pocket, generalised rays for
the internal multiples and the angular-spectrum beam of the parametric source (Sects.
2.5-2.6 and 3.2 of the article).  To keep the run short it uses 21 pings and only the
strongest rays (threshold 1e-2 instead of 1e-3); the article uses 121 pings and 71 rays.

Run from the repository root:   python examples/03_finite_pocket.py      (a few minutes)
Output: figures/example03_section.png
"""
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from _setup_path import FIGURES
from gaspocket import reflectivity as M
from gaspocket import edges as E
from gaspocket import multiples as X

p = dict(M.PAR, fc=3.5e3, BW=3e3)          # band B of the parametric source
phi, a, b = 1e-3, 1e-3, 25.0               # gas fraction, bubble radius, pocket radius
xs = np.arange(-40.0, 40.5, 4.0)           # ship positions relative to the pocket centre

# frequencies: 12.5 Hz step (80-ms record), where the source spectrum is significant
sig = p['BW'] / (2 * np.sqrt(2 * np.log(2)))
f = np.arange(12.5, p['fc'] + 3.72 * sig, 12.5)
f = f[M.source_spectrum(f, p) > 1e-4]

paths = X.select_paths(phi, a, p, max_refl=5, thresh=1e-2)   # list of reflection-level sequences
print(f'{len(paths)} generalised rays, e.g. {paths[:6]} ...  (levels: 0 seabed, 1 layer 1/2,'
      ' 2 gas top inside the pocket, 3 host base outside it)')
t0 = time.time()
P = X.response(f, xs, b, phi, a, p, beam=True, paths=paths)   # (n_f, n_pings) echo spectra
t, z = E.section(f, np.zeros(len(f)), P, p)                  # analytic traces, t from the seabed
print(f'{len(f)} frequencies x {len(xs)} pings in {time.time() - t0:.0f} s')

env = 20 * np.log10(np.abs(z) / np.abs(z).max() + 1e-12)
m = t < 0.05
fig, ax = plt.subplots(figsize=(7, 4))
im = ax.pcolormesh(xs, t[m] * 1e3, env[m], vmin=-70, vmax=0, cmap='Greys', shading='nearest')
for x in (-b, b):
    ax.axvline(x, color='C3', ls='--', lw=0.8)
ax.invert_yaxis(); ax.set_xlabel('Ship position (m)'); ax.set_ylabel('Two-way time below seabed (ms)')
fig.colorbar(im, label='Envelope (dB re maximum)')
fig.tight_layout()
out = FIGURES / 'example03_section.png'
fig.savefig(out, dpi=150)
print('written', out)
