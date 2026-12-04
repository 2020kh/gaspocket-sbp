"""Tutorial 2 -- echo of a laterally uniform seabed with and without gas.

Builds the five-medium stack (water, layer 1, layer 2, gas layer, substrate), computes the
plane-wave reflection coefficient by the recursion (Eq. 4), checks it against the
independent propagator-matrix solution, and synthesises normal-incidence traces in the
two bands of the parametric source.  Shows why band A (2-18 kHz) sees the gas top but not
the gas base, and band B (1-6 kHz) sees both.

Run from the repository root:   python examples/02_layered_echo.py
Output: figures/example02_layered_echo.png
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from _setup_path import FIGURES
from gaspocket import reflectivity as M

p = dict(M.PAR)
phi, a = 1e-3, 1e-3

# reflection coefficient of the stack at normal incidence and at sin(theta) = 0.2
f = np.linspace(500, 20e3, 400)
rho, k, h = M.stack(f, phi, a, p)                       # lists over the five media
for s in (0.0, 0.2):
    kr = k[0].real * s
    R = M.R_recursion(f, kr, rho, k, h)
    err = np.max(np.abs(R - M.R_propagator(f, kr, rho, k, h)))
    print(f'sin(theta) = {s}: |R| from {np.abs(R).min():.3f} to {np.abs(R).max():.3f};'
          f' recursion vs propagator matrix: {err:.1e}')

# gas arrival times: the gas base is delayed by the low sound speed in the gas
kg, _ = M.k_bubbly(np.array([1e3]), phi, a, p)
cg = 2 * np.pi * 1e3 / kg.real[0]
times = M.interface_times(p, cg=cg)
print('two-way times below the seabed (ms):', {k_: round(float(v) * 1e3, 1) for k_, v in times.items()})

fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
for x, (name, band) in zip(ax, (('band A, 2-18 kHz', dict(fc=10e3, BW=8e3)),
                                ('band B, 1-6 kHz', dict(fc=3.5e3, BW=3e3)))):
    pb = dict(p, **band)
    for gas, col, lab in ((False, '0.5', 'no gas'), (True, 'C3', f'phi = {phi:g}')):
        t, tr, env = M.trace(phi, a, pb, gas=gas)
        x.plot(t * 1e3, 20 * np.log10(env / env.max() + 1e-12), color=col, lw=1, label=lab)
    for v in times.values():
        x.axvline(v * 1e3, color='k', ls=':', lw=0.6)
    x.set_ylim(-110, 5); x.set_ylabel('Envelope (dB)'); x.set_title(name, loc='left', fontsize=9)
    x.legend(frameon=False, fontsize=8)
ax[1].set_xlim(-2, 50); ax[1].set_xlabel('Two-way time below seabed (ms)')
fig.tight_layout()
out = FIGURES / 'example02_layered_echo.png'
fig.savefig(out, dpi=150)
print('written', out)
