"""Tutorial 1 -- acoustic properties of gas-bearing sediment.

Computes the phase speed and attenuation of the bubbly sediment (Commander-Prosperetti
with the shear modulus of the sediment frame, Eqs. 2-3 of the article) for three gas
fractions, the bubble resonance in the sediment and in free water (Minnaert), and the
effect of a lognormal distribution of bubble sizes.

Run from the repository root:   python examples/01_bubbly_medium.py
Output: figures/example01_bubbly_medium.png and a short table on the console.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from _setup_path import FIGURES
from gaspocket import reflectivity as M
from gaspocket import invmodel as IM

p = dict(M.PAR)                          # reference parameters (Table 1 of the article)
a = 1e-3                                 # bubble radius, m
f = np.logspace(np.log10(300), np.log10(40e3), 1200)

# resonance of a bubble in the sediment: where omega_0(f) = omega
w0sq, beta = M.bubble_params(f, a, p)
f_res = f[np.argmin(np.abs(np.sqrt(w0sq) / (2 * np.pi) - f))]
f_minnaert = np.sqrt(3 * p['gam'] * M.gas_pressure(p) / p['rho2']) / (2 * np.pi * a)
print(f'pore pressure at the gas top: {M.gas_pressure(p) / 1e6:.3f} MPa')
print(f'resonance in sediment: {f_res / 1e3:.2f} kHz   free bubble (Minnaert): {f_minnaert / 1e3:.2f} kHz')

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
print(f'{"phi":>8s} {"c (1 kHz)":>10s} {"peak att.":>10s} {"at":>8s}')
for phi, col in ((1e-4, 'C0'), (1e-3, 'C3'), (1e-2, 'C2')):
    k, rho = M.k_bubbly(f, phi, a, p)               # complex wavenumber, exp(-i w t)
    c = 2 * np.pi * f / k.real                      # phase speed
    att = 8.686 * k.imag                            # attenuation in dB/m
    ax[0].semilogx(f / 1e3, c, col, label=f'phi = {phi:g}')
    ax[1].loglog(f / 1e3, att, col, label=f'phi = {phi:g}')
    print(f'{phi:8.0e} {np.interp(1e3, f, c):9.0f}  {att.max():9.0f}  {f[np.argmax(att)] / 1e3:6.2f} kHz')

# a lognormal size distribution (volume-weighted, median 1 mm, width 0.3 in ln a) smooths
# the resonance; invmodel.lognormal_bins returns class fractions and radii
phis, radii = IM.lognormal_bins(1e-3, a, 0.3)
k_d, _ = M.k_bubbly(f, phis, radii, p)
ax[1].loglog(f / 1e3, 8.686 * k_d.imag, 'C3--', label='phi = 1e-3, lognormal 0.3')

for x in ax:
    x.axvline(f_res / 1e3, color='k', ls=':', lw=0.8)
    x.axvline(f_minnaert / 1e3, color='k', ls='-.', lw=0.8)
    x.set_xlabel('Frequency (kHz)')
ax[0].set_ylabel('Phase speed (m/s)'); ax[0].set_ylim(0, 2600)
ax[1].set_ylabel('Attenuation (dB/m)')
ax[0].legend(frameon=False, fontsize=8); ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
out = FIGURES / 'example01_bubbly_medium.png'
fig.savefig(out, dpi=150)
print('written', out)
