"""F1_effective_medium (revision 1): phase speed and attenuation of the bubbly sediment,
with both bands shaded, the in-sediment resonance (dotted) and the free-bubble Minnaert
frequency (dash-dot). Same physics as the F1 block of run_cases.py."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gaspocket import reflectivity as M
plt.rcParams.update({'font.size': 8.5, 'axes.linewidth': 0.7, 'lines.linewidth': 1.2,
                     'font.family': 'serif', 'mathtext.fontset': 'dejavuserif'})
OUT = '../figures/'
P = dict(M.PAR)
A = 1e-3
PHIS = (1e-4, 1e-3, 1e-2)
COL = {0: '0.45', 1e-4: '#1f77b4', 1e-3: '#d62728', 1e-2: '#2ca02c'}
lab = lambda phi: r'$\phi$ = $10^{%d}$' % round(np.log10(phi))

f = np.logspace(np.log10(300), np.log10(40e3), 1500)
w0sq, b = M.bubble_params(f, A, P)
fr = f[np.argmin(np.abs(np.sqrt(w0sq) / (2 * np.pi) - f))]
pg = M.gas_pressure(P)
fm = np.sqrt(3 * P['gam'] * pg / P['rho2']) / (2 * np.pi * A)
print(f'resonance in sediment {fr/1e3:.2f} kHz, Minnaert {fm/1e3:.2f} kHz')

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
for phi in PHIS:
    k, _ = M.k_bubbly(f, phi, A, P)
    c = 2 * np.pi * f / k.real; att = 8.686 * k.imag
    ax[0].semilogx(f / 1e3, c, color=COL[phi], label=lab(phi))
    ax[1].loglog(f / 1e3, att, color=COL[phi], label=lab(phi))
ks = M.k_lossy(f, P['c2'], P['K2'])
ax[1].loglog(f / 1e3, 8.686 * ks.imag, color=COL[0], ls='--', label='host sediment')
ax[0].axhline(P['c2'], color=COL[0], ls='--', lw=0.8)
import matplotlib.transforms as mtr
for a_ in ax:
    a_.axvline(fr / 1e3, color='k', ls=':', lw=0.8)
    a_.axvline(fm / 1e3, color='k', ls='-.', lw=0.7)
    a_.set_xlabel('Frequency (kHz)')
    tr = mtr.blended_transform_factory(a_.transData, a_.transAxes)
    for (f1, f2, y, name) in ((2, 18, 0.955, 'band A'), (1, 6, 0.895, 'band B')):
        a_.plot([f1, f2], [y, y], color='0.35', lw=3.0, solid_capstyle='butt', transform=tr)
        a_.text(f1 / 1.1, y, name, transform=tr, va='center', ha='right', fontsize=7.5, color='0.25')
ax[1].set_ylim(top=4e4)
ax[0].set_ylabel('Phase speed (m/s)'); ax[1].set_ylabel('Attenuation (dB/m)')
ax[0].set_ylim(0, 2600); ax[0].legend(frameon=False, loc='lower left')
ax[1].legend(frameon=False, fontsize=7.5, loc='lower right')
for a_, t in zip(ax, ('(a)', '(b)')):
    a_.set_title(t, loc='left', fontsize=9, weight='bold')
fig.tight_layout(); fig.savefig(OUT + 'F1_effective_medium.pdf'); fig.savefig(OUT + 'F1_effective_medium.png', dpi=200)
