"""F5: peak of the gas-top echo along the profile, primaries only, parametric beam
(angular-spectrum transmit field) and omnidirectional source.  Reads profiles_prim.npz
(written by run_profiles_mult.py) and prints the -6 dB points."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gaspocket import reflectivity as M
plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'font.family': 'serif',
                     'mathtext.fontset': 'dejavuserif'})
OUT = '../figures/'
D = np.load(OUT + 'profiles_prim.npz'); xs = D['xs']
tg = M.interface_times(M.PAR)['gas_top']
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
for ax, band in zip(axs, ('2-18 kHz', '1-6 kHz')):
    for lab, st in (('beam', '-'), ('omni', '--')):
        t = D[f'{band}_{lab}_t']; z = D[f'{band}_{lab}_z']
        m = (t > tg - 0.6e-3) & (t < tg + 0.6e-3); ms = np.abs(t) < 1e-3
        a = 20 * np.log10(np.abs(z[m]).max(0) / np.abs(z[ms]).max(0))
        ax.plot(xs, a, ls=st, color='k', lw=1.0,
                label='parametric beam' if lab == 'beam' else 'omnidirectional')
        plateau = np.median(a[np.abs(xs) <= 15]); lev = plateau - 6
        right = xs >= 0; xr = xs[right]; ar = a[right]; k = np.nonzero(ar < lev)[0][0]
        x6 = xr[k - 1] + (lev - ar[k - 1]) * (xr[k] - xr[k - 1]) / (ar[k] - ar[k - 1])
        print(f'{band} {lab}: plateau {plateau:6.1f} dB re seabed, -6 dB point at x = {x6:.2f} m')
    for xb in (-25, 25): ax.axvline(xb, color='tab:red', lw=0.6, ls='--')
    ax.set_title(f'({"ab"[band == "1-6 kHz"]}) {band}', loc='left', fontsize=8.5, weight='bold')
    ax.set_xlabel('Ship position x (m)')
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
axs[0].set_ylabel('Gas-top echo (dB re seabed)')
axs[0].legend(frameon=False, fontsize=7, loc='lower center')
fig.tight_layout()
fig.savefig(OUT + 'F5_edge_amplitude.pdf'); fig.savefig(OUT + 'F5_edge_amplitude.png', dpi=200)
