"""F8: Monte Carlo inversion estimates vs truth and Cramer-Rao bound, per ping SNR.
F9: pocket radius from the -6 dB points, both bands."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 8.5, 'axes.linewidth': 0.7, 'font.family': 'serif',
                     'mathtext.fontset': 'dejavuserif'})
OUT = '../figures/'
R = json.load(open(OUT + 'inversion_results.json'))
TRUE = np.array([-3.0, -3.0, 4.0, 6.0])
LAB = (r'$\log_{10}\phi$', r'$\log_{10}a$ (m)', r'$d$ (m)', r'$\log_{10}G$ (Pa)')
SNRS = (20, 30, 40)
rng = np.random.default_rng(0)

fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.8))
for k, ax in enumerate(axs):
    for i, snr in enumerate(SNRS):
        e = np.array(R[f'snr{snr}']['est'])[:, k]; C = np.array(R[f'snr{snr}']['crb'])
        x = i + 0.12 * rng.standard_normal(len(e))
        ax.plot(x, e, '.', ms=2.5, color='0.45', zorder=2)
        sd = np.sqrt(C[k, k])
        ax.errorbar(i + 0.35, TRUE[k], yerr=2 * sd, fmt='none', ecolor='tab:red', capsize=2, lw=1, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [np.median(e)] * 2, color='k', lw=1.2, zorder=4)
    ax.axhline(TRUE[k], color='tab:blue', lw=0.6, ls='--', zorder=1)
    ax.set_xticks(range(3)); ax.set_xticklabels([f'{s}' for s in SNRS])
    ax.set_xlabel('Ping SNR (dB)'); ax.set_title(f'({"abcd"[k]}) {LAB[k]}', loc='left', fontsize=8.5, weight='bold')
    if k == 2: ax.set_ylim(0, 12.5)
fig.tight_layout()
fig.savefig(OUT + 'F8_inversion_mc.pdf'); fig.savefig(OUT + 'F8_inversion_mc.png', dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.5, 2.6))
for j, (band, col) in enumerate((('2-18 kHz', 'tab:orange'), ('1-6 kHz', 'k'))):
    for i, snr in enumerate(SNRS):
        r = np.array(R[f'snr{snr}']['radius'], float)[:, j]; r = r[np.isfinite(r)]
        if len(r):
            ax.plot(i + (j - 0.5) * 0.3 + 0.05 * rng.standard_normal(len(r)), r, '.', ms=2.5, color=col,
                    label=band if i == 0 else None)
ax.axhline(25, color='tab:blue', lw=0.6, ls='--')
ax.set_xticks(range(3)); ax.set_xticklabels([f'{s}' for s in SNRS]); ax.set_xlabel('Ping SNR (dB)')
ax.set_ylabel('Pocket radius from -6 dB points (m)'); ax.set_ylim(0, 40); ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(OUT + 'F9_radius.pdf'); fig.savefig(OUT + 'F9_radius.png', dpi=200); plt.close(fig)
