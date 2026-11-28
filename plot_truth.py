"""F12: inversion over the parameter range (inv_truth.py results).
(a) gas thickness d found within 0.5 m (fraction of realisations), ping SNR 30 and 40 dB;
(b) precision of log10(phi/a^2): Monte Carlo sd (markers) and exact CRB (bars);
(c) pocket radius from the 1-6 kHz profile, mean +- sd (true 25 m)."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'font.family': 'serif',
                     'mathtext.fontset': 'dejavuserif'})
IN = '../figures/truth/'; OUT = '../figures/'
CASES = [('phi1e-4', '$10^{-4}$\n1'), ('ref', '$10^{-3}$\n1'), ('phi1e-2', '$10^{-2}$\n1'),
         ('a0.5mm', '$10^{-3}$\n0.5'), ('a2mm', '$10^{-3}$\n2')]
GRAY, BLUE, INK = '#a8a8a8', '#1f5fa8', '#222222'
cv = np.array([1.0, -2.0, 0.0, 0.0])
R = {c: json.load(open(IN + f'inv_{c}.json')) for c, _ in CASES}
x = np.array([0.0, 1.0, 2.0, 3.35, 4.35])     # gap between the phi series and the a series

def stats(r, snr):
    e = np.array(r[f'snr{snr}']['est']); C = np.array(r[f'snr{snr}']['crb']); th = np.array(r['truth'])
    hit = np.mean(np.abs(e[:, 2] - th[2]) < 0.5)
    q = e @ cv
    rad = np.array(r[f'snr{snr}']['radius'], float)
    return hit, q.std(), np.sqrt(cv @ C @ cv), np.nanmean(rad), np.nanstd(rad)
S = {snr: np.array([stats(R[c], snr) for c, _ in CASES]) for snr in (30, 40)}

fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
w = 0.36
ax = axs[0]
ax.bar(x - w / 2 - 0.02, S[30][:, 0] * 100, w, color=GRAY, label='SNR 30 dB')
ax.bar(x + w / 2 + 0.02, S[40][:, 0] * 100, w, color=BLUE, label='SNR 40 dB')
ax.set_ylim(0, 105); ax.set_ylabel('Realisations with $|d-4|<0.5$ m (%)')
ax.set_title('(a) gas-layer thickness found', loc='left', fontsize=8.5, weight='bold')
hs, ls_ = ax.get_legend_handles_labels()

ax = axs[1]
for k, (snr, col) in enumerate(((30, GRAY), (40, BLUE))):
    off = (k - 0.5) * (w + 0.04)
    ax.bar(x + off, S[snr][:, 2], w, color=col, alpha=0.45, lw=0)
    ax.plot(x + off, S[snr][:, 1], 'o', ms=4.5, color=col, mec=INK, mew=0.5)
ax.set_yscale('log'); ax.set_ylim(1e-3, 0.5)
ax.set_ylabel(r'sd of $\log_{10}(\phi/a^2)$ (decades)')
ax.set_title(r'(b) precision of $\phi/a^2$', loc='left', fontsize=8.5, weight='bold')
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
ax.legend([Patch(color='0.5', alpha=0.45, lw=0), Line2D([], [], marker='o', ls='none', color='0.5', mec=INK, mew=0.5, ms=4.5)],
          ['Cramér–Rao bound', 'Monte Carlo'], frameon=False, fontsize=6.5, loc='upper left')

ax = axs[2]
for k, (snr, col) in enumerate(((30, GRAY), (40, BLUE))):
    off = (k - 0.5) * 0.28
    ax.errorbar(x + off, S[snr][:, 3], yerr=S[snr][:, 4], fmt='o', ms=4, color=col, mec=INK, mew=0.5,
                ecolor=col, elinewidth=1.2, capsize=0)
ax.axhline(25, color='tab:red', lw=0.6, ls=':')
ax.text(4.75, 25.03, 'true edge', color='tab:red', fontsize=6.5, ha='right', va='bottom')
ax.set_ylim(23.5, 27); ax.set_ylabel('Pocket radius (m)')
ax.set_title('(c) radius, 1–6 kHz band', loc='left', fontsize=8.5, weight='bold')

for ax in axs:
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in CASES], fontsize=6.8)
    ax.tick_params(axis='x', length=0); ax.set_xlim(-0.6, 4.95)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.legend(hs, ls_, loc='upper center', ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
fig.supxlabel(r'Truth: gas fraction $\phi$ (top line) and bubble radius $a$ in mm (bottom line)', fontsize=8, y=0.01)
fig.tight_layout(w_pad=1.0, rect=(0, 0.0, 1, 0.94))
fig.savefig(OUT + 'F12_param_range.pdf'); fig.savefig(OUT + 'F12_param_range.png', dpi=200)
plt.close(fig)
for snr in (30, 40):
    print(snr, np.round(S[snr], 4).tolist())
