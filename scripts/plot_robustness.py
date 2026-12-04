"""F10: inversion bias under model errors, in units of the Monte Carlo spread at
ping SNR 30 dB: 4 unknowns (phi, a, d, G) vs 6 unknowns (+ overburden attenuation
scale, + bubble-size width).  Reads robustness.json and robustness_lk_sig.json."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'font.family': 'serif',
                     'mathtext.fontset': 'dejavuserif'})
OUT = '../figures/'
R4 = json.load(open(OUT + 'robustness.json'))
R6 = json.load(open(OUT + 'robustness_lk_sig.json'))
e30 = np.array(json.load(open(OUT + 'inversion_results.json'))['snr30']['est'])
hit = np.abs(e30[:, 2] - 4.0) < 0.5
MC30 = np.array([e30[:, 0].std(), e30[:, 1].std(), e30[hit, 2].std(), e30[:, 3].std()])
cases = list(R4)
B4 = np.array([R4[c]['bias'] for c in cases]) / MC30
B6 = np.array([R6[c]['bias'] for c in cases]) / MC30
LAB = (r'$\log_{10}\phi$', r'$\log_{10}a$', r'$d$', r'$\log_{10}G$')
y = np.arange(len(cases))[::-1]
C4, C6 = '#a8a8a8', '#1f5fa8'
hb = 0.36

fig, axs = plt.subplots(1, 4, figsize=(7.2, 4.0), sharey=True)
for k, ax in enumerate(axs):
    ax.axvspan(-1, 1, color='0.93', lw=0, zorder=0)
    ax.axvline(0, color='0.5', lw=0.6, zorder=1)
    for xv in (-3, 3): ax.axvline(xv, color='0.75', lw=0.5, ls=':', zorder=1)
    ax.barh(y + hb / 2 + 0.02, B4[:, k], height=hb, color=C4, zorder=2, label='4 unknowns')
    ax.barh(y - hb / 2 - 0.02, B6[:, k], height=hb, color=C6, zorder=2,
            label='6 unknowns (+ attenuation scale, size width)')
    ax.set_xscale('symlog', linthresh=1, linscale=0.6)
    ax.set_xlim(-40, 40); ax.set_xticks([-30, -3, 0, 3, 30]); ax.set_xticklabels(['-30', '-3', '0', '3', '30'])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_title(f'({"abcd"[k]}) {LAB[k]}', loc='left', fontsize=8.5, weight='bold')
    ax.tick_params(axis='y', length=0)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
axs[0].set_yticks(y); axs[0].set_yticklabels(cases)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.6, 1.0))
fig.supxlabel('Bias in units of the Monte Carlo spread at ping SNR 30 dB (symmetric log scale; shaded: within 1 spread)',
              fontsize=8, y=0.02)
fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.95))
fig.savefig(OUT + 'F10_robustness.pdf'); fig.savefig(OUT + 'F10_robustness.png', dpi=200)
plt.close(fig)
