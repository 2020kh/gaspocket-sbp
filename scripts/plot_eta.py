"""F11: the eta-G-phi-a ridge.  (a) estimates of (log a, log phi): Monte Carlo with eta
known (invert.py, SNR 30) and with eta free under a wrong prior (eta_prior.py), plus the
noise-free prior-grid solutions; dashed: phi/a^2 = truth.  (b) noise-free bias of
log phi, log G and log(phi/a^2) against the prior centre."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'font.family': 'serif',
                     'mathtext.fontset': 'dejavuserif'})
OUT = '../figures/'
E = json.load(open(OUT + 'eta_prior.json'))
K = json.load(open(OUT + 'inversion_results.json'))
GRAY, BLUE, INK = '#9a9a9a', '#1f5fa8', '#222222'

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax = axs[0]
e4 = np.array(K['snr30']['est']); e5 = np.array(E['coverage']['est'])
ax.plot(e4[:, 1], e4[:, 0], 'o', ms=3, color=GRAY, mec='w', mew=0.4, label=r'$\eta$ known (MC, SNR 30)')
ax.plot(e5[:, 1], e5[:, 0], 'o', ms=3, color=BLUE, mec='w', mew=0.4,
        label=r'$\eta$ free, prior $10\pm0.3$ dec (MC)')
nf = np.array([r['theta'] for r in E['five_unknowns']])
ax.plot(nf[:, 1], nf[:, 0], 'D', ms=4, mfc='none', mec=INK, mew=0.8, label='noise-free, 9 priors')
la = np.linspace(-3.35, -2.6, 10)
ax.plot(la, -3 + 2 * (la + 3), ls='--', lw=0.8, color=INK, label=r'$\phi/a^2$ = true')
ax.plot(-3, -3, '+', ms=9, mew=1.2, color='tab:red', zorder=5)
ax.set_xlabel(r'$\log_{10} a$ (m)'); ax.set_ylabel(r'$\log_{10}\phi$')
ax.set_title('(a) estimates lie on a ridge', loc='left', fontsize=8.5, weight='bold')
ax.legend(frameon=False, fontsize=6.5, loc='upper left')
for s in ('top', 'right'): ax.spines[s].set_visible(False)

ax = axs[1]
for sdp, mk in ((0.15, 'o'), (0.3, 's'), (0.5, '^')):
    rows = [r for r in E['five_unknowns'] if r['sd_prior'] == sdp]
    ep = np.array([r['eta_prior'] for r in rows]); t = np.array([r['theta'] for r in rows])
    kw = dict(marker=mk, ms=4, lw=0.8)
    ax.plot(ep, t[:, 3] - 6, color=GRAY, **kw)
    ax.plot(ep, t[:, 0] + 3, color=BLUE, **kw)
    ax.plot(ep, t[:, 0] - 2 * t[:, 1] - 3, color=INK, **kw)
ax.axhline(0, color='0.6', lw=0.5); ax.axvline(5, color='tab:red', lw=0.6, ls=':')
ax.set_xscale('log'); ax.set_xticks([2, 5, 10]); ax.set_xticklabels(['2', '5 (true)', '10'])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel(r'Prior centre of $\eta$ (Pa s)'); ax.set_ylabel('Estimate - truth (decades)')
ax.set_title('(b) noise-free bias vs prior centre', loc='left', fontsize=8.5, weight='bold')
from matplotlib.lines import Line2D
h1 = [Line2D([], [], color=c, lw=1.2) for c in (GRAY, BLUE, INK)]
l1 = [r'$\log_{10}G$', r'$\log_{10}\phi$', r'$\log_{10}(\phi/a^2)$']
h2 = [Line2D([], [], color='0.3', marker=m, ls='none', ms=4) for m in ('o', 's', '^')]
l2 = ['prior sd 0.15 dec', 'prior sd 0.3 dec', 'prior sd 0.5 dec']
lg = ax.legend(h1, l1, frameon=False, fontsize=6.5, loc='upper left'); ax.add_artist(lg)
ax.legend(h2, l2, frameon=False, fontsize=6.5, loc='lower right')
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + 'F11_eta_ridge.pdf'); fig.savefig(OUT + 'F11_eta_ridge.png', dpi=200); plt.close(fig)
