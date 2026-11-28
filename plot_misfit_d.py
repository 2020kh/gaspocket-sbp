"""FS: misfit against gas-layer thickness d with (phi, a, G) at their true values.
(a) reference data (phi = 1e-3), gas window 16-45 ms, noise-free and 3 realisations at 30 dB;
(b) phi = 1e-2 data, gas window 16-60 ms, noise-free and 3 realisations at 40 dB.
Misfit: chi^2 = sum of squared whitened residuals (both bands) minus its value at d = 4 m."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gaspocket import invert as I
plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'font.family': 'serif',
                     'mathtext.fontset': 'dejavuserif'})
D = np.arange(0.5, 12.0001, 0.02)
CASES = [('(a) $\\phi = 10^{-3}$, ping SNR 30 dB', '../figures/profiles_mult.npz', -3.0, (16e-3, 45e-3), 30.0),
         ('(b) $\\phi = 10^{-2}$, ping SNR 40 dB', '../figures/truth/profiles_phi1e-2.npz', -2.0, (16e-3, 60e-3), 40.0)]
COL = ['#1f5fa8', '#6a9bd1', '#a7c4e5']
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
out = []
for ax, (title, fn, lphi, win, snr) in zip(axs, CASES):
    I.GAS_WIN = win
    data = np.load(fn); bands = [I.Band(n, data, I.P) for n in I.BANDS]
    rng = np.random.default_rng(7)
    def curve(snr_):
        o, sd_ = [], []
        for B in bands:
            dg, ds, sd = B.observe(snr_, rng); o.append((dg, ds))
            sd_.append(sd if snr_ is not None else B.noise_sd(snr) / np.sqrt(B.inside.sum()) * np.sqrt(np.mean(B.wg**2)))
        g = [I.calibrate_gain(B, oo[1], np.r_[lphi, -3, 4, 6]) for B, oo in zip(bands, o)]
        c = np.array([np.sum(I.residual(np.r_[lphi, -3.0, d, 6.0], bands, o, g, sd_)**2) for d in D])
        return c - c[np.argmin(np.abs(D - 4.0))]
    c0 = curve(None)
    ax.plot(D, c0, color='k', lw=1.0, label='noise-free', zorder=4)
    for k in range(3):
        c = curve(snr)
        ax.plot(D, c, color=COL[k], lw=0.8, label='noisy realisations' if k == 0 else None)
        out.append((title, D[np.argmin(c)]))
    ax.axvline(4.0, color='tab:red', lw=0.6, ls=':')
    ax.axhline(0, color='0.6', lw=0.5)
    ax.set_yscale('symlog', linthresh=10, linscale=0.5); ax.set_ylim(-8, 1e4)
    ax.set_xlabel('Gas-layer thickness $d$ (m)')
    ax.set_title(title, loc='left', fontsize=8.5, weight='bold')
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
axs[0].set_ylabel(r'$\chi^2(d) - \chi^2(4\,\mathrm{m})$')
axs[0].legend(frameon=False, fontsize=6.5, loc='lower right')
fig.tight_layout()
fig.savefig('../figures/FS_misfit_d.pdf'); fig.savefig('../figures/FS_misfit_d.png', dpi=200)
for t, dm in out: print(t, 'minimum at d =', round(dm, 2))
