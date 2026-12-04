"""Figures F6 (sections, primaries vs with multiples) and F7 (centre trace) and the
table of arrivals created by multiples, from profiles.npz and profiles_mult.npz.
Called at the end of run_profiles_mult.py; can be rerun on its own."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gaspocket import reflectivity as M
plt.rcParams.update({'font.size': 8.5, 'axes.linewidth': 0.7, 'font.family': 'serif',
                     'mathtext.fontset': 'dejavuserif'})
OUT = '../figures/'
BANDS = ('2-18 kHz', '1-6 kHz')
B_R = 25.0

def ordered(t, z):
    """Unwrap negative (wrapped) times and sort, so traces plot as single-valued curves."""
    T = t[-1] + (t[1] - t[0])                     # record length 1/df (80 ms)
    tt = np.where(t > T - 5e-3, t - T, t)          # only the pulse's leading edge wraps
    k = np.argsort(tt)
    return tt[k], z[k]

def main():
    prim = np.load(OUT + 'profiles_prim.npz'); mult = np.load(OUT + 'profiles_mult.npz')
    XS = mult['xs']; P = dict(M.PAR)
    res = {b: ordered(mult[f'{b}_t'], mult[f'{b}_z']) for b in BANDS}
    pri = {b: ordered(prim[f'{b}_beam_t'], prim[f'{b}_beam_z']) for b in BANDS}
    lines = []

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.2), sharex=True, sharey=True)
    for i, band in enumerate(BANDS):
        tr, zr = res[band]; ref = np.abs(zr[(tr > -1e-3) & (tr < 0.06)]).max()
        for j, (lab, (t, z)) in enumerate((('primaries only', pri[band]), ('with multiples', res[band]))):
            sel = (t > -1e-3) & (t < 0.060)
            db = 20 * np.log10(np.maximum(np.abs(z[sel]) / ref, 1e-8))
            ax = axs[i, j]
            im = ax.pcolormesh(XS, t[sel] * 1e3, db, vmin=-70, vmax=0, cmap='Greys',
                               shading='nearest', rasterized=True)
            for xb in (-B_R, B_R):
                ax.axvline(xb, color='tab:red', lw=0.6, ls='--')
            ax.set_title(f'({"abcd"[2*i+j]}) {band}, {lab}', loc='left', fontsize=8.5, weight='bold')
            if i == 1: ax.set_xlabel('Ship position x (m)')
            if j == 0: ax.set_ylabel('Two-way time below seabed (ms)')
    axs[0, 0].set_ylim(58, -1)
    cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.02); cb.set_label('Envelope (dB re maximum)')
    fig.savefig(OUT + 'F6_sections_multiples.pdf', bbox_inches='tight', dpi=300)
    fig.savefig(OUT + 'F6_sections_multiples.png', dpi=200, bbox_inches='tight'); plt.close(fig)

    tm = M.interface_times(P)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    ic = int(np.argmin(np.abs(XS)))
    for i, band in enumerate(BANDS):
        t, z = res[band]; tp, zp = pri[band]
        ref = np.abs(z[:, ic]).max()
        for tt, zz, lab, st in ((tp, zp, 'primaries only', '--'), (t, z, 'with multiples', '-')):
            sel = (tt > -1e-3) & (tt < 0.060)
            axs[i].plot(20 * np.log10(np.maximum(np.abs(zz[sel, ic]) / ref, 1e-8)), tt[sel] * 1e3,
                        ls=st, lw=0.8 if st == '-' else 1.1, color='k' if st == '-' else 'tab:orange',
                        label=lab, zorder=3 if st == '--' else 2)
        axs[i].set_xlim(-90, 3); axs[i].set_ylim(58, -1)
        axs[i].set_xlabel('Envelope at x = 0 (dB re seabed echo)')
        axs[i].set_title(f'({"ab"[i]}) {band}', loc='left', fontsize=8.5, weight='bold')
        sel = (t > -1e-3) & (t < 0.060)
        e1 = np.abs(z[sel, ic]) / ref; e0 = np.interp(t[sel], tp, np.abs(zp[:, ic])) / ref
        new = 20 * np.log10(np.maximum(e1, 1e-9)) - 20 * np.log10(np.maximum(e0, 1e-9))
        pk = [k for k in range(1, sel.sum() - 1) if e1[k] > e1[k-1] and e1[k] >= e1[k+1]
              and 20 * np.log10(e1[k]) > -60 and new[k] > 10]
        lines.append(f'{band}: arrivals created by multiples at x = 0 (> -60 dB):')
        for k in pk:
            lines.append(f'    t = {t[sel][k]*1e3:6.2f} ms   {20*np.log10(e1[k]):6.1f} dB re seabed')
        for name, tv in tm.items():
            axs[i].axhline(tv * 1e3, color='0.7', lw=0.5, ls=':')
    axs[0].set_ylabel('Two-way time below seabed (ms)')
    axs[0].legend(frameon=False, fontsize=7.5, loc='lower left')
    fig.tight_layout(); fig.savefig(OUT + 'F7_trace_centre.pdf'); fig.savefig(OUT + 'F7_trace_centre.png', dpi=200)
    plt.close(fig)
    return lines

if __name__ == '__main__':
    ls = main(); print('\n'.join(ls))
