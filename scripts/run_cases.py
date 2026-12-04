"""Baseline cases for the gas-pocket reflectivity model.  Run from the code folder.
Writes figures to ../figures and a numeric summary to ../figures/summary.txt."""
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
A = 1e-3                          # bubble radius (m)
PHIS = (1e-4, 1e-3, 1e-2)
COL = {0: '0.45', 1e-4: '#1f77b4', 1e-3: '#d62728', 1e-2: '#2ca02c'}
lab = lambda phi: 'no gas' if phi == 0 else r'$\phi_g$ = $10^{%d}$' % round(np.log10(phi))
lines = []
def say(s=''):
    print(s); lines.append(s)

# ------------------------------------------------------------ effective medium
f = np.logspace(np.log10(300), np.log10(40e3), 1500)
w0sq, b = M.bubble_params(f, A, P)
fr = f[np.argmin(np.abs(np.sqrt(w0sq) / (2 * np.pi) - f))]
pg = M.gas_pressure(P)
say(f'Pore pressure at gas top: {pg/1e6:.3f} MPa;  bubble radius {A*1e3:g} mm')
say(f'Bubble natural frequency in sediment (G = {P["G"]/1e6:g} MPa): {fr/1e3:.2f} kHz')
fm = np.sqrt(3 * P['gam'] * pg / P['rho2']) / (2 * np.pi * A)
say(f'  (Minnaert, free bubble: {fm/1e3:.2f} kHz)')
say(f'Damping at resonance delta = 2b/w0: {np.interp(fr, f, 2*b/np.sqrt(w0sq)):.3f}')

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
for phi in PHIS:
    k, _ = M.k_bubbly(f, phi, A, P)
    c = 2 * np.pi * f / k.real; att = 8.686 * k.imag
    ax[0].semilogx(f / 1e3, c, color=COL[phi], label=lab(phi))
    ax[1].loglog(f / 1e3, att, color=COL[phi], label=lab(phi))
    say(f'phi={phi:g}: c_g(1 kHz)={np.interp(1e3,f,c):6.0f} m/s, peak attenuation '
        f'{att.max():7.0f} dB/m at {f[np.argmax(att)]/1e3:5.2f} kHz, '
        f'att(15 kHz)={np.interp(15e3,f,att):6.1f} dB/m')
ks = M.k_lossy(f, P['c2'], P['K2'])
ax[1].loglog(f / 1e3, 8.686 * ks.imag, color=COL[0], ls='--', label='host sediment')
ax[0].axhline(P['c2'], color=COL[0], ls='--', lw=0.8)
for a_ in ax:
    a_.axvspan(2, 18, color='0.92', zorder=0); a_.axvline(fr / 1e3, color='k', ls=':', lw=0.8)
    a_.set_xlabel('Frequency (kHz)')
ax[0].set_ylabel('Phase speed (m/s)'); ax[1].set_ylabel('Attenuation (dB/m)')
ax[0].set_ylim(0, 2600); ax[0].legend(frameon=False, loc='upper left')
ax[1].legend(frameon=False, fontsize=7.5, loc='lower right')
for a_, t in zip(ax, ('(a)', '(b)')):
    a_.set_title(t, loc='left', fontsize=9, weight='bold')
fig.tight_layout(); fig.savefig(OUT + 'F1_effective_medium.pdf'); fig.savefig(OUT + 'F1_effective_medium.png', dpi=200)
plt.close(fig)

# ------------------------------------------------ reflection coefficients
f = np.linspace(200, 30e3, 3000)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
# (b): what the data carry -- gas-top coefficient recovered from the time-windowed
# gas-top echo of the synthetic trace (2-18 kHz pulse), divided by the source spectrum
# and by the two-way overburden transmission (seabed, layer 1/2 interface, absorption).
def overburden(fr, Pq):
    k = [M.k_water(fr, Pq), M.k_lossy(fr, Pq['c1'], Pq['K1']), M.k_lossy(fr, Pq['c2'], Pq['K2'])]
    Z = [Pq['rho0'] * 2*np.pi*fr / k[0], Pq['rho1'] * 2*np.pi*fr / k[1], Pq['rho2'] * 2*np.pi*fr / k[2]]
    r01 = (Z[1] - Z[0]) / (Z[1] + Z[0]); r12 = (Z[2] - Z[1]) / (Z[2] + Z[1])
    return ((1 - r01**2) * (1 - r12**2)
            * np.exp(2j * k[1] * Pq['h1'] + 2j * k[2] * Pq['h2']))
tg = M.interface_times(P)['gas_top']
for phi in PHIS:
    t, z = M.trace(phi, A, P, return_analytic=True)
    dt = t[1] - t[0]; N = len(t)
    win = np.zeros(N); m = (t > tg - 1.5e-3) & (t < tg + 2.5e-3)
    from scipy.signal.windows import tukey
    win[m] = tukey(m.sum(), 0.3)                        # flat top, 15% cosine edges
    fr = np.arange(N) / (N * dt)
    Xw = 0.5 * dt * N * np.fft.ifft(z * win)           # inverse of z = 2 sum X e^{-iwt} df
    band = (fr >= 2.5e3) & (fr <= 17.5e3)
    fb = fr[band]
    est = Xw[band] / (M.source_spectrum(fb, P) * overburden(fb, P))
    ax[1].plot(fb / 1e3, np.abs(est), color=COL[phi], lw=2.2, alpha=0.45)
    kg, rg = M.k_bubbly(fb, phi, A, P)
    k2 = M.k_lossy(fb, P['c2'], P['K2'])
    Z2, Zg = P['rho2'] * 2*np.pi*fb / k2, rg * 2*np.pi*fb / kg
    ex = (Zg - Z2) / (Zg + Z2)
    ax[1].plot(fb / 1e3, np.abs(ex), color=COL[phi], ls='--', lw=0.9, label=lab(phi))
    say(f'  windowed-echo estimate of |r_top|, phi={phi:g}: max deviation from exact '
        f'{np.max(np.abs(np.abs(est) - np.abs(ex))):.3f} over 2.5-17.5 kHz')
ax[1].plot([], [], color='0.3', lw=2.2, alpha=0.45, label='from synthetic echo')
ax[1].plot([], [], color='0.3', ls='--', lw=0.9, label='exact')
for phi in PHIS:
    kg, rg = M.k_bubbly(f, phi, A, P)
    k2 = M.k_lossy(f, P['c2'], P['K2'])
    Z2, Zg = P['rho2'] * 2*np.pi*f / k2, rg * 2*np.pi*f / kg
    rtop = (Zg - Z2) / (Zg + Z2)
    ax[0].plot(f / 1e3, np.abs(rtop), color=COL[phi], label=lab(phi))
    for fq in (1e3, 3e3, 10e3, 15e3):
        i = np.argmin(np.abs(f - fq))
        say(f'  phi={phi:g} f={fq/1e3:4.0f} kHz: r_top = {np.abs(rtop[i]):.3f} '
            f'(phase {np.degrees(np.angle(rtop[i])):6.1f} deg)')
ax[0].set_ylabel(r'$|r_{\rm top}|$ (layer 2 / gas)')
ax[1].set_ylabel(r'$|r_{\rm top}|$ recovered from the echo')
for a_, t in zip(ax, ('(a)', '(b)')):
    a_.axvspan(2, 18, color='0.92', zorder=0); a_.set_xlabel('Frequency (kHz)')
    a_.set_title(t, loc='left', fontsize=9, weight='bold'); a_.set_xlim(0, 30)
ax[0].set_ylim(0, 1); ax[1].set_ylim(0, 1)
ax[0].legend(frameon=False); ax[1].legend(frameon=False, fontsize=7, loc='center right')
fig.tight_layout(); fig.savefig(OUT + 'F2_reflection.pdf'); fig.savefig(OUT + 'F2_reflection.png', dpi=200)
plt.close(fig)

# ------------------------------------------------------- synthetic traces
BANDS = {'2-18 kHz (fc 10, BW 8)': dict(fc=10e3, BW=8e3),
         '1-6 kHz (fc 3.5, BW 3)': dict(fc=3.5e3, BW=3e3)}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True)
for j, (bname, bp) in enumerate(BANDS.items()):
    Pb = dict(P, **bp)
    say(f'\nBand {bname}:')
    ref = None
    for i, phi in enumerate((0.0,) + PHIS):
        t, x, env = M.trace(phi if phi else 0.0, A, Pb, gas=phi > 0)
        sel = t < 0.060
        if ref is None: ref = env[sel].max()            # seabed echo of no-gas trace
        tt = t[sel] * 1e3
        # two-way time -> depth below seabed using the gas-free velocities
        db = 20 * np.log10(np.maximum(env[sel] / ref, 1e-6))
        off = -i * 75
        ax[j].plot(np.maximum(db, -70) + off, tt, color=COL[phi], lw=0.9, label=lab(phi))
        ax[j].axvline(off, color='0.85', lw=0.5)
        tm = M.interface_times(Pb)
        def level(t0, half=0.6e-3):
            m = (t >= t0 - half) & (t <= t0 + half)
            return 20 * np.log10(env[m].max() / ref)
        kg = M.k_bubbly(np.array([bp['fc']]), phi, A, Pb)[0][0] if phi else None
        cg = 2*np.pi*bp['fc'] / kg.real if phi else P['c2']
        tb = tm['gas_top'] + 2 * P['d'] / cg
        say(f'  {"phi=%g" % phi:>10s}: seabed {level(0):6.1f} dB, L1/L2 {level(tm["L1L2"]):6.1f} dB, '
            f'gas top {level(tm["gas_top"]):6.1f} dB, gas base (t={tb*1e3:5.1f} ms) {level(tb):6.1f} dB')
    for name, tv in M.interface_times(Pb).items():
        ax[j].axhline(tv * 1e3, color='k', ls=':', lw=0.6)
        ax[j].text(-299, tv * 1e3 - 0.2, name.replace('_', ' '), fontsize=6.5, va='bottom')
    ax[j].set_title(('(a) ', '(b) ')[j] + bname, loc='left', fontsize=8.5, weight='bold')
    ax[j].set_xlabel('Envelope, dB re seabed echo (offset 75 dB per trace)', fontsize=7.5)
    ax[j].set_xlim(-300, 10); ax[j].set_xticks([])
ax[0].set_ylim(56, -2); ax[0].set_ylabel('Two-way time below seabed (ms)')
ax[1].legend(frameon=False, loc='lower right', fontsize=7.5)
fig.tight_layout(); fig.savefig(OUT + 'F3_traces.pdf'); fig.savefig(OUT + 'F3_traces.png', dpi=200)
plt.close(fig)

open(OUT + 'summary.txt', 'w').write('\n'.join(lines) + '\n')
