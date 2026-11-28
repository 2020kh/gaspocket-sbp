"""
robustness.py -- inversion under model errors (noise-free data, so the numbers are
pure biases; they are compared with the Monte Carlo noise spread at ping SNR 30 dB).

  A. overburden errors in the inversion model (layer stripping is imperfect):
     sound speed of layer 1 / 2 (+2 %, thickness scaled so the two-way times stay
     the same), density of layer 1 / 2 (+5 %), attenuation K1, K2 (x0.5, x2),
     substrate c4, rho4 (+5 %).
  B. wrong sediment viscosity eta (bubble damping) in the inversion model: 2 and 10 Pa s
     (true 5).
  C. bubble-size distribution in the data (lognormal in volume, median 1 mm,
     sigma_ln = 0.3, 0.6), total phi = 1e-3; inverted with single-size bubbles.
     Data = finite-pocket data + [1-D(distribution) - 1-D(single size)] on every ping,
     so the finite-pocket model error is kept.
Writes ../figures/robustness.json and summary_robustness.txt.
"""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import json, time
import numpy as np
from gaspocket import reflectivity as M
from gaspocket import invert as I
DATA = np.load('../figures/profiles_mult.npz')
TH_TRUE = np.array([-3.0, -3.0, 4.0, 6.0])
def mc30():
    """MC sd at ping SNR 30 dB from invert.py: all realisations for phi, a, G; d inliers."""
    e = np.array(json.load(open('../figures/inversion_results.json'))['snr30']['est'])
    hit = np.abs(e[:, 2] - 4.0) < 0.5
    return np.array([e[:, 0].std(), e[:, 1].std(), e[hit, 2].std(), e[:, 3].std()])
MC30 = mc30()

def lognormal(sig, dx=0.01, phi=1e-3, a50=1e-3):
    """Synthetic-data distribution, finer bins (0.01 in ln a) than the inversion model."""
    n = int(np.ceil(6 * sig / dx)) + 1
    x = np.linspace(-3, 3, n) * sig
    w = np.exp(-0.5 * (x / sig)**2); w /= w.sum()
    return phi * w, a50 * np.exp(x)

def run_case(p_model, dist=None):
    bands = [I.Band(n, DATA, p_model) for n in I.BANDS]
    if dist is not None:                           # modify the data, using the TRUE model
        for B in bands:
            m = B.model if p_model is I.P else I.IM.Model1D(B.f, dict(I.P, **I.BANDS[B.name]), beam=True)
            sc = B.F * np.exp(-2j * 2 * np.pi * B.f * B.p['H'] / B.p['c0']) * 2 * B.p['H']
            diff = sc * (m.spectrum(dist[0], dist[1], 4.0, 1e6) - m.spectrum(1e-3, 1e-3, 4.0, 1e6))
            B.X = B.X + diff[:, None]
    rng = np.random.default_rng(0)
    obs, sds = [], []
    for B in bands:
        dg, ds, _ = B.observe(None, rng); obs.append((dg, ds))
        sds.append(B.noise_sd(30) / np.sqrt(B.inside.sum()) * np.sqrt(np.mean(B.wg**2)))
    s, g = I.invert(bands, obs, sds)
    return s.x, float(s.cost), [complex(x) for x in g]

P = I.P
CASES = [('reference (no model error)', {}, None)]
for lay, (c, h) in {'1': ('c1', 'h1'), '2': ('c2', 'h2')}.items():
    CASES.append((f'c{lay} +2% (h{lay} +2%)', {c: P[c] * 1.02, h: P[h] * 1.02}, None))
for r in ('rho1', 'rho2'):
    CASES.append((f'{r} +5%', {r: P[r] * 1.05}, None))
for fac in (0.5, 2.0):
    CASES.append((f'K1, K2 x{fac:g}', {'K1': P['K1'] * fac, 'K2': P['K2'] * fac}, None))
CASES.append(('c4 +5%', {'c4': P['c4'] * 1.05}, None))
CASES.append(('rho4 +5%', {'rho4': P['rho4'] * 1.05}, None))
for eta in (2.0, 10.0):
    CASES.append((f'eta = {eta:g} Pa s (true 5)', {'eta': eta}, None))
for sig in (0.3, 0.6):
    CASES.append((f'size distribution, sigma_ln = {sig}', {}, lognormal(sig)))

def true_extras(lab, ov, dist):
    """Values of the extra unknowns that would make the inversion model exact."""
    t = {'lk': 0.0, 'sig': 0.0}
    if 'K1' in ov: t['lk'] = -np.log10(ov['K1'] / P['K1'])
    if dist is not None: t['sig'] = float(lab.split('=')[-1])
    return t

if __name__ == '__main__':
    import sys
    # usage: python robustness.py [lk] [sig] [--only K|dist]
    I.EXTRAS = tuple(a for a in sys.argv[1:] if a in ('lk', 'sig'))
    only = sys.argv[sys.argv.index('--only') + 1] if '--only' in sys.argv else None
    tag = '_' + '_'.join(I.EXTRAS) if I.EXTRAS else ''
    out, lines = {}, []
    def say(s):
        print(s, flush=True); lines.append(s)
    say(f'Noise-free inversion with model errors; free extra unknowns: {I.EXTRAS or "none"}')
    say('bias = estimate - truth; second block in units of the MC sd at SNR 30 (4-parameter inversion)')
    say(f'{"case":38s} {"dlog phi":>9s} {"dlog a":>8s} {"d-4 (m)":>8s} {"dlog G":>8s}   '
        f'{"in MC-sd units (phi, a, d, G)":>30s}  {"extras: est (true)":>24s}  cost')
    for lab, ov, dist in CASES:
        if only == 'K' and 'K1' not in ov: continue
        if only == 'dist' and dist is None: continue
        t0 = time.time()
        pm = dict(P, **ov)
        x, cost, g = run_case(pm if ov else P, dist)
        b = x[:4] - TH_TRUE
        te = true_extras(lab, ov, dist)
        ex = '  '.join(f'{e}={x[4+i]:+.3f}({te[e]:+.3f})' for i, e in enumerate(I.EXTRAS))
        say(f'{lab:38s} {b[0]:+9.3f} {b[1]:+8.3f} {b[2]:+8.3f} {b[3]:+8.3f}   '
            f'{" ".join(f"{v:+6.1f}" for v in b / MC30):>30s}  {ex:>24s}  {cost:8.1f}   [{time.time()-t0:.0f} s]')
        out[lab] = dict(theta=x.tolist(), bias=b.tolist(), cost=cost, gain_abs=[abs(v) for v in g],
                        extras=list(I.EXTRAS), true_extras=te)
    sfx = tag + (f'_{only}' if only else '')
    json.dump(out, open(f'../figures/robustness{sfx}.json', 'w'), indent=1)
    open(f'../figures/summary_robustness{sfx}.txt', 'w').write('\n'.join(lines) + '\n')
