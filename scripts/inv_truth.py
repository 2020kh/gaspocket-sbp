"""Inversion over the parameter range: the 4-unknown inversion of invert.py applied to
data generated at other truth points (gen_truth.py) and to the reference data.
The gas window is widened to 16-60 ms for every case (at phi = 1e-2 the gas-base echo
arrives at 43 ms, too close to the 45 ms end of the reference window).
Per case: noise-free fit, Monte Carlo at ping SNR 30 and 40 dB, exact CRB, the
combination log10(phi/a^2), d hit rate and the pocket radius (1-6 kHz).
Usage: python inv_truth.py <case|ref> [NMC]  -> ../figures/truth/inv_<case>.json, .txt
"""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import sys, json, time
import numpy as np
from gaspocket import invert as I
I.GAS_WIN = (16e-3, 60e-3)
case = sys.argv[1]
NMC = int(sys.argv[2]) if len(sys.argv) > 2 else 30
fn = '../figures/profiles_mult.npz' if case == 'ref' else f'../figures/truth/profiles_{case}.npz'
data = np.load(fn)
phi, a = (1e-3, 1e-3) if case == 'ref' else (float(data['phi']), float(data['a']))
bands = [I.Band(n, data, I.P) for n in I.BANDS]
th_true = np.array([np.log10(phi), np.log10(a), 4.0, 6.0])
cvec = np.array([1.0, -2.0, 0.0, 0.0])            # log10(phi / a^2)
rng = np.random.default_rng(11)
lines, out = [], dict(case=case, phi=phi, a=a, truth=th_true.tolist())
def say(s):
    print(s, flush=True); lines.append(s)

obs, sds = [], []
for B in bands:
    dg, ds, _ = B.observe(None, rng); obs.append((dg, ds))
    sds.append(B.noise_sd(30) / np.sqrt(B.inside.sum()) * np.sqrt(np.mean(B.wg**2)))
t0 = time.time(); s, g = I.invert(bands, obs, sds); b = s.x - th_true
say(f'case {case}: true phi {phi:g}, a {a*1e3:g} mm, d 4 m, G 1e6 Pa; gas window 16-60 ms')
say(f'  noise-free: dlog phi {b[0]:+.3f}  dlog a {b[1]:+.3f}  d-4 {b[2]:+.3f}  dlog G {b[3]:+.3f}'
    f'  dlog(phi/a^2) {cvec @ b:+.4f}  [{time.time()-t0:.0f} s]')
out['noise_free'] = s.x.tolist()

for snr in (30.0, 40.0):
    ests, rad = [], []
    for it in range(NMC):
        o, sd_ = [], []
        for B in bands:
            dg, ds, sd = B.observe(snr, rng); o.append((dg, ds)); sd_.append(sd)
        s, g = I.invert(bands, o, sd_); ests.append(s.x)
        rad.append(I.radius_from_profile(bands[1], snr, rng))
    ests = np.array(ests); rad = np.array(rad)
    ss = [B.noise_sd(snr) / np.sqrt(B.inside.sum()) for B in bands]
    C, _ = I.crb_full(bands, th_true, sd_, g, ss)
    hit = np.abs(ests[:, 2] - 4.0) < 0.5
    say(f'  ping SNR {snr:.0f} dB, {NMC} realisations; d within 0.5 m: {hit.sum()}/{NMC}')
    for k, nm in enumerate(I.NAMES):
        e = ests[hit, k] if hit.sum() > 2 else ests[:, k]
        say(f'    {nm:10s} bias {e.mean()-th_true[k]:+7.3f}  MC sd {e.std():6.3f}  CRB sd {np.sqrt(C[k, k]):6.3f}'
            f'   (all: bias {ests[:, k].mean()-th_true[k]:+7.3f}, sd {ests[:, k].std():6.3f})')
    q = ests @ cvec; qt = cvec @ th_true
    say(f'    log(phi/a2) bias {q.mean()-qt:+7.4f}  MC sd {q.std():6.4f}  CRB sd {np.sqrt(cvec @ C @ cvec):6.4f}')
    ok = np.isfinite(rad)
    say(f'    radius (1-6 kHz) {np.nanmean(rad):6.2f} +- {np.nanstd(rad):4.2f} m (true 25; {ok.sum()}/{NMC} picked)')
    out[f'snr{snr:.0f}'] = dict(est=ests.tolist(), crb=C.tolist(), radius=rad.tolist())
json.dump(out, open(f'../figures/truth/inv_{case}.json', 'w'), indent=1)
open(f'../figures/truth/inv_{case}.txt', 'w').write('\n'.join(lines) + '\n')
