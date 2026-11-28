"""
mc_extended.py -- price of the extra unknowns (overburden attenuation scale, bubble-size
width): Monte Carlo at ping SNR 30 dB with theta = (phi, a, d, G, log10 Kscl, sigma_ln)
  (i)  on the reference data (single-size bubbles, correct overburden),
  (ii) on data with a lognormal size distribution, sigma_ln = 0.3,
and the exact Cramer-Rao bound of the 6-parameter problem for case (ii)
(at sigma = 0 the bound is singular: sigma enters only quadratically).
Writes ../figures/mc_extended.json and summary_mc_extended.txt.
"""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import sys, json, time
import numpy as np
from gaspocket import invert as I
import robustness as RB

I.EXTRAS = ('lk', 'sig')
NMC = int(sys.argv[1]) if len(sys.argv) > 1 else 25
SNR = 30.0
MC4 = RB.MC30

def make_bands(dist):
    bands = [I.Band(n, RB.DATA, I.P) for n in I.BANDS]
    if dist is not None:
        for B in bands:
            sc = B.F * np.exp(-2j * 2 * np.pi * B.f * B.p['H'] / B.p['c0']) * 2 * B.p['H']
            B.X = B.X + (sc * (B.model.spectrum(dist[0], dist[1], 4.0, 1e6)
                               - B.model.spectrum(1e-3, 1e-3, 4.0, 1e6)))[:, None]
    return bands

if __name__ == '__main__':
    rng = np.random.default_rng(11)
    out, lines = {}, []
    def say(s):
        print(s, flush=True); lines.append(s)
    for lab, dist, sig_true in (('reference data', None, 0.0),
                                ('size distribution sigma_ln = 0.3', RB.lognormal(0.3), 0.3)):
        bands = make_bands(dist)
        th_true = np.r_[RB.TH_TRUE, 0.0, sig_true]
        ests = []; t0 = time.time()
        for it in range(NMC):
            obs, sds = [], []
            for B in bands:
                dg, ds, sd = B.observe(SNR, rng); obs.append((dg, ds)); sds.append(sd)
            s, g = I.invert(bands, obs, sds); ests.append(s.x)
        ests = np.array(ests)
        say(f'\n{lab}: 6-parameter inversion, ping SNR {SNR:.0f} dB, {NMC} realisations '
            f'[{time.time()-t0:.0f} s]')
        crb = None
        if sig_true > 0:
            ss = [B.noise_sd(SNR) / np.sqrt(B.inside.sum()) for B in bands]
            sd0 = [s_ * np.sqrt(np.mean(B.wg**2)) for s_, B in zip(ss, bands)]
            crb, _ = I.crb_full(bands, th_true, sd0, [1, 1], ss)
        ok = np.abs(ests[:, 2] - 4.0) < 0.5
        for k, nm in enumerate(I.names()):
            e = ests[:, k]
            ref = f'  (4-par MC sd {MC4[k]:.3f})' if k < 4 else ''
            cr = f'  CRB sd {np.sqrt(crb[k, k]):.3f}' if crb is not None else ''
            say(f'  {nm:11s} true {th_true[k]:7.3f}  mean {e.mean():7.3f}  bias {e.mean()-th_true[k]:+7.3f}  '
                f'MC sd {e.std():6.3f}  (d-inliers {e[ok].std():6.3f}){cr}{ref}')
        say(f'  d within 0.5 m of truth: {ok.sum()}/{NMC}')
        out[lab] = dict(est=ests.tolist(), true=th_true.tolist(),
                        crb=None if crb is None else crb.tolist())
    json.dump(out, open('../figures/mc_extended.json', 'w'), indent=1)
    open('../figures/summary_mc_extended.txt', 'w').write('\n'.join(lines) + '\n')
