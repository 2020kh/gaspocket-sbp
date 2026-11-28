"""
eta_prior.py -- sediment viscosity eta as an unknown with a Gaussian prior on log10 eta.

eta and G both set the bubble damping/resonance and are ~0.995 correlated in the data
(exact CRB), so eta needs outside information (cores, laboratory, regional values).
  (1) noise-free inversions, theta = (phi, a, d, G, log10 eta), prior centred at
      eta = 2, 5 (true), 10 Pa s with sd 0.15, 0.3, 0.5 decades;
      reported: estimate - truth and the Laplace posterior sd (exact data Fisher
      information at ping SNR 30 dB + prior), i.e. is the truth inside the error bar?
  (2) the same with all 7 unknowns (+ attenuation scale, size width) for the
      sd = 0.3 priors;
  (3) Monte Carlo coverage at SNR 30 dB, prior eta = 10 +- 0.3 decade (wrong centre):
      fraction of realisations with |estimate - truth| < 2 posterior sd.
Writes ../figures/eta_prior.json and summary_eta_prior.txt.
"""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import sys, json, time
import numpy as np
from gaspocket import invert as I
import mc_extended as MX

SNR = 30.0
LE = np.log10(5.0)
TH5 = np.r_[-3.0, -3.0, 4.0, 6.0, LE]
NMC = int(sys.argv[1]) if len(sys.argv) > 1 else 30

def noise_free_obs(bands):
    rng = np.random.default_rng(0); obs, sds = [], []
    for B in bands:
        dg, ds, _ = B.observe(None, rng); obs.append((dg, ds))
        sds.append(B.noise_sd(SNR) / np.sqrt(B.inside.sum()) * np.sqrt(np.mean(B.wg**2)))
    return obs, sds

def post_sd(bands, th):
    """Laplace posterior sd at th for the current EXTRAS (sigma excluded when ~0)."""
    ss = [B.noise_sd(SNR) / np.sqrt(B.inside.sum()) for B in bands]
    sd0 = [s * np.sqrt(np.mean(B.wg**2)) for s, B in zip(ss, bands)]
    return np.sqrt(np.diag(I.posterior_cov(bands, th, sd0, [1, 1], ss)))

if __name__ == '__main__':
    bands = MX.make_bands(None)
    out, lines = {}, []
    def say(s):
        print(s, flush=True); lines.append(s)

    # ---------------- (1) 5 unknowns, noise-free, prior grid
    I.EXTRAS = ('leta',)
    obs, sds = noise_free_obs(bands)
    say('(1) theta = (phi, a, d, G, log10 eta); noise-free data (true eta = 5 Pa s);')
    say('    posterior sd at ping SNR 30 dB; z = (estimate - truth) / posterior sd')
    say(f'{"prior eta, sd (dec)":22s} {"dlog phi":>9s} {"dlog a":>8s} {"d-4":>7s} {"dlog G":>8s} {"eta est":>8s}'
        f'   {"post sd (phi, a, d, G, log eta)":>36s}   {"z (phi, a, G, eta)":>24s}')
    res1 = []
    for eta_p in (2.0, 5.0, 10.0):
        for sdp in (0.15, 0.3, 0.5):
            I.PRIOR = {'leta': (np.log10(eta_p), sdp)}
            s, g = I.invert(bands, obs, sds)
            b = s.x - TH5; ps = post_sd(bands, s.x); z = b / ps
            say(f'{eta_p:5.1f} Pa s, {sdp:4.2f}       {b[0]:+9.3f} {b[1]:+8.3f} {b[2]:+7.3f} {b[3]:+8.3f} {10**s.x[4]:8.2f}'
                f'   {" ".join(f"{v:6.3f}" for v in ps):>36s}   {" ".join(f"{z[k]:+5.1f}" for k in (0, 1, 3, 4)):>24s}')
            res1.append(dict(eta_prior=eta_p, sd_prior=sdp, theta=s.x.tolist(), post_sd=ps.tolist()))
    out['five_unknowns'] = res1

    # ---------------- (2) 7 unknowns, sd 0.3 priors
    I.EXTRAS = ('lk', 'sig', 'leta')
    say('\n(2) all 7 unknowns (+ log10 Kscl, sigma_ln), prior sd 0.3 decade, noise-free:')
    res2 = []
    for eta_p in (2.0, 5.0, 10.0):
        I.PRIOR = {'leta': (np.log10(eta_p), 0.3)}
        s, g = I.invert(bands, obs, sds)
        b = s.x[:4] - TH5[:4]
        say(f'  prior eta {eta_p:4.1f}:  dlog phi {b[0]:+.3f}  dlog a {b[1]:+.3f}  d-4 {b[2]:+.3f}  dlog G {b[3]:+.3f}'
            f'  Kscl {s.x[4]:+.3f}  sigma {s.x[5]:.3f}  eta {10**s.x[6]:.2f}  cost {s.cost:.2f}')
        res2.append(dict(eta_prior=eta_p, theta=s.x.tolist()))
    out['seven_unknowns'] = res2

    # ---------------- (3) Monte Carlo coverage, wrong prior centre
    I.EXTRAS = ('leta',); I.PRIOR = {'leta': (np.log10(10.0), 0.3)}
    rng = np.random.default_rng(5); Z = []; ests = []; t0 = time.time()
    for it in range(NMC):
        obs_n, sds_n = [], []
        for B in bands:
            dg, ds, sd = B.observe(SNR, rng); obs_n.append((dg, ds)); sds_n.append(sd)
        s, g = I.invert(bands, obs_n, sds_n)
        ps = post_sd(bands, s.x); Z.append((s.x - TH5) / ps); ests.append(s.x)
    Z = np.array(Z); ests = np.array(ests)
    ok = np.abs(ests[:, 2] - 4.0) < 0.5
    say(f'\n(3) Monte Carlo, ping SNR {SNR:.0f} dB, prior eta = 10 Pa s +- 0.3 decade (true 5), '
        f'{NMC} realisations [{time.time()-t0:.0f} s]')
    for k, nm in enumerate(I.names()):
        say(f'  {nm:10s} mean bias {ests[:, k].mean()-TH5[k]:+7.3f}  MC sd {ests[:, k].std():6.3f}  '
            f'within 2 post-sd: {np.mean(np.abs(Z[:, k]) < 2)*100:5.1f} %  (d-inliers {np.mean(np.abs(Z[ok, k]) < 2)*100:5.1f} %)')
    out['coverage'] = dict(est=ests.tolist(), z=Z.tolist())
    json.dump(out, open('../figures/eta_prior.json', 'w'), indent=1)
    open('../figures/summary_eta_prior.txt', 'w').write('\n'.join(lines) + '\n')
