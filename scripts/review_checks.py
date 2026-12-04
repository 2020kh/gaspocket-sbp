"""
review_checks.py -- additional analyses requested in the review of draft 1 (2026-11-28).
Usage: python review_checks.py <part>   with part in
  fim     Fisher information with log10(eta) free at all truth points: eigen-decomposition,
          multiple correlation of eta with (phi, a, G), bound of log(phi/a^2)       [R3, R2]
  decomp  noise-free bias split by model simplification: exact laterally uniform data
          (all multiples, oblique incidence) / finite pocket primaries / full            [R5]
  phi2    phi = 1e-2: 30 realisations at 40 dB, found vs truth-started cost; profile
          misfit (phi, a, G re-fitted) at fixed d                                         [R9]
  search  reference data, 20 and 30 dB: d hits for n_dmin = 2, 4, 8 and search vs
          information failure (found cost vs truth-started cost)                          [R7]
  radius  origin of the +0.6 m radius offset (picker variants, primaries vs multiples)    [R4]
  beam    product directivity vs product x end-fire (Westervelt) factor                   [R6]
Writes ../figures/review/<part>.txt (and .json where useful).
"""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import sys, json, os, time
import numpy as np
from scipy.optimize import least_squares
from gaspocket import invert as I
from gaspocket import reflectivity as M
from gaspocket import edges as E
OUT = '../figures/review/'; os.makedirs(OUT, exist_ok=True)
part = sys.argv[1]
lines = []
def say(s=''):
    print(s, flush=True); lines.append(s)

def bands_for(fn, win):
    I.GAS_WIN = win
    data = np.load(fn)
    return [I.Band(n, data, I.P) for n in I.BANDS]

def sds_at(bands, snr):
    ss = [B.noise_sd(snr) / np.sqrt(B.inside.sum()) for B in bands]
    return ss, [s * np.sqrt(np.mean(B.wg**2)) for s, B in zip(ss, bands)]

CASES = [('reference', '../figures/profiles_mult.npz', (16e-3, 45e-3), -3.0, -3.0),
         ('phi 1e-4', '../figures/truth/profiles_phi1e-4.npz', (16e-3, 60e-3), -4.0, -3.0),
         ('phi 1e-2', '../figures/truth/profiles_phi1e-2.npz', (16e-3, 60e-3), -2.0, -3.0),
         ('a 0.5 mm', '../figures/truth/profiles_a0.5mm.npz', (16e-3, 60e-3), -3.0, np.log10(5e-4)),
         ('a 2 mm', '../figures/truth/profiles_a2mm.npz', (16e-3, 60e-3), -3.0, np.log10(2e-3))]
LE = np.log10(5.0)

# ----------------------------------------------------------------------------- fim
if part == 'fim':
    I.EXTRAS = ('leta',); I.PRIOR = {}
    res = {}
    for name, fn, win, lphi, la in CASES:
        bands = bands_for(fn, win)
        th = np.r_[lphi, la, 4.0, 6.0, LE]
        ss, sd0 = sds_at(bands, 30.0)
        C, _ = I.crb_full(bands, th, sd0, [1, 1], ss)
        F = np.linalg.inv(C)
        R2 = 1 - 1 / (F[4, 4] * C[4, 4])                     # multiple correlation^2 of eta
        corr = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
        w, V = np.linalg.eigh(F)
        v = V[:, 0] * np.sign(V[4, 0])
        cv = np.array([1.0, -2.0, 0, 0, 0])
        # same with eta known (4 unknowns)
        I.EXTRAS = (); C4, _ = I.crb_full(bands, th[:4], sd0, [1, 1], ss); I.EXTRAS = ('leta',)
        F4 = np.linalg.inv(C4); w4 = np.linalg.eigvalsh(F4)
        say(f'{name}: sd log eta {np.sqrt(C[4,4]):.3f} dec; multiple correlation of log eta with '
            f'(phi, a, d, G) R = {np.sqrt(R2):.4f}; corr(eta, phi, a, G) = '
            f'{corr[4,0]:+.3f} {corr[4,1]:+.3f} {corr[4,3]:+.3f}')
        say(f'   eigenvalues of F (units dec, m): {" ".join(f"{x:.3g}" for x in w)}; condition {w[-1]/w[0]:.3g}'
            f'  (eta known: condition {w4[-1]/w4[0]:.3g})')
        say(f'   weakest direction (log phi, log a, d, log G, log eta) = '
            f'({" ".join(f"{x:+.3f}" for x in v)}); its sd {1/np.sqrt(w[0]):.3f}')
        say(f'   sd log(phi/a^2): eta known {np.sqrt(cv[:4] @ C4 @ cv[:4]):.4f}, eta free {np.sqrt(cv @ C @ cv):.4f};'
            f'  sd log phi: {np.sqrt(C4[0,0]):.3f} -> {np.sqrt(C[0,0]):.3f}')
        res[name] = dict(C=C.tolist(), C4=C4.tolist(), eig=w.tolist(), vec=v.tolist())
    # all seven unknowns, evaluated at sigma = 0.3 (the bound is singular at sigma = 0)
    sys.argv = sys.argv[:1]                    # mc_extended reads argv[1] at import
    import mc_extended as MX, robustness as RB
    I.GAS_WIN = (16e-3, 45e-3)
    bands = MX.make_bands(RB.lognormal(0.3))
    cv = np.array([1.0, -2.0, 0, 0, 0, 0, 0])
    for ex in (('lk', 'sig'), ('lk', 'sig', 'leta')):
        I.EXTRAS = ex
        th = np.r_[-3.0, -3.0, 4.0, 6.0, 0.0, 0.3, LE][:4 + len(ex)]
        ss, sd0 = sds_at(bands, 30.0)
        C, _ = I.crb_full(bands, th, sd0, [1, 1], ss)
        c = cv[:len(th)]
        say(f'sigma = 0.3 data, unknowns {4+len(ex)} {ex}: sd log phi {np.sqrt(C[0,0]):.3f}, log a {np.sqrt(C[1,1]):.3f}, '
            f'd {np.sqrt(C[2,2]):.3f}, log(phi/a^2) {np.sqrt(c @ C @ c):.4f}')
    json.dump(res, open(OUT + 'fim.json', 'w'), indent=1)

# -------------------------------------------------------------------------- decomp
elif part == 'decomp':
    I.EXTRAS = ()
    ref = np.load('../figures/profiles_mult.npz')
    prim = np.load('../figures/profiles_prim.npz')
    # (i) laterally uniform, exact wavenumber integral with beam (all multiples, oblique)
    uni = {'xs': ref['xs']}
    t0 = time.time()
    for name, bp in I.BANDS.items():
        Pb = dict(I.P, **bp)
        sig = Pb['BW'] / (2 * np.sqrt(2 * np.log(2)))
        f = np.arange(I.DF, Pb['fc'] + 3.72 * sig + I.DF / 2, I.DF)
        f = f[M.source_spectrum(f, Pb) > 1e-4]
        p1 = E.dwi_point(f, E.R_seabed_fun(1e-3, 1e-3, Pb, True), Pb, beam=True)
        t, z = E.section(f, p1, np.zeros((len(f), len(ref['xs']))), Pb)
        uni[f'{name}_t'] = t; uni[f'{name}_z'] = z
    say(f'laterally uniform exact data computed [{time.time()-t0:.0f} s]')
    prim2 = {'xs': prim['xs']}
    for name in I.BANDS:
        prim2[f'{name}_t'] = prim[f'{name}_beam_t']; prim2[f'{name}_z'] = prim[f'{name}_beam_z']
    th = np.array([-3.0, -3.0, 4.0, 6.0])
    I.GAS_WIN = (16e-3, 45e-3)
    for lab, data in (('exact, laterally uniform (oblique rays, all multiples)', uni),
                      ('finite pocket, primaries only', prim2),
                      ('finite pocket with multiples (the data of the paper)', ref)):
        bands = [I.Band(n, data, I.P) for n in I.BANDS]
        rng = np.random.default_rng(0); obs = []
        for B in bands:
            dg, ds, _ = B.observe(None, rng); obs.append((dg, ds))
        ss, sd30 = sds_at(bands, 30.0); _, sd40 = sds_at(bands, 40.0)
        s, g = I.invert(bands, obs, sd30)
        C40, _ = I.crb_full(bands, th, sd40, g, sds_at(bands, 40.0)[0])
        b = s.x - th; z = b / np.sqrt(np.diag(C40))
        say(f'{lab}:\n   bias (log phi, log a, d, log G) = {" ".join(f"{x:+.4f}" for x in b)};'
            f'  in units of the 40 dB bound: {" ".join(f"{x:+.2f}" for x in z)}; cost at 30 dB {s.cost:.2f}')

# ---------------------------------------------------------------------------- phi2
elif part == 'phi2':
    I.EXTRAS = ()
    bands = bands_for('../figures/truth/profiles_phi1e-2.npz', (16e-3, 60e-3))
    th = np.array([-2.0, -3.0, 4.0, 6.0]); lo, hi = I.bounds()
    xs = np.array([0.3, 0.2, 0.05, 0.3])
    # profile misfit, noise-free, noise level of 40 dB
    rng = np.random.default_rng(0); obs = []
    for B in bands:
        dg, ds, _ = B.observe(None, rng); obs.append((dg, ds))
    _, sd40 = sds_at(bands, 40.0)
    g = [I.calibrate_gain(B, o[1], th) for B, o in zip(bands, obs)]
    base = least_squares(I.residual, th, args=(bands, obs, g, sd40), bounds=(lo, hi), x_scale=xs, diff_step=1e-4)
    say(f'noise-free, 40 dB noise units: free fit d = {base.x[2]:.3f}, chi2 = {2*base.cost:.3f}')
    for dfix in (2.0, 3.0, 5.0, 6.0, 8.0, 12.0):
        r = lambda t: I.residual(np.r_[t[0], t[1], dfix, t[2]], bands, obs, g, sd40)
        s = least_squares(r, th[[0, 1, 3]], bounds=(lo[[0, 1, 3]], hi[[0, 1, 3]]), x_scale=xs[[0, 1, 3]], diff_step=1e-4)
        say(f'   d fixed at {dfix:5.1f} m: profile chi2 - chi2(free) = {2*(s.cost-base.cost):8.3f}'
            f'   (phi, a, G re-fitted: {" ".join(f"{x:+.3f}" for x in s.x - th[[0,1,3]])})')
    # 30 realisations at 40 dB
    rng = np.random.default_rng(21); rows = []
    for it in range(30):
        o, sd_ = [], []
        for B in bands:
            dg, ds, sd = B.observe(40.0, rng); o.append((dg, ds)); sd_.append(sd)
        s, g = I.invert(bands, o, sd_)
        st = least_squares(I.rpost, th, args=(bands, o, g, sd_), bounds=(lo, hi), x_scale=xs, diff_step=1e-4, max_nfev=400)
        rows.append((s.x[2], st.x[2], s.cost, st.cost))
    rows = np.array(rows); miss = np.abs(rows[:, 0] - 4) >= 0.5
    dc = rows[:, 2] - rows[:, 3]
    say(f'\n40 dB, 30 realisations: d found {np.sum(~miss)}/30; among the {miss.sum()} misses the found solution '
        f'has cost <= truth-started cost in {np.sum(dc[miss] <= 1e-6)} cases')
    say(f'   cost(found) - cost(truth-started) over misses: min {dc[miss].min():+.2f}, median {np.median(dc[miss]):+.2f}, '
        f'max {dc[miss].max():+.2f}  (cost = chi2/2; residuals {2*len(bands[0].f[bands[0].use])+2*len(bands[1].f[bands[1].use])})')
    say(f'   found d over misses: {np.round(np.sort(rows[miss, 0]), 2).tolist()}')

# -------------------------------------------------------------------------- search
elif part == 'search':
    I.EXTRAS = ()
    bands = bands_for('../figures/profiles_mult.npz', (16e-3, 45e-3))
    th = np.array([-3.0, -3.0, 4.0, 6.0]); lo, hi = I.bounds(); xs = np.array([0.3, 0.2, 0.05, 0.3])
    for snr, n in ((20.0, 25), (30.0, 30)):
        rng = np.random.default_rng(int(snr)); hits = {2: 0, 4: 0, 8: 0}; info = search = 0; dcs = []
        for it in range(n):
            o, sd_ = [], []
            for B in bands:
                dg, ds, sd = B.observe(snr, rng); o.append((dg, ds)); sd_.append(sd)
            sol = {}
            for nd in (2, 4, 8):
                s, g = I.invert(bands, o, sd_, n_dmin=nd); sol[nd] = s
                hits[nd] += abs(s.x[2] - 4) < 0.5
            s = sol[4]
            if abs(s.x[2] - 4) >= 0.5:
                st = least_squares(I.rpost, th, args=(bands, o, g, sd_), bounds=(lo, hi), x_scale=xs, diff_step=1e-4, max_nfev=400)
                dc = s.cost - st.cost; dcs.append(dc)
                if dc <= 1e-6: info += 1
                else: search += 1
        say(f'ping SNR {snr:.0f} dB, {n} realisations: d found with n_dmin = 2: {hits[2]}, 4: {hits[4]}, 8: {hits[8]}')
        say(f'   misses with n_dmin = 4: {info + search}; found solution fits at least as well as the truth-started fit '
            f'(information limit) in {info}, worse (search failure) in {search}')
        if dcs: say(f'   cost(found) - cost(truth-started): {" ".join(f"{x:+.1f}" for x in sorted(dcs))}')

# -------------------------------------------------------------------------- radius
elif part == 'radius':
    I.GAS_WIN = (16e-3, 45e-3)
    prim = np.load('../figures/profiles_prim.npz')
    prim2 = {'xs': prim['xs']}
    for name in I.BANDS:
        prim2[f'{name}_t'] = prim[f'{name}_beam_t']; prim2[f'{name}_z'] = prim[f'{name}_beam_z']
    tg = M.interface_times(I.P)['gas_top']
    def pick(B, kind, nsm, half=0.6e-3):
        z = B.to_time(B.X)
        m = (B.t > tg - half) & (B.t < tg + half)
        if kind == 'energy': e = 10 * np.log10(np.sum(np.abs(z[m])**2, axis=0))
        else: e = 20 * np.log10(np.abs(z[m]).max(axis=0))
        e = 10 * np.log10(np.convolve(10**(e / 10), np.ones(nsm) / nsm, mode='same')) if nsm > 1 else e
        lev = np.median(e[B.inside]) - 6.0; xs_ = B.xs; out = []
        for side in (1, -1):
            idx = np.argsort(side * xs_); idx = idx[side * xs_[idx] >= 0]; a = e[idx]; x = xs_[idx]
            k = np.nonzero(a < lev)[0][0]
            out.append(abs(x[k - 1] + (lev - a[k - 1]) * (x[k] - x[k - 1]) / (a[k] - a[k - 1])))
        return np.mean(out)
    for lab, data in (('primaries', prim2), ('with multiples', np.load('../figures/profiles_mult.npz'))):
        for bn in I.BANDS:
            B = I.Band(bn, data, I.P)
            say(f'{lab:15s} {bn}: peak amplitude, no smoothing {pick(B, "peak", 1):6.2f} m | '
                f'window energy, no smoothing {pick(B, "energy", 1):6.2f} m | energy, 5-ping smoothing {pick(B, "energy", 5):6.2f} m'
                f' | energy, window +-0.3 ms {pick(B, "energy", 1, 0.3e-3):6.2f} m')

# ---------------------------------------------------------------------------- beam
elif part == 'beam':
    P = M.PAR
    fm = 0.5 * (P['f1'] + P['f2'])
    k1 = 2 * np.pi * fm / P['c0']
    R0 = k1 * P['a_tr']**2 / 2                               # Rayleigh distance of the primaries
    alpha = M.fg_absorption(np.array([fm / 1e3]), P['T'], P['S'])[0] / 1000 / 8.686   # Np/m
    say(f'primaries: Rayleigh distance {R0:.2f} m, absorption {alpha*8.686*1000:.1f} dB/km '
        f'(absorption length 1/(2 alpha) = {1/(2*alpha):.0f} m) -> Rayleigh-limited interaction')
    th = np.radians(np.linspace(0, 6, 6001)); s = np.sin(th)
    Bp = np.abs(M.beam(s, P))
    for fd in (1e3, 3.5e3, 10e3, 18e3):
        kd = 2 * np.pi * fd / P['c0']
        for L, lab in ((R0, 'L = R0'), (1 / (2 * alpha), 'L = 1/(2 alpha)')):
            W = 1 / np.sqrt(1 + (2 * kd * L * np.sin(th / 2)**2)**2)
            main = Bp > 0.1                                  # main lobe above -20 dB
            dev = np.max(np.abs(20 * np.log10(W[main])))
            say(f'   f = {fd/1e3:5.1f} kHz, {lab:16s}: end-fire factor within the -20 dB main lobe '
                f'(half-angle {np.degrees(th[main].max()):.2f} deg) changes the pattern by at most {dev:.2f} dB')

open(OUT + f'{part}.txt', 'w').write('\n'.join(lines) + '\n')
