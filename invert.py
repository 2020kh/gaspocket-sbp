"""
invert.py -- inversion of synthetic parametric sub-bottom-profiler profiles for the
gas pocket.

Data   : profiles_mult.npz (finite pocket, Kirchhoff + multiples, parametric beam),
         two bands, plus independent complex Gaussian noise on every ping.
Stage 1: overburden (layer 1, layer 2) taken as known from layer stripping of the
         seabed and layer-1/2 echoes (tested with deliberate errors).
Stage 2: horizontally stack the pings above the pocket interior, window the gas part
         of the trace (16-45 ms below the seabed: gas top, gas base, gas multiples),
         and fit its complex spectrum in both bands with the 1-D ray model
         (invmodel.Model1D) for theta = (log10 phi, log10 a, d, log10 G):
         coarse grid search followed by Levenberg-Marquardt from the best nodes.
         The instrument gain of each band is calibrated on the seabed echo.
Stage 3: pocket radius from the -6 dB points of the gas-top amplitude along the profile.
Uncertainty: Monte Carlo over noise realisations and the Cramer-Rao bound.
"""
import time, json
import numpy as np
from scipy.optimize import least_squares
from scipy.signal.windows import tukey
from scipy.ndimage import median_filter
from . import reflectivity as M
from . import edges as E
from . import invmodel as IM
P = dict(M.PAR)
TRUE = dict(phi=1e-3, a=1e-3, d=4.0, G=1.0e6)
BANDS = {'2-18 kHz': dict(fc=10e3, BW=8e3), '1-6 kHz': dict(fc=3.5e3, BW=3e3)}
DF = 12.5
GAS_WIN = (16e-3, 45e-3)
SB_WIN = (-1.5e-3, 2.5e-3)
X_STACK = 15.0
LOW = np.array([np.log10(1e-5), np.log10(2e-4), 0.5, np.log10(1e4)])
HIGH = np.array([np.log10(3e-2), np.log10(6e-3), 12.0, np.log10(1e7)])
NAMES = ('log10 phi', 'log10 a', 'd', 'log10 G')

# Optional extra unknowns appended to theta (set EXTRAS before inverting):
#   'lk'  : log10 of a common factor on the overburden attenuation K1, K2
#   'sig' : lognormal (volume) width of the bubble-size distribution, ln units
EXTRA_DEF = {'lk': dict(low=-0.6, high=0.6, nominal=0.0, xs=0.1, grid=(-0.3, 0.0, 0.3), h=1e-3),
             'sig': dict(low=0.0, high=1.0, nominal=0.0, xs=0.1, grid=(0.0, 0.5), h=1e-3),
             'leta': dict(low=np.log10(0.3), high=np.log10(100.0), nominal=np.log10(5.0), xs=0.2,
                          grid=(np.log10(1.5), np.log10(5.0), np.log10(15.0)), h=1e-3)}
EXTRAS = ()
# Gaussian priors on extra unknowns: {'leta': (mean, sd)}.  The data residual is whitened
# as if frequency bins were independent, which overweights the data by PRIOR_W**2
# (exact vs naive CRB, windowing); the prior row is scaled by PRIOR_W to keep the balance.
PRIOR = {}
PRIOR_W = 1.77

def prior_res(th):
    return np.array([PRIOR_W * (th[4 + EXTRAS.index(e)] - m) / s
                     for e, (m, s) in PRIOR.items() if e in EXTRAS])

def bounds():
    lo = np.r_[LOW, [EXTRA_DEF[e]['low'] for e in EXTRAS]]
    hi = np.r_[HIGH, [EXTRA_DEF[e]['high'] for e in EXTRAS]]
    return lo, hi

def names():
    return NAMES + tuple({'lk': 'log10 Kscl', 'sig': 'sigma_ln', 'leta': 'log10 eta'}[e] for e in EXTRAS)

def theta_to(th):
    g = dict(phi=10**th[0], a=10**th[1], d=th[2], G=10**th[3], kscale=1.0, sig=0.0, eta=None)
    for i, e in enumerate(EXTRAS):
        if e == 'lk': g['kscale'] = 10**th[4 + i]
        if e == 'sig': g['sig'] = abs(th[4 + i])
        if e == 'leta': g['eta'] = 10**th[4 + i]
    return g

class Band:
    """Everything needed to compare data and model in one frequency band."""
    def __init__(self, name, data, p_model):
        bp = BANDS[name]; self.name = name
        self.p = dict(p_model, **bp)
        t, z = data[f'{name}_t'], data[f'{name}_z'].astype(complex)
        self.t, self.z = t, z
        self.xs = data[f'{name}_xs'] if f'{name}_xs' in data else data['xs']
        self.dt = t[1] - t[0]; self.N = len(t)
        sig = self.p['BW'] / (2 * np.sqrt(2 * np.log(2)))
        f = np.arange(DF, self.p['fc'] + 3.72 * sig + DF / 2, DF)
        self.f = f[M.source_spectrum(f, self.p) > 1e-4]
        self.n0 = int(round(self.f[0] / DF))
        self.F = M.source_spectrum(self.f, self.p)
        self.use = self.F > 0.05                              # bins used in the misfit
        # spectra of all pings (inverse of the synthesis in edges.section)
        self.X = 0.5 * self.dt * self.N * np.fft.ifft(self.z, axis=0)[self.n0:self.n0 + len(self.f)]
        self.wg = self._win(*GAS_WIN); self.ws = self._win(*SB_WIN)
        self.model = IM.Model1D(self.f, self.p, beam=True)
        self.inside = np.abs(self.xs) <= X_STACK

    def _win(self, t0, t1):
        T = self.t[-1] + self.dt
        tt = np.where(self.t > T - 5e-3, self.t - T, self.t)   # only the last 5 ms are negative times
        w = np.zeros(self.N); m = (tt >= t0) & (tt <= t1)
        w[m] = tukey(m.sum(), 0.2)
        return w

    def to_time(self, X):
        spec = np.zeros((self.N,) + X.shape[1:], complex); spec[self.n0:self.n0 + len(self.f)] = X
        return np.fft.fft(spec, axis=0) * DF * 2

    def windowed_spectrum(self, z, w):
        return (0.5 * self.dt * self.N * np.fft.ifft(z * w, axis=0))[self.n0:self.n0 + len(self.f)][self.use]

    def model_X(self, th):
        g = theta_to(th)
        pw = self.model.spectrum(g['phi'], g['a'], g['d'], g['G'], eta=g['eta'],
                                 kscale=g['kscale'], sig=g['sig'])
        return self.F * pw * np.exp(-2j * 2 * np.pi * self.f * self.p['H'] / self.p['c0']) * 2 * self.p['H']

    def noise_sd(self, snr_db):
        """Per-bin complex noise sd giving the requested ping SNR
        (seabed envelope peak / rms noise envelope)."""
        peak = np.abs(self.z[np.abs(self.t) < 2e-3]).max()
        nb = len(self.f)
        return peak / (10**(snr_db / 20) * 2 * DF * np.sqrt(nb))

    def observe(self, snr_db, rng):
        """Noisy pings -> stack -> windowed spectra (gas, seabed) and their noise sd."""
        Xn = self.X[:, self.inside].copy()
        s = 0.0
        if snr_db is not None:
            s = self.noise_sd(snr_db)
            Xn += s / np.sqrt(2) * (rng.standard_normal(Xn.shape) + 1j * rng.standard_normal(Xn.shape))
        zs = self.to_time(Xn).mean(axis=1)
        s_stack = s / np.sqrt(self.inside.sum())
        dg = self.windowed_spectrum(zs, self.wg); ds = self.windowed_spectrum(zs, self.ws)
        sd_g = max(s_stack * np.sqrt(np.mean(self.wg**2) * 1.0), 1e-30)
        return dg, ds, sd_g

    def model_windows(self, th):
        z = self.to_time(self.model_X(th))
        return self.windowed_spectrum(z, self.wg), self.windowed_spectrum(z, self.ws)

def residual(th, bands, obs, gains, sds):
    r = []
    for B, (dg, ds), g, sd in zip(bands, obs, gains, sds):
        mg, _ = B.model_windows(th)
        e = (dg - g * mg) / sd
        r += [e.real, e.imag]
    return np.concatenate(r)

def rpost(th, bands, obs, gains, sds):
    """Data residual plus prior rows (the objective actually minimised)."""
    return np.concatenate([residual(th, bands, obs, gains, sds), prior_res(th)])

def posterior_cov(bands, th, sds, gains, s_stack):
    """Laplace posterior covariance: exact data Fisher information + Gaussian priors."""
    C, _ = crb_full(bands, th, sds, gains, s_stack)
    F = np.linalg.inv(C)
    for e, (m, s) in PRIOR.items():
        if e in EXTRAS:
            k = 4 + EXTRAS.index(e); F[k, k] += 1 / s**2
    return np.linalg.inv(F)

def calibrate_gain(B, ds, th_any):
    """Instrument gain from the seabed echo (independent of the gas parameters)."""
    _, ms = B.model_windows(th_any)
    return np.vdot(ms, ds) / np.vdot(ms, ms)

GRID = [np.log10([3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]),
        np.log10([0.4e-3, 0.7e-3, 1.2e-3, 2e-3, 3.5e-3]),
        np.array([1.5, 3.0, 6.0, 10.0]),
        np.log10([1e5, 3e5, 1e6, 3e6])]

D_PARK = HIGH[2]                      # base echo pushed out of the window ("no base" plateau)
D_SCAN = np.arange(LOW[2], HIGH[2] + 1e-9, 0.05)

def invert(bands, obs, sds, n_start=3, n_dmin=4):
    """Three stages, because the gas thickness d enters only through the phase of the
    weak gas-base echo (narrow, oscillatory misfit basin), while (phi, a, G) are fixed
    mainly by the much stronger gas-top echo:
      1. grid + LM over (phi, a, G) with d parked on the no-base plateau;
      2. fine scan of d (5 cm) at those values, keep the deepest local minima;
      3. full LM from each of them (and from the parked solution).
    Extra unknowns (EXTRAS) are gridded in stage 1 and free in stages 1 (LM), 3."""
    ne = len(EXTRAS)
    nom = np.array([EXTRA_DEF[e]['nominal'] for e in EXTRAS])
    th0 = np.r_[np.log10(1e-3), np.log10(1e-3), 4.0, 6.0, nom]
    gains = [calibrate_gain(B, o[1], th0) for B, o in zip(bands, obs)]
    args = (bands, obs, gains, sds)
    full = lambda t, d: np.r_[t[0], t[1], d, t[2], t[3:]]          # reduced (no d) -> full
    def rr(t): return rpost(full(t, D_PARK), *args)
    egrids = [EXTRA_DEF[e]['grid'] for e in EXTRAS]
    best = []
    for a0 in GRID[0]:
        for a1 in GRID[1]:
            for a3 in GRID[3]:
                for ex in (np.array(np.meshgrid(*egrids)).reshape(ne, -1).T if ne else [np.zeros(0)]):
                    t = np.r_[a0, a1, a3, ex]; best.append((np.sum(rr(t)**2), t))
    best.sort(key=lambda x: x[0])
    lo, hi = bounds()
    keep = [0, 1, 3] + list(range(4, 4 + ne))
    xs_full = np.r_[0.3, 0.2, 0.05, 0.3, [EXTRA_DEF[e]['xs'] for e in EXTRAS]]
    sr = min((least_squares(rr, t, bounds=(lo[keep], hi[keep]), x_scale=xs_full[keep],
                            diff_step=1e-4, max_nfev=300) for _, t in best[:n_start]),
             key=lambda s: s.cost)
    c = np.array([np.sum(rpost(full(sr.x, d), *args)**2) for d in D_SCAN])
    loc = [k for k in range(1, len(c) - 1) if c[k] < c[k - 1] and c[k] <= c[k + 1]]
    loc = sorted(loc, key=lambda k: c[k])[:n_dmin]
    starts = [full(sr.x, D_SCAN[k]) for k in loc] + [full(sr.x, D_PARK)]
    sols = [least_squares(rpost, np.clip(th, lo, hi), args=args, bounds=(lo, hi),
                          x_scale=xs_full, diff_step=1e-4, max_nfev=400)
            for th in starts]
    s = min(sols, key=lambda s: s.cost)
    return s, gains

def crb(bands, th, sds, gains):
    """Cramer-Rao bound for complex Gaussian noise (residuals already whitened):
    FIM = J^T J of the real-stacked whitened residual (sd per real part = 1/sqrt2)."""
    obs0 = [B.model_windows(th) for B in bands]
    obs0 = [(g * o[0], g * o[1]) for g, o in zip(gains, obs0)]
    def r(t): return residual(t, bands, obs0, gains, sds)
    h = np.array([1e-4, 1e-4, 1e-3, 1e-4]); J = np.empty((len(r(th)), 4))
    for k in range(4):
        e = np.zeros(4); e[k] = h[k]
        J[:, k] = (r(th + e) - r(th - e)) / (2 * h[k])
    Fi = 2 * J.T @ J
    return np.linalg.inv(Fi)

def window_operator(B):
    """Complex matrix A mapping per-bin stacked noise (iid) to the windowed, used-bin
    gas spectrum: windowing in time correlates neighbouring frequency bins."""
    I_ = np.eye(len(B.f), dtype=complex)
    return B.windowed_spectrum(B.to_time(I_), B.wg[:, None])

def crb_full(bands, th, sds, gains, s_stack):
    """(i) Cramer-Rao bound with the exact (correlated) noise covariance of the windowed
    spectra, (ii) actual covariance of the LS estimator used here (whitened as if the
    bins were independent): sandwich (J'J)^-1 J' S J (J'J)^-1.  s_stack: per-bin
    stacked noise sd of each band."""
    Js, Ss = [], []
    for B, sd, g, ss in zip(bands, sds, gains, s_stack):
        obs0 = [(g * B.model_windows(th)[0], None)]
        def r(t): return residual(t, [B], obs0, [g], [sd])
        n = len(th)
        h = np.r_[1e-4, 1e-4, 1e-3, 1e-4, [EXTRA_DEF[e]['h'] for e in EXTRAS]]
        J = np.empty((len(r(th)), n))
        for k in range(n):
            e = np.zeros(n); e[k] = h[k]; J[:, k] = (r(th + e) - r(th - e)) / (2 * h[k])
        A = window_operator(B) * (ss / sd)
        C = A @ A.conj().T                                  # complex covariance (whitened units)
        S = 0.5 * np.block([[C.real, -C.imag], [C.imag, C.real]])
        Js.append(J); Ss.append(S)
    JtSJ = sum(J.T @ S @ J for J, S in zip(Js, Ss))
    JtJ = sum(J.T @ J for J in Js)
    Hinv = np.linalg.inv(JtJ)
    sandwich = Hinv @ JtSJ @ Hinv
    fim = sum(J.T @ np.linalg.pinv(S, rcond=1e-10, hermitian=True) @ J for J, S in zip(Js, Ss))
    return np.linalg.inv(fim), sandwich

def radius_from_profile(B, snr_db, rng, nsmooth=5):
    """Pocket radius from the -6 dB points of the gas-top echo along the profile.
    Gas-top window energy per ping, minus the noise energy measured in a signal-free
    window (9-12 ms) of the same ping, smoothed over nsmooth neighbouring pings."""
    X = B.X.copy()
    if snr_db is not None:
        s = B.noise_sd(snr_db)
        X += s / np.sqrt(2) * (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape))
    z = B.to_time(X)
    tg = M.interface_times(P)['gas_top']
    m = (B.t > tg - 0.6e-3) & (B.t < tg + 0.6e-3)
    mn = (B.t > 9e-3) & (B.t < 12e-3)
    e = np.sum(np.abs(z[m])**2, axis=0) - m.sum() * np.mean(np.abs(z[mn])**2, axis=0)
    # median over nsmooth pings: suppresses noise but preserves a step edge (a running mean
    # moved the -6 dB point outward by 0.6-0.8 m; review of draft 1, 2026-11-28)
    e = median_filter(e, nsmooth, mode='nearest')
    amp = 10 * np.log10(np.maximum(e, 1e-30))
    plateau = np.median(amp[B.inside]); lev = plateau - 6.0
    xs = B.xs; edges = []
    for side in (1, -1):
        idx = np.argsort(side * xs); idx = idx[side * xs[idx] >= 0]
        a = amp[idx]; x = xs[idx]
        k = np.nonzero(a < lev)[0]
        if len(k) == 0: return np.nan
        k = k[0]
        if k == 0 or not np.isfinite(a[k] - a[k - 1]) or a[k] == a[k - 1]: return np.nan
        edges.append(abs(x[k - 1] + (lev - a[k - 1]) * (x[k] - x[k - 1]) / (a[k] - a[k - 1])))
    return 0.5 * sum(edges)

if __name__ == '__main__':
    import sys
    data = np.load('../figures/profiles_mult.npz')
    bands = [Band(n, data, P) for n in BANDS]
    th_true = np.array([np.log10(TRUE['phi']), np.log10(TRUE['a']), TRUE['d'], np.log10(TRUE['G'])])
    rng = np.random.default_rng(1)
    out = {}
    lines = []
    def say(s):
        print(s, flush=True); lines.append(s)

    # ---- noise-free data (model error only: finite pocket, oblique rays, edges)
    obs = []; sds = []
    for B in bands:
        dg, ds, _ = B.observe(None, rng); obs.append((dg, ds))
        sds.append(B.noise_sd(30) / np.sqrt(B.inside.sum()) * np.sqrt(np.mean(B.wg**2)))
    t0 = time.time(); s, gains = invert(bands, obs, sds)
    g = theta_to(s.x)
    say(f'noise-free: phi={g["phi"]:.3e} a={g["a"]*1e3:.3f} mm d={g["d"]:.2f} m G={g["G"]:.3e} Pa '
        f'(true 1e-3, 1 mm, 4 m, 1e6)  [{time.time()-t0:.0f} s]')
    out['noise_free'] = dict(theta=s.x.tolist(), cost=float(s.cost))

    # ---- Monte Carlo over noise, three ping SNRs
    NMC = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    for snr in (20.0, 30.0, 40.0):
        ests = []; radii = []
        for it in range(NMC):
            obs = []; sds = []
            for B in bands:
                dg, ds, sd = B.observe(snr, rng); obs.append((dg, ds)); sds.append(sd)
            s, gains = invert(bands, obs, sds)
            ests.append(s.x); radii.append([radius_from_profile(B, snr, rng) for B in bands])
        ests = np.array(ests)
        C, _ = crb_full(bands, th_true, sds, gains,
                        [B.noise_sd(snr) / np.sqrt(B.inside.sum()) for B in bands])   # exact CRB
        say(f'\nping SNR {snr:.0f} dB ({bands[0].inside.sum()} pings stacked), {NMC} realisations:')
        for k, nm in enumerate(NAMES):
            say(f'  {nm:10s} true {th_true[k]:7.3f}  mean {ests[:, k].mean():7.3f}  '
                f'bias {ests[:, k].mean()-th_true[k]:+7.3f}  MC sd {ests[:, k].std():6.3f}  '
                f'CRB sd {np.sqrt(C[k, k]):6.3f}')
        radii = np.array(radii)
        for j, B in enumerate(bands):
            rr = radii[:, j]; ok = np.isfinite(rr)
            say(f'  pocket radius ({B.name}): true 25.0  mean {rr[ok].mean() if ok.any() else np.nan:5.2f} m  '
                f'sd {rr[ok].std() if ok.any() else np.nan:4.2f} m  ({ok.sum()}/{len(rr)} picked)')
        dd = ests[:, 2]; hit = np.abs(dd - th_true[2]) < 0.5
        say(f'  d within 0.5 m of truth: {hit.sum()}/{len(dd)};  among those: mean {dd[hit].mean() if hit.any() else np.nan:.3f}'
            f'  sd {dd[hit].std() if hit.any() else np.nan:.3f} m')
        out[f'snr{snr:.0f}'] = dict(est=ests.tolist(), crb=C.tolist(), radius=radii.tolist())
    json.dump(out, open('../figures/inversion_results.json', 'w'), indent=1)
    open('../figures/summary_inversion.txt', 'w').write('\n'.join(lines) + '\n')
