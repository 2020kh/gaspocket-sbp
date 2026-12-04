"""
invmodel.py -- fast 1-D forward model used INSIDE the inversion.

Deliberately different from the model that generates the data (finite pocket,
Kirchhoff integrals over the pocket, oblique rays, masks): here the seabed is
laterally uniform and every generalised ray is evaluated at normal incidence
(stationary point), with
    p_ray(w) = prod R(w, 0) * prod T(0) * exp(i w tau - w loss - alpha_w x_w)
               * F_beam(w) / L
    L = sum_j h_j c_j / c0            (water-equivalent length of the whole ray)
and the parametric-beam footprint factor
    F_beam = (2 beta / i) int_0^umax B(u) exp(i beta u^2) u du,
    beta = (w/2)(1/S_a + 1/S_b) (S_a/c0)^2,  S = sum h_j c_j per leg,
which is 1 for an omnidirectional source and falls below 1 when the transmit
footprint is narrower than the Fresnel zone.
"""
import numpy as np
from . import reflectivity as M
from . import multiples as X
def inside_paths(p, max_refl=7, thresh=1e-3):
    """Rays that exist above the pocket centre (levels 0, 1, 2 only), selected with
    the largest gas fraction considered so the set does not depend on the unknowns."""
    out = []
    for refl in X.enumerate_paths(max_refl):
        if 3 in refl: continue
        if len(refl) == 1 or X.estimate_amplitude(refl, 1e-2, 1e-3, p, p['fc']) > thresh:
            out.append(refl)
    return out

def ray_static(refl, p):
    """Frequency-independent normal-incidence quantities of one ray."""
    Ml, side, ta, tb = X.path_legs(refl)
    q = np.array([0.0])
    la = X.leg_table(X.leg_events(ta, Ml, side == 'below'), q, p)
    lb = X.leg_table(X.leg_events(tb, Ml, side == 'below'), q, p, reverse=True)
    levels = [(Ml, side)] + [(lv, sd) for t in (la, lb) for lv, sd, _ in t['bounces']]
    return dict(levels=levels, tau=float(la['tau'][0] + lb['tau'][0]),
                loss=float(la['loss'][0] + lb['loss'][0]),
                water=float(la['water'][0] + lb['water'][0]),
                T=float(la['T'][0] * lb['T'][0]),
                Sa=float(la['S1'][0]), Sb=float(lb['S1'][0]),
                L=float((la['S1'][0] + lb['S1'][0]) / p['c0']))

def beam_factor(f, Sa, Sb, p, nu=6000, umax=0.35):
    """Footprint factor of the transmit beam for a laterally uniform reflector.
    'angular' (default): Kirchhoff integral of the angular-spectrum beam W(rho; S_a) times the
        paraxial two-way phase over an infinite plane, done in closed form:
            F_B = 2 i beta int B(u) exp(-i beta u^2) u du,  beta = w (S_a + S_b) / (2 c0^2).
        Checked by direct numerical integration for S_b/S_a = 1, 1.15, 1.33 (check_FB_asym.py).
    'ray': ray-angle weighting B(rho c0 / S_a) (far-field approximation, draft 1)."""
    w = 2 * np.pi * f[:, None]
    u = np.linspace(0, umax, nu)[None, :]
    taper = 0.5 * (1 + np.cos(np.pi * np.clip((u - 0.8 * umax) / (0.2 * umax), 0, 1)))
    if X.BEAM_MODEL == 'angular':
        # (until 2026-11-28 this used conj of the ray form below, which equals this only for
        #  S_a = S_b, i.e. primaries; multiples with unequal legs were off by 5-29 %)
        beta = w * (Sa + Sb) / (2 * p['c0']**2)
        g = M.beam(u[0], p)[None, :] * taper * np.exp(-1j * beta * u**2) * u
        return 2j * beta[:, 0] * np.trapezoid(g, u[0], axis=1)
    beta = 0.5 * w * (1 / Sa + 1 / Sb) * (Sa / p['c0'])**2
    g = M.beam(u[0], p)[None, :] * taper * np.exp(1j * beta * u**2) * u
    return (2 * beta[:, 0] / 1j) * np.trapezoid(g, u[0], axis=1)

class Model1D:
    """Precomputes everything that does not depend on the gas parameters."""
    def __init__(self, f, p, beam=True, paths=None):
        self.f = f; self.p = dict(p); self.beam = beam
        self.paths = inside_paths(p) if paths is None else paths
        self.rays = [ray_static(r, self.p) for r in self.paths]
        self.Fb = {}
        for r in self.rays:
            key = (round(r['Sa'], 6), round(r['Sb'], 6))
            if key not in self.Fb:
                self.Fb[key] = beam_factor(f, r['Sa'], r['Sb'], self.p) if beam else np.ones(len(f))
            r['Fb'] = self.Fb[key]
        w = 2 * np.pi * f
        aw = M.fg_absorption(f / 1e3, p['T'], p['S']) / 1000 / 8.686
        for r in self.rays:
            r['prop'] = r['T'] * np.exp(1j * w * r['tau'] - w * r['loss'] - aw * r['water']) * r['Fb'] / r['L']
        q = np.array([0.0])
        self.rfix = {}
        for lev in (0, 1):
            for side in ('above', 'below'):
                self.rfix[(lev, side)] = X.refl_coef(f, q, lev, side, 0.0, 1e-3, self.p)[:, 0]

    def spectrum(self, phi, a, d, G, eta=None, kscale=1.0, sig=0.0):
        """Echo spectrum p(w) at the pocket centre for gas parameters.
        kscale : common factor on the overburden attenuation K1, K2 (ray path loss is
                 linear in K; K2 also enters the gas-layer host and the layer-2 half-space).
        sig    : width (natural-log sd) of a lognormal bubble-size distribution in
                 VOLUME, median a, total gas fraction phi (sig = 0: single size)."""
        pp = dict(self.p, d=d, G=G, K1=self.p['K1'] * kscale, K2=self.p['K2'] * kscale)
        if eta is not None: pp['eta'] = eta
        if sig > 1e-4:
            phis, radii = lognormal_bins(phi, a, sig)
        else:
            phis, radii = phi, a
        Rg = X.E.R_gas_lower(self.f, np.array([0.0]), phis, radii, pp)[:, 0]
        w = 2 * np.pi * self.f
        if kscale == 1.0:
            rfix = self.rfix
        else:                                    # interface coefficients feel K via impedance
            q = np.array([0.0])
            rfix = {key: X.refl_coef(self.f, q, key[0], key[1], 0.0, 1e-3, pp)[:, 0] for key in self.rfix}
        out = np.zeros(len(self.f), complex)
        for r in self.rays:
            R = np.ones(len(self.f), complex)
            for lev, side in r['levels']:
                R = R * (Rg if lev == 2 else rfix[(lev, side)])
            pr = r['prop'] if kscale == 1.0 else r['prop'] * np.exp(-w * r['loss'] * (kscale - 1.0))
            out += R * pr
        return out

def lognormal_bins(phi, a50, sig, dx=0.02):
    """Discrete lognormal size distribution (volume-weighted, median a50, +-3 sig).
    Bin spacing dx in ln(a) must resolve single-bubble resonances (relative width ~0.1):
    0.1 spacing leaves ripples that bias sigma."""
    n = max(11, int(np.ceil(6 * sig / dx)) + 1)
    x = np.linspace(-3, 3, n) * sig
    wv = np.exp(-0.5 * (x / sig)**2); wv /= wv.sum()
    return phi * wv, a50 * np.exp(x)
