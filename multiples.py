"""
multiples.py -- finite gas pocket WITH internal multiples (generalised-ray Kirchhoff).

Every echo is a generalised ray: a sequence of reflections alternating between
up-turns (reflection from above) at levels a_k and down-turns (reflection from
below) at levels b_k, with b_k < a_k, a_{k+1}.  Levels:
    0 seabed (water | layer 1)          1 layer 1 | layer 2
    2 gas top, INSIDE the pocket        (reflection = full gas stack R_gas: gas top,
                                         gas base and their reverberation)
    3 base of the host interval, OUTSIDE the pocket (layer-2 host | substrate)
Down-turns are possible only at levels 0 and 1 (the sea surface is not modelled).

Each ray is evaluated by a monostatic Kirchhoff integral over the plane of its middle
reflection M, with the two legs (transducer -> M) represented by layered ray Green's
functions that include the transmissions and the earlier reflections:
    p = -(i k0 / 4 pi) int R_M (cos_a + cos_b) G_a(rho) G_b(rho) dA      (*)
Primaries reduce exactly to edges.py.  A reflection at level 2 is weighted by the
pocket indicator at its own bounce point, one at level 3 by its complement; the
bounce points of a leg lie on the line from the nadir to the integration point at a
known fraction of the horizontal offset, so each mask is a condition on the azimuth
and the masked arc length is analytic.
"""
import itertools
import numpy as np
from . import reflectivity as M
from . import edges as E
LAYERS = ('w', 'L1', 'L2', 'Hd')            # layer k lies between levels k-1 and k

def _media(p):
    dl = lambda K, c: K * c / (8.686 * 2 * np.pi * 1000.0)
    return {'w': (p['c0'], p['rho0'], p['H'], 0.0),
            'L1': (p['c1'], p['rho1'], p['h1'], dl(p['K1'], p['c1'])),
            'L2': (p['c2'], p['rho2'], p['h2'], dl(p['K2'], p['c2'])),
            'Hd': (p['c2'], p['rho2'], p['d'], dl(p['K2'], p['c2']))}

# ------------------------------------------------------------------ path algebra
def leg_events(turns, end_level, end_from_below):
    """Build one leg from the transducer: go down to turns[0] (up-turn), up to
    turns[1] (down-turn), ..., then travel to the plane of M (end_level), arriving
    from above (end_from_below False) or from below.
    Returns a list of events: ('seg', layer) | ('T', level, 'down'|'up') |
    ('R', level, 'above'|'below')."""
    ev = []; lev = -1; going_down = True
    targets = list(turns) + [end_level]
    for i, tgt in enumerate(targets):
        last = i == len(targets) - 1
        if tgt > lev or (tgt == lev and going_down):     # move down
            for L in range(lev + 1, tgt + 1):
                if L > lev + 1: ev.append(('T', L - 1, 'down'))
                ev.append(('seg', LAYERS[L]))
            if not last: ev.append(('R', tgt, 'above'))
            going_down = False
        else:                                            # move up
            for L in range(lev, tgt, -1):
                ev.append(('seg', LAYERS[L]))
                if L - 1 > tgt: ev.append(('T', L - 1, 'up'))
            if not last: ev.append(('R', tgt, 'below'))
            going_down = True
        lev = tgt
    return ev

def path_legs(refl):
    """refl: list of reflection levels in time order [a1, b1, a2, ..., am].
    Returns (M level, M side, leg_a turns, leg_b turns)."""
    n = len(refl); mid = n // 2
    Ml = refl[mid]; side = 'above' if mid % 2 == 0 else 'below'
    return Ml, side, refl[:mid], list(reversed(refl[mid + 1:]))

def enumerate_paths(max_refl):
    """All generalised rays with up to max_refl reflections."""
    out = [[a] for a in (0, 1, 2, 3)]                    # primaries
    for n in range(3, max_refl + 1, 2):
        m = (n + 1) // 2
        for ups in itertools.product((1, 2, 3), repeat=m):
            for downs in itertools.product((0, 1), repeat=m - 1):
                if all(downs[k] < min(ups[k], ups[k + 1]) for k in range(m - 1)):
                    seq = []
                    for k in range(m):
                        seq.append(ups[k])
                        if k < m - 1: seq.append(downs[k])
                    out.append(seq)
    return out

# ------------------------------------------------------------ leg ray tables
def _Z(p, layer, eta):
    c, rho, h, d = _media(p)[layer]
    return rho / eta

def leg_table(ev, q, p, reverse=False):
    """Frequency-independent ray quantities of a leg for ray parameters q.
    reverse=True gives the transmission coefficients for travel back towards the
    transducer (the receive leg); reflections and geometry are unchanged."""
    med = _media(p)
    segs = [e[1] for e in ev if e[0] == 'seg']
    eta = {L: np.sqrt(1 / med[L][0]**2 - q**2) for L in set(segs)}
    off = np.zeros_like(q); tau = np.zeros_like(q); S1 = np.zeros_like(q); S2 = np.zeros_like(q)
    loss = np.zeros_like(q); water = np.zeros_like(q); T = np.ones_like(q)
    bounces = []                                         # (level, side, offset at bounce)
    for e in ev:
        if e[0] == 'seg':
            c, rho, h, dl = med[e[1]]; et = eta[e[1]]
            off = off + h * q / et; tau = tau + h * et
            S1 = S1 + h / et; S2 = S2 + h / (c**2 * et**3)
            if e[1] == 'w': water = water + h / (c * et)
            else: loss = loss + h * dl / (c**2 * et)
        elif e[0] == 'T':
            lev, d = e[1], e[2]
            up, lo = LAYERS[lev], LAYERS[lev + 1]
            Zu = med[up][1] / eta_of(med, up, q); Zl = med[lo][1] / eta_of(med, lo, q)
            down = (d == 'down') != reverse
            T = T * (2 * Zl / (Zu + Zl) if down else 2 * Zu / (Zu + Zl))
        else:
            bounces.append((e[1], e[2], off.copy()))
    tau = tau + q * 0                                    # q*rho added later
    last = segs[-1]
    return dict(off=off, tau=tau, S1=S1, S2=S2, loss=loss, water=water, T=T,
                bounces=bounces, eta0=eta['w'], cos_last=med[last][0] * eta[last],
                last=last)

def eta_of(med, L, q):
    return np.sqrt(1 / med[L][0]**2 - q**2)

def leg_on_grid(ev, rho_grid, p, reverse=False):
    """Solve offset(q) = rho for every rho and return the leg table on the grid."""
    med = _media(p)
    cmax = max(med[e[1]][0] for e in ev if e[0] == 'seg')
    lo = np.zeros_like(rho_grid); hi = np.full_like(rho_grid, (1 - 1e-12) / cmax)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        big = leg_table(ev, mid, p)['off'] > rho_grid
        hi = np.where(big, mid, hi); lo = np.where(big, lo, mid)
    q = 0.5 * (lo + hi)
    t = leg_table(ev, q, p, reverse); t['q'] = q
    t['tau'] = t['tau'] + q * rho_grid
    with np.errstate(divide='ignore', invalid='ignore'):
        t['frac'] = [(lev, side, np.where(rho_grid > 0, o / rho_grid, 0.0))
                     for lev, side, o in t['bounces']]
    return t

# ------------------------------------------------------- reflection coefficients
def refl_coef(f, q, level, side, phi, a, p):
    """Plane-wave reflection coefficient at a level, (nf, nq)."""
    if level == 2:
        return E.R_gas_lower(f, q, phi, a, p)
    plane = {0: 'seabed', 1: 'L1L2', 3: 'base'}[level]
    r = E.r_interface(f, q, plane, p)
    return r if side == 'above' else -r

# ------------------------------------------------------------------- masks
def masked_arc(rho, xs, b, conds):
    """Arc length of the circle |y - nadir| = rho on which every bounce condition
    holds.  conds: list of (fraction array s_k(rho), inside: bool).  A bounce point
    lies at distance s*rho from the nadir along the azimuth psi; it is inside the
    pocket iff x^2 + (s rho)^2 + 2 x s rho cos(psi) < b^2."""
    lo = np.full_like(rho, -1.0); hi = np.full_like(rho, 1.0)
    alive = np.ones_like(rho, bool)
    x = abs(xs)
    for s, inside in conds:
        d = s * rho
        if x < 1e-12:
            ok = (d < b) if inside else (d >= b)
            alive &= ok
            continue
        with np.errstate(divide='ignore', invalid='ignore'):
            C = (b**2 - x**2 - d**2) / (2 * x * d)
        C = np.where(d > 0, C, np.where(x < b, np.inf, -np.inf))
        if inside: hi = np.minimum(hi, C)
        else: lo = np.maximum(lo, C)
    lo = np.clip(lo, -1, 1); hi = np.clip(hi, -1, 1)
    L = np.where(hi > lo, 2 * rho * (np.arccos(lo) - np.arccos(hi)), 0.0)
    return np.where(alive, L, 0.0)

# ------------------------------------------------------------ transmit beam field
# 'angular': the transmit field is the angular-spectrum (plane-wave) superposition weighted
#            by the far-field pattern B, evaluated paraxially for the transmit leg; exact
#            for a given far-field pattern in the near and far field of the beam.
# 'ray'    : B evaluated at the ray angle (far-field approximation; draft 1).  It gives the
#            complex conjugate of the correct beam factor where the beam footprint is
#            smaller than the Fresnel zone (review of draft 1, 2026-11-28).
BEAM_MODEL = 'angular'
_WC = {}

UMAX = 0.15        # angular-spectrum truncation (taper from 0.12): sidelobes beyond < -59 dB,
                   # 2e-5 of the beam energy

def beam_rmax(S, f_low, p, umax=UMAX):
    """Radius of the transmit field at the reflector plane: geometric cone of the
    truncated spectrum plus a near-field allowance of three wavelengths/umax at f_low,
    divided by 0.6 (the cosine taper of the Kirchhoff integral starts at 0.6 rmax)."""
    return (umax * S / p['c0'] + 3 * p['c0'] / (f_low * umax)) / 0.6

def beam_W_table(f, S, rmax, p, umax=UMAX, ds=0.5, ngroups=8):
    """Tables of W(f, s), s = k0 rho in [0, k0 rmax], for a transmit leg of paraxial length
    S = sum h_j c_j (m^2/s):
        W = 2 i alpha int_0^umax B(u) exp(-i alpha u^2) J0(s u) u du,  alpha = w S / (2 c0^2),
    to be multiplied by exp(-i w rho^2 / (2 S)).  W = 1 for B = 1 (omnidirectional) and
    W -> B(rho c0 / S) in the far field.  Frequencies are processed in groups so that each
    group uses only the s range and u step it needs; real matrix products."""
    from scipy.special import j0
    key = (round(S, 3), float(f[0]), len(f), round(rmax, 2), umax)
    if key in _WC: return _WC[key]
    _WC.clear()
    groups = []
    for idx in np.array_split(np.arange(len(f)), min(ngroups, len(f))):
        fg = f[idx]; alpha = np.pi * fg * S / p['c0']**2
        smax = 2 * np.pi * fg.max() / p['c0'] * rmax
        du = min(0.3 / (2 * alpha.max() * umax), 0.3 / smax, 1e-3)
        u = np.arange(du / 2, umax, du)
        taper = 0.5 * (1 + np.cos(np.pi * np.clip((u - 0.8 * umax) / (0.2 * umax), 0, 1)))
        G = (M.beam(u, p) * taper * u * du)[:, None] * np.exp(-1j * alpha[None, :] * u[:, None]**2)
        Gr, Gi = np.ascontiguousarray(G.real), np.ascontiguousarray(G.imag)
        s = np.arange(0.0, smax + ds, ds)
        tab = np.empty((len(s), len(fg)), np.complex64)
        for i in range(0, len(s), 2000):
            J = j0(s[i:i + 2000, None] * u[None, :])
            tab[i:i + 2000] = ((J @ Gr) + 1j * (J @ Gi)) * (2j * alpha)[None, :]
        groups.append((idx[0], idx[-1], s, tab))
    _WC[key] = groups
    return groups

def beam_W(f_chunk, idx, rho, S, groups, p):
    """W(f, rho) for the frequencies f_chunk (indices idx into f of the table)."""
    k = 2 * np.pi * f_chunk / p['c0']
    out = np.empty((len(f_chunk), len(rho)), complex)
    for j, (kj, ij) in enumerate(zip(k, idx)):
        for i0, i1, s, tab in groups:
            if i0 <= ij <= i1: break
        col = tab[:, ij - i0]; sj = kj * rho
        out[j] = np.interp(sj, s, col.real, right=0.0) + 1j * np.interp(sj, s, col.imag, right=0.0)
    return out * np.exp(-1j * (2 * np.pi * f_chunk)[:, None] * rho[None, :]**2 / (2 * S))

# --------------------------------------------------------------- one path
def path_kernel(f, rho, refl, phi, a, p, beam=True, dtype=np.complex64, Lfun=None):
    """K(f, rho) of one generalised ray and the bounce conditions for its masks.
    With Lfun (a function conds -> L matrix (nrho, nx)), returns K @ L directly,
    chunked over frequency, without storing K (memory-light)."""
    Ml, side, ta, tb = path_legs(refl)
    from_below = side == 'below'
    leg_a = leg_on_grid(leg_events(ta, Ml, from_below), rho, p)                  # transmit
    leg_b = leg_on_grid(leg_events(tb, Ml, from_below), rho, p, reverse=True)    # receive
    w = 2 * np.pi * f[:, None]; k0 = w[:, 0] / p['c0']
    aw = M.fg_absorption(f / 1e3, p['T'], p['S'])[:, None] / 1000 / 8.686
    def amp(t):
        return t['T'] / (t['eta0'] * np.sqrt(t['S1'] * t['S2']))
    angular = beam and BEAM_MODEL == 'angular'
    B = M.beam(leg_a['q'] * p['c0'], p) if (beam and not angular) else 1.0   # transmit leg
    if angular:
        Sa = leg_table(leg_events(ta, Ml, from_below), np.array([0.0]), p)['S1'][0]
        Wtab = beam_W_table(f, Sa, rho.max(), p)
    geom = (B * amp(leg_a) * amp(leg_b) * (leg_a['cos_last'] + leg_b['cos_last']))[None, :]
    qm = 0.5 * (leg_a['q'] + leg_b['q'])
    conds = []
    for t in (leg_a, leg_b):
        for lev, sd, s in t['frac']:
            if lev in (2, 3): conds.append((s, lev == 2))
    if Ml in (2, 3): conds.append((np.ones_like(rho), Ml == 2))
    if Lfun is not None:
        L = Lfun(conds).astype(dtype)
        K = np.empty((len(f), L.shape[1]), complex)
    else:
        K = np.empty((len(f), len(rho)), dtype)
    CH = 16                                              # frequency chunk (memory-light)
    for s in range(0, len(f), CH):
        sl = slice(s, s + CH)
        R = refl_coef(f[sl], qm, Ml, side, phi, a, p)
        for t in (leg_a, leg_b):
            for lev, sd, _ in t['bounces']:
                R = R * refl_coef(f[sl], t['q'], lev, sd, phi, a, p)
        ph = np.exp(1j * w[sl] * (leg_a['tau'] + leg_b['tau'])[None, :]
                    - w[sl] * (leg_a['loss'] + leg_b['loss'])[None, :]
                    - aw[sl] * (leg_a['water'] + leg_b['water'])[None, :])
        if angular:
            ph = ph * beam_W(f[sl], np.arange(len(f))[sl], rho, Sa, Wtab, p)
        Kc = ((-1j * k0[sl, None] / (4 * np.pi)) * R * geom * ph).astype(dtype)
        K[sl] = Kc @ L if Lfun is not None else Kc
    return K, conds

def estimate_amplitude(refl, phi, a, p, f0):
    """Normal-incidence amplitude of a ray relative to the seabed primary (pruning)."""
    fr = np.array([f0]); q = np.array([0.0])
    amp = 1.0
    for i, lev in enumerate(refl):
        side = 'above' if i % 2 == 0 else 'below'
        amp *= np.abs(refl_coef(fr, q, lev, side, phi, a, p)[0, 0]) if lev != 2 else \
            np.max(np.abs(E.R_gas_lower(np.linspace(0.5e3, 20e3, 60), q, phi, a, p)))
    rs =np.abs(refl_coef(fr, q, 0, 'above', phi, a, p)[0, 0])
    # one-way sediment loss to the deepest level, crude but conservative
    return amp / rs

def select_paths(phi, a, p, max_refl=7, thresh=1e-3, f0=None):
    f0 = p['fc'] if f0 is None else f0
    keep = []
    for refl in enumerate_paths(max_refl):
        if len(refl) == 1 or estimate_amplitude(refl, phi, a, p, f0) > thresh:
            keep.append(refl)
    return keep

# ------------------------------------------------------------ total response
def response(f, xs_list, b, phi, a, p, beam=True, max_refl=7, thresh=1e-3,
             rmax_omni=160.0, paths=None, verbose=False):
    """Total monostatic echo spectrum (nf, nx): all selected rays, masked by the pocket."""
    if paths is None:
        paths = select_paths(phi, a, p, max_refl, thresh)
    drho = np.pi / (8 * 2 * np.pi * f.max() / min(p['c2'], p['c1'], p['c0']) * 1.0)
    xs_list = list(xs_list)
    out = np.zeros((len(f), len(xs_list)), complex)
    def _Sa(refl):                       # group rays with the same transmit leg (beam table reuse)
        Ml, side, ta, tb = path_legs(refl)
        return leg_table(leg_events(ta, Ml, side == 'below'), np.array([0.0]), p)['S1'][0]
    paths = sorted(paths, key=_Sa)
    for refl in paths:
        # integration range: beam -> until the transmit pattern has died away
        if beam and BEAM_MODEL == 'angular':
            # transmit field: cone of the truncated angular spectrum + near-field allowance
            # at the lowest frequency carrying 1% of the peak source spectrum
            Fs = M.source_spectrum(f, p); f_low = f[np.nonzero(Fs > 0.01)[0][0]]
            rmax = beam_rmax(_Sa(refl), f_low, p)
        elif beam:
            # where the transmit pattern of this ray has decayed below 1e-4 (x 1.25)
            Ml, side, ta, tb = path_legs(refl)
            rc = np.arange(0.05, 400.0, 0.05)
            qa = leg_on_grid(leg_events(ta, Ml, side == 'below'), rc, p)['q']
            Bc = np.abs(M.beam(qa * p['c0'], p))
            big = np.nonzero(Bc > 1e-4)[0]
            rmax = 1.25 * rc[big[-1]] / 0.6 if len(big) else 5.0
        else:
            rmax = rmax_omni
        rho = np.arange(drho / 2, rmax, drho)
        r0 = 0.6 * rmax
        taper = np.where(rho < r0, 1.0, 0.5 * (1 + np.cos(np.pi * (rho - r0) / (rmax - r0))))
        def Lfun(conds):
            if not conds:      # unmasked ray: same for every ship position
                return (2 * np.pi * rho * taper * drho)[:, None] * np.ones((1, len(xs_list)))
            return np.stack([masked_arc(rho, xs, b, conds) for xs in xs_list], axis=1) \
                * (taper * drho)[:, None]
        KL, _ = path_kernel(f, rho, refl, phi, a, p, beam, Lfun=Lfun)
        out += KL
        if verbose: print('   path', refl, flush=True)
    return out
