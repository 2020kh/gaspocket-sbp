"""
edges.py -- finite (laterally bounded) gas pocket beneath the two-layer seabed.

Decomposition (standard Kirchhoff / physical-optics approach):
    p(x_s, w) = p_1D(w)                      exact layered response WITHOUT gas
              + p_K(x_s, w)                  Kirchhoff integral over the pocket area of
                                             dR = R_lower(gas) - R_lower(no gas)
so the echo of the flat layers is exact, and only the pocket is approximated.
Inside the pocket the local reflection coefficient is the plane-wave coefficient of
[layer 2 | gas layer d | substrate] at the local ray angle; outside it is
[layer 2 | host d | substrate]; the pocket edge is a sharp boundary.

Monostatic Kirchhoff integral in the layered medium (calibrated so that an infinite
pocket reproduces the exact layered result, see checks_edges.py):
    p_K(x_s) = -(i k0 / 2 pi) * int_pocket dR(w, p) B(theta_w) cos(theta_2)
                                 G_down(rho) G_up(rho) dA
with the stationary-phase (ray) Green's function through water / layer 1 / layer 2,
    G = T(p) exp(i w tau(rho)) / ( eta0 sqrt(S1 S2) ),
    S1 = sum h_j/eta_j,  S2 = sum h_j/(c_j^2 eta_j^3),  eta_j = sqrt(1/c_j^2 - p^2),
which reduces to exp(ikR)/R in a homogeneous medium for any angle.
The pocket is a disk of radius b centred under x = 0; the ship moves along y = 0.
"""
import numpy as np
from . import reflectivity as M
# --------------------------------------------------------- exact 1-D (point source)
def dwi_point(f, Rfun, p, beam=False, nmin=4000, pts_per_cycle=14):
    """Exact monostatic echo of a point source at height H above a laterally uniform
    seabed:  p_r = i int_0^inf R(kr) exp(2 i kz0 H) kr/kz0 dkr,
    split into a propagating part (kr = k0 sin th) and an evanescent part
    (kr = k0 cosh u).  Rfun(f, kr) returns the seabed reflection coefficient.
    beam=True weights each plane wave by the parametric transmit pattern."""
    H = p['H']
    out = np.empty(len(f), complex)
    for i, fi in enumerate(f):
        k0 = M.k_water(np.array([fi]), p)[0]; k0r = k0.real
        # sampling from the total two-way vertical phase through the stack
        rho, k, h = M.stack(np.array([fi]), 0.0, 1e-3, p, gas=False)
        depth_phase = 2 * (k0r * H + sum(np.real(kk[0]) * hh for kk, hh in zip(k[1:4], h[1:4])))
        n = max(nmin, int(pts_per_cycle * depth_phase / (2 * np.pi)) * 2)
        th = np.linspace(0, np.pi / 2, n)
        kr = k0r * np.sin(th)
        kz0 = np.sqrt(k0**2 - kr**2 + 0j); kz0 = np.where(kz0.imag < 0, -kz0, kz0)
        W = M.beam(np.sin(th), p) if beam else 1.0
        # kr dkr / kz0 = k0r^2 sin cos / kz0 dth  (= k0 sin dth for lossless water)
        g = Rfun(fi, kr) * W * np.exp(2j * kz0 * H) * k0r**2 * np.sin(th) * np.cos(th) / kz0
        I = np.trapezoid(g, th)
        if not beam:
            umax = np.arcsinh(40.0 / (2 * k0r * H))
            u = np.linspace(0, umax, 1500)
            kr = k0r * np.cosh(u)
            kz0 = np.sqrt(k0**2 - kr**2 + 0j); kz0 = np.where(kz0.imag < 0, -kz0, kz0)
            g = Rfun(fi, kr) * np.exp(2j * kz0 * H) * k0r**2 * np.cosh(u) * np.sinh(u) / kz0
            I = I + np.trapezoid(g, u)
        out[i] = 1j * I
    return out

def R_seabed_fun(phi, a, p, gas):
    def R(fi, kr):
        rho, k, h = M.stack(np.array([fi]), phi, a, p, gas)
        k = [kk[0] for kk in k]
        return M.R_recursion(fi, kr, rho, k, h)
    return R

# --------------------------------------------------------- ray Green's function
PLANES = {'seabed': 1, 'L1L2': 2, 'gas_top': 3, 'base': 4}

def _overburden(p, plane='gas_top'):
    """Media between the transducer and a reference plane: water, layer 1, layer 2,
    host sediment of thickness d (for the base of the gas-bearing interval)."""
    n = PLANES[plane]
    c = np.array([p['c0'], p['c1'], p['c2'], p['c2']])[:n]
    rho = np.array([p['rho0'], p['rho1'], p['rho2'], p['rho2']])[:n]
    h = np.array([p['H'], p['h1'], p['h2'], p['d']])[:n]
    dl = lambda K, cc: K * cc / (8.686 * 2 * np.pi * 1000.0)
    delta = np.array([0.0, dl(p['K1'], p['c1']), dl(p['K2'], p['c2']), dl(p['K2'], p['c2'])])[:n]
    return c, rho, h, delta

def ray_table(rho_grid, p, plane='gas_top'):
    """Ray parameter and frequency-independent ray quantities for horizontal offsets
    rho_grid between the transducer and a point on a reference plane."""
    c, rho, h, delta = _overburden(p, plane)
    pmax = 1.0 / c.max() * (1 - 1e-12)
    def offset(q):
        eta = np.sqrt(1 / c[:, None]**2 - q[None, :]**2)
        return np.sum(h[:, None] * q[None, :] / eta, axis=0)
    # invert offset(q) = rho by bisection (offset is monotonic in q)
    lo = np.zeros_like(rho_grid); hi = np.full_like(rho_grid, pmax)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        big = offset(mid) > rho_grid
        hi = np.where(big, mid, hi); lo = np.where(big, lo, mid)
    q = 0.5 * (lo + hi)
    eta = np.sqrt(1 / c[:, None]**2 - q[None, :]**2)                 # (3, n)
    tau = q * rho_grid + np.sum(h[:, None] * eta, axis=0)
    S1 = np.sum(h[:, None] / eta, axis=0)
    S2 = np.sum(h[:, None] / (c[:, None]**2 * eta**3), axis=0)
    Z = rho[:, None] / eta
    Tdn = np.prod(2 * Z[1:] / (Z[:-1] + Z[1:]), axis=0) if len(c) > 1 else 1.0
    Tup = np.prod(2 * Z[:-1] / (Z[:-1] + Z[1:]), axis=0) if len(c) > 1 else 1.0
    amp2 = Tdn * Tup / (eta[0] * np.sqrt(S1 * S2))**2              # G_down G_up amplitude
    # sediment loss: Im(sum kz_j h_j) = w * sum h_j delta_j / (c_j^2 eta_j)
    loss_per_w = np.sum(h[1:, None] * delta[1:, None] / (c[1:, None]**2 * eta[1:]), axis=0)
    path_water = h[0] / (c[0] * eta[0])                              # water path length
    return dict(q=q, tau=tau, amp2=amp2, loss_per_w=loss_per_w, path_water=path_water,
                cos2=c[-1] * eta[-1], sin_w=q * c[0], c_last=c[-1])

def G_ray(f, rho_grid, p, down=True):
    """One-way ray Green's function (for the check against the wavenumber integral)."""
    c, rh, h, delta = _overburden(p)
    t = ray_table(rho_grid, p)
    eta = np.sqrt(1 / c[:, None]**2 - t['q'][None, :]**2)
    Z = rh[:, None] / eta
    T = np.prod(2 * Z[1:] / (Z[:-1] + Z[1:]), axis=0) if down else np.prod(2 * Z[:-1] / (Z[:-1] + Z[1:]), axis=0)
    w = 2 * np.pi * f[:, None]
    aw = M.fg_absorption(f / 1e3, p['T'], p['S'])[:, None] / 1000 / 8.686
    S1 = np.sum(h[:, None] / eta, axis=0); S2 = np.sum(h[:, None] / (c[:, None]**2 * eta**3), axis=0)
    return (T / (eta[0] * np.sqrt(S1 * S2)) * np.exp(1j * w * t['tau'] - w * t['loss_per_w']
                                                       - aw * t['path_water']))

def G_dwi(f, rho, p, down=True, n=60000):
    """One-way Green's function through the overburden by wavenumber integration
    (primary transmission only, as in the ray solution)."""
    from scipy.special import j0
    out = np.empty(len(f), complex)
    for i, fi in enumerate(f):
        rh, k, h = M.stack(np.array([fi]), 0.0, 1e-3, p, gas=False)
        k = [kk[0] for kk in k[:3]]; rh = rh[:3]; w = 2 * np.pi * fi
        k0r = k[0].real
        th = np.linspace(0, np.pi / 2, n); kr = k0r * np.sin(th)
        kz = [np.sqrt(kk**2 - kr**2 + 0j) for kk in k]
        kz = [np.where(z.imag < 0, -z, z) for z in kz]
        Z = [rh[j] * w / kz[j] for j in range(3)]
        if down:
            T = (2 * Z[1] / (Z[0] + Z[1])) * (2 * Z[2] / (Z[1] + Z[2]))
        else:
            T = (2 * Z[0] / (Z[0] + Z[1])) * (2 * Z[1] / (Z[1] + Z[2]))
        ph = kz[0] * p['H'] + kz[1] * p['h1'] + kz[2] * p['h2']
        g = T * np.exp(1j * ph) * j0(kr * rho) * k0r**2 * np.sin(th) * np.cos(th) / kz[0]
        out[i] = 1j * np.trapezoid(g, th)
    return out

# ------------------------------------------------------------- lower stack dR
def dR_lower(f, q, phi, a, p):
    """R_lower(gas) - R_lower(no gas) referenced to the gas-top plane, at kr = w q."""
    f2 = f[:, None]; kr = 2 * np.pi * f2 * q[None, :]
    k2 = M.k_lossy(f2, p['c2'], p['K2']); k4 = M.k_lossy(f2, p['c4'], p['K4'])
    kg, rg = M.k_bubbly(f, phi, a, p); kg = kg[:, None]
    Rg = M.R_recursion(f2, kr, [p['rho2'], rg, p['rho4']], [k2, kg, k4], [None, p['d'], None])
    Rn = M.R_recursion(f2, kr, [p['rho2'], p['rho2'], p['rho4']], [k2, k2, k4], [None, p['d'], None])
    return Rg - Rn

def R_gas_lower(f, q, phi, a, p):
    """Reflection coefficient of [layer 2 | gas layer d | substrate] at the gas-top
    plane (gas-top echo + gas-base echo + their reverberation), kr = w q."""
    f2 = f[:, None]; kr = 2 * np.pi * f2 * q[None, :]
    k2 = M.k_lossy(f2, p['c2'], p['K2']); k4 = M.k_lossy(f2, p['c4'], p['K4'])
    kg, rg = M.k_bubbly(f, phi, a, p); kg = kg[:, None]
    return M.R_recursion(f2, kr, [p['rho2'], rg, p['rho4']], [k2, kg, k4], [None, p['d'], None])

# ------------------------------------------------------------- Kirchhoff kernel
def arc_length(rho, xs, b):
    """Length of the circle of radius rho (centred at the ship nadir, offset xs from
    the pocket centre) that lies inside the pocket disk of radius b."""
    xs = abs(xs)
    if xs < 1e-12:
        return np.where(rho < b, 2 * np.pi * rho, 0.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        cosv = (rho**2 + xs**2 - b**2) / (2 * rho * xs)
    ang = np.arccos(np.clip(cosv, -1, 1))
    L = 2 * rho * ang
    L = np.where(cosv >= 1, 0.0, L)
    L = np.where((cosv <= -1) & (rho < b - xs), 2 * np.pi * rho, L)
    return np.nan_to_num(L)

def r_interface(f, q, plane, p):
    """Plane-wave reflection coefficient of a single flat interface at kr = w q."""
    upper, lower = {'seabed': (('c0', 'rho0', None), ('c1', 'rho1', 'K1')),
                    'L1L2': (('c1', 'rho1', 'K1'), ('c2', 'rho2', 'K2')),
                    'base': (('c2', 'rho2', 'K2'), ('c4', 'rho4', 'K4'))}[plane]
    f2 = f[:, None]; w = 2 * np.pi * f2; kr = w * q[None, :]
    def kz_Z(cn, rn, Kn):
        k = M.k_water(f2, p) if Kn is None else M.k_lossy(f2, p[cn], p[Kn])
        kz = np.sqrt(k**2 - kr**2 + 0j); kz = np.where(kz.imag < 0, -kz, kz)
        return p[rn] * w / kz
    Z1, Z2 = kz_Z(*upper), kz_Z(*lower)
    return (Z2 - Z1) / (Z2 + Z1)

def kirchhoff_kernel(f, rho_grid, phi, a, p, beam=True, dtype=np.complex64, plane='gas_top'):
    """K(f, rho) such that p_K(x_s, f) = K @ (L(rho; x_s) * drho).
    plane='gas_top' uses dR of the pocket; other planes use the flat-interface r."""
    t = ray_table(rho_grid, p, plane)
    w = 2 * np.pi * f[:, None]
    k0 = w[:, 0] / p['c0']
    aw = M.fg_absorption(f / 1e3, p['T'], p['S'])[:, None] / 1000 / 8.686
    B = M.beam(t['sin_w'], p) if beam else 1.0
    geom = (B * t['cos2'] * t['amp2'])[None, :]
    K = np.empty((len(f), len(rho_grid)), dtype)
    for s in range(0, len(f), 64):                       # chunk over frequency
        sl = slice(s, s + 64)
        dR = (R_gas_lower(f[sl], t['q'], phi, a, p) if plane == 'gas_top'
              else r_interface(f[sl], t['q'], plane, p))
        ph = np.exp(2j * w[sl] * t['tau'][None, :] - 2 * w[sl] * t['loss_per_w'][None, :]
                    - 2 * aw[sl] * t['path_water'][None, :])
        K[sl] = (-1j * k0[sl, None] / (2 * np.pi)) * dR * geom * ph
    return K

def pocket_response(f, xs_list, b, phi, a, p, beam=True, drho=None, taper=None):
    """Kirchhoff pocket term p_K(x_s, f) for every ship position (array nf x nx)."""
    fmax = f.max()
    if drho is None:
        drho = np.pi / (8 * 2 * np.pi * fmax / p['c2'])  # <= 1/16 of the fastest horizontal wavelength
    rmax = max(abs(x) for x in xs_list) + b
    rho = np.arange(drho / 2, rmax + drho, drho)
    Lm = np.stack([arc_length(rho, xs, b) for xs in xs_list], axis=1) * drho
    if taper is not None:                                 # smooth outer edge (infinite-pocket test)
        r0, r1 = taper
        w = np.where(rho < r0, 1.0, np.where(rho > r1, 0.0,
                     0.5 * (1 + np.cos(np.pi * (rho - r0) / (r1 - r0)))))
        Lm = Lm * w[:, None]
    # gas stack added at the gas-top plane, host-base echo removed at the base plane,
    # each with its own ray Green's function (correct spreading for both depths)
    Kg = kirchhoff_kernel(f, rho, phi, a, p, beam, plane='gas_top')
    out = (Kg @ Lm.astype(Kg.dtype)).astype(complex); del Kg
    Kb = kirchhoff_kernel(f, rho, phi, a, p, beam, plane='base')
    out -= (Kb @ Lm.astype(Kb.dtype)).astype(complex)
    return out

def flat_primaries(f, p, beam=True, rmax=None, taper_frac=0.6):
    """Primary echoes of the flat interfaces (seabed, layer 1/2, base of the host
    interval) by the same ray-Kirchhoff integral over infinite planes, so that the
    background and the pocket share one beam treatment.  Returns dict plane -> (nf,)."""
    out = {}
    drho = np.pi / (8 * 2 * np.pi * f.max() / p['c2'])
    if rmax is None:
        # beam: integrate to where the pattern has decayed; omni: wide, smoothly tapered
        rmax = 40.0 if beam else 160.0
    rho = np.arange(drho / 2, rmax, drho)
    r0 = taper_frac * rmax
    wt = np.where(rho < r0, 1.0, 0.5 * (1 + np.cos(np.pi * (rho - r0) / (rmax - r0))))
    L = 2 * np.pi * rho * drho * wt
    for plane in ('seabed', 'L1L2', 'base'):
        K = kirchhoff_kernel(f, rho, 0.0, 1e-3, p, beam, plane=plane)
        out[plane] = (K @ L.astype(K.dtype)).astype(complex)
    return out

# ------------------------------------------------------------- time sections
def section(f, P1D, PK, p):
    """Fourier synthesis of p_1D + p_K for every ship position; t from the seabed echo.
    P1D: (nf,) exact layered echo (no gas) ; PK: (nf, nx)."""
    F = M.source_spectrum(f, p)
    X = F[:, None] * (P1D[:, None] + PK)
    X *= (np.exp(-2j * 2 * np.pi * f * p['H'] / p['c0']) * 2 * p['H'])[:, None]
    df = f[1] - f[0]
    n0 = int(round(f[0] / df))
    N = 8 * (n0 + len(f))
    spec = np.zeros((N, X.shape[1]), complex); spec[n0:n0 + len(f)] = X
    z = np.fft.fft(spec, axis=0) * df * 2
    t = np.arange(N) / (N * df)
    return t, z
