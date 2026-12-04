"""
reflectivity.py -- forward model for a large gas pocket beneath a two-layer
seabed, illuminated by a parametric sub-bottom profiler (monostatic).

Solution technique (reflectivity method, Jensen et al. 2011, Ch. 4):
  1. complex wavenumber of every layer at every frequency; the gas-charged
     layer is an effective bubbly medium (Commander & Prosperetti 1989 with the
     sediment shear modulus of Anderson & Hampton 1980) including bubble
     resonance, thermal, viscous and radiation damping;
  2. plane-wave reflection coefficient of the stack by the upward recursion
     (checked against an independent propagator-matrix solution);
  3. field at the transducer by wavenumber (angle) integration over the
     parametric beam, or by the normal-incidence image-source limit;
  4. time-domain trace by Fourier synthesis with the parametric pulse spectrum.

Conventions: time dependence exp(-i w t) (Im k > 0 means decay), z downward,
pressure reflection coefficients.

Stack (index):  0 water half-space (source/receiver at height H above seabed)
                1 layer 1 (h1)       2 layer 2 above the gas (h2)
                3 gas-charged layer (d, host = layer-2 sediment)
                4 substrate half-space
"""
import numpy as np
from scipy.special import j1

# ------------------------------------------------------------------ parameters
PAR = dict(
    # water
    c0=1500.0, rho0=1025.0, H=50.0, T=10.0, S=35.0,
    # layer 1 (soft mud) and layer 2 (silty clay, also host of the gas)
    # K: intrinsic attenuation, dB/m/kHz (Hamilton-type values for fine sediments)
    c1=1490.0, rho1=1500.0, h1=5.0, K1=0.05,
    c2=1650.0, rho2=1800.0, h2=10.0, K2=0.10,
    # gas-charged layer and substrate
    d=4.0,
    c4=1750.0, rho4=1950.0, K4=0.20,
    # gas and bubble dynamics (methane in fine sediment)
    gam=1.31,          # ratio of specific heats of methane
    Dth_atm=2.2e-5,    # thermal diffusivity of methane at 1 atm (m^2/s)
    sigma=0.072,       # surface tension (N/m)
    G=1.0e6,           # sediment shear modulus restraining the bubble wall (Pa)
    eta=5.0,           # effective shear viscosity of the sediment frame (Pa s)
    patm=101325.0, g=9.81,
    # parametric source
    f1=100e3, f2=110e3, a_tr=0.15, fc=10e3, BW=8e3,
)

# --------------------------------------------------------------- utilities
def fg_absorption(f_khz, T=10.0, S=35.0, Dkm=0.0, pH=8.0):
    """Francois-Garrison seawater absorption (dB/km)."""
    c = 1412 + 3.21 * T + 1.19 * S + 0.0167 * Dkm * 1000
    A1 = 8.86 / c * 10**(0.78 * pH - 5); f1 = 2.8 * np.sqrt(S / 35) * 10**(4 - 1245 / (T + 273))
    A2 = 21.44 * S / c * (1 + 0.025 * T); P2 = 1 - 1.37e-4 * Dkm * 1000 + 6.2e-9 * (Dkm * 1000)**2
    f2 = 8.17 * 10**(8 - 1990 / (T + 273)) / (1 + 0.0018 * (S - 35))
    A3 = 4.937e-4 - 2.59e-5 * T + 9.11e-7 * T**2 - 1.5e-8 * T**3
    P3 = 1 - 3.83e-5 * Dkm * 1000 + 4.9e-10 * (Dkm * 1000)**2
    f = f_khz
    return (A1 * f1 * f**2 / (f1**2 + f**2) + A2 * P2 * f2 * f**2 / (f2**2 + f**2)
            + A3 * P3 * f**2)

def k_lossy(f, c, K):
    """Wavenumber of a sediment with attenuation K dB/m/kHz (constant Q),
    exp(-iwt) convention."""
    delta = K * c / (8.686 * 2 * np.pi * 1000.0)
    return 2 * np.pi * f / c * (1 + 1j * delta)

def k_water(f, p=PAR):
    alpha = fg_absorption(f / 1e3, p['T'], p['S']) / 1000.0 / 8.686   # Np/m
    return 2 * np.pi * f / p['c0'] + 1j * alpha

def gas_pressure(p=PAR):
    """Hydrostatic pore pressure at the top of the gas layer (Pa)."""
    return p['patm'] + p['rho0'] * p['g'] * (p['H'] + p['h1'] + p['h2'])

# ------------------------------------------------- bubbly sediment (step 1)
def phi_thermal(f, a, pb, p=PAR):
    """Prosperetti's complex polytropic function Phi (exp(+iwt) convention)."""
    w = 2 * np.pi * f
    D = p['Dth_atm'] * p['patm'] / pb            # diffusivity scales as 1/pressure
    chi = D / (w * a**2)
    s = np.sqrt(1j / chi)
    # s*coth(s) evaluated stably for large |s|
    with np.errstate(over='ignore', invalid='ignore'):
        scoth = np.where(np.abs(s) > 20, s, s / np.tanh(s))
    g = p['gam']
    return 3 * g / (1 - 3 * (g - 1) * 1j * chi * (scoth - 1))

def bubble_params(f, a, p=PAR, host_c=None, host_rho=None):
    """Natural angular frequency w0^2 and damping b (1/s) of a bubble of radius a
    embedded in the host sediment (Commander-Prosperetti + shear modulus G)."""
    rho = p['rho2'] if host_rho is None else host_rho
    c = p['c2'] if host_c is None else host_c
    w = 2 * np.pi * f
    pb = gas_pressure(p) + 2 * p['sigma'] / a
    Ph = phi_thermal(f, a, pb, p)
    w0sq = (pb * Ph.real - 2 * p['sigma'] / a + 4 * p['G']) / (rho * a**2)
    b = (2 * p['eta'] / (rho * a**2)                     # viscous (sediment frame)
         + pb * Ph.imag / (2 * rho * w * a**2)           # thermal
         + w**2 * a / (2 * c))                           # acoustic radiation
    return w0sq, b

def k_bubbly(f, phi, a, p=PAR):
    """Effective complex wavenumber (exp(-iwt)) and density of the gas layer.
    phi : gas volume fraction; a : bubble radius (scalar), or arrays (a_i, phi_i)
    for a discrete size distribution."""
    f = np.asarray(f, float)
    a = np.atleast_1d(a); phi = np.atleast_1d(phi) * np.ones_like(a)
    w = 2 * np.pi * f
    ks = np.conj(k_lossy(f, p['c2'], p['K2']))           # host, exp(+iwt)
    ksq = ks**2
    for ai, phii in zip(a, phi):
        N = phii / (4.0 / 3.0 * np.pi * ai**3)
        w0sq, b = bubble_params(f, ai, p)
        ksq = ksq + 4 * np.pi * w**2 * ai * N / (w0sq - w**2 + 2j * b * w)
    k = np.sqrt(ksq)
    k = np.where(k.real < 0, -k, k)                      # forward-going branch
    rho = (1 - phi.sum()) * p['rho2']
    return np.conj(k), rho                               # back to exp(-iwt)

def wood_k(f, phi, p=PAR, polytropic=1.0):
    """Low-frequency (Wood) limit, for checking k_bubbly when G = 0."""
    kap = (1 - phi) / (p['rho2'] * p['c2']**2) + phi / (polytropic * gas_pressure(p))
    rho = (1 - phi) * p['rho2']
    return 2 * np.pi * f * np.sqrt(rho * kap)

# --------------------------------------------- layered stack (step 2)
def stack(f, phi, a, p=PAR, gas=True):
    """Lists (rho_j, k_j(f)) for the 5 media and thicknesses of media 1..3."""
    if gas and np.any(np.atleast_1d(phi) > 0):
        kg, rg = k_bubbly(f, phi, a, p)
    else:
        kg, rg = k_lossy(f, p['c2'], p['K2']), p['rho2']
    rho = [p['rho0'], p['rho1'], p['rho2'], rg, p['rho4']]
    k = [k_water(f, p), k_lossy(f, p['c1'], p['K1']), k_lossy(f, p['c2'], p['K2']),
         kg, k_lossy(f, p['c4'], p['K4'])]
    h = [None, p['h1'], p['h2'], p['d'], None]
    return rho, k, h

def _kz(k, kr):
    kz = np.sqrt(k**2 - kr**2 + 0j)
    return np.where(kz.imag < 0, -kz, kz)

def R_recursion(f, kr, rho, k, h):
    """Reflection coefficient at the seabed seen from the water.
    f and kr broadcast together (kr = 0 gives normal incidence)."""
    w = 2 * np.pi * f
    n = len(rho)
    kz = [_kz(kj, kr) for kj in k]
    Z = [rho[j] * w / kz[j] for j in range(n)]
    R = (Z[n - 1] - Z[n - 2]) / (Z[n - 1] + Z[n - 2])
    for j in range(n - 3, -1, -1):
        r = (Z[j + 1] - Z[j]) / (Z[j + 1] + Z[j])
        Rd = R * np.exp(2j * kz[j + 1] * h[j + 1])
        R = (r + Rd) / (1 + r * Rd)
    return R

def R_propagator(f, kr, rho, k, h):
    """Independent check: 2x2 propagator matrix for (p, v_z)."""
    w = 2 * np.pi * f
    n = len(rho)
    kz = [_kz(kj, kr) for kj in k]
    # bottom half-space: down-going wave only, amplitude 1 at its top
    p_ = np.ones_like(kz[-1]); v = kz[-1] / (rho[-1] * w)
    for j in range(n - 2, 0, -1):         # propagate up through finite layers
        c = np.cos(kz[j] * h[j]); s = np.sin(kz[j] * h[j]); Y = kz[j] / (rho[j] * w)
        # p(top) = p cos + i (v/Y) sin ;  v(top) = v cos + i Y p sin   (exp(-iwt))
        p_, v = p_ * c - 1j * v / Y * s, v * c - 1j * Y * p_ * s
    Y0 = kz[0] / (rho[0] * w)
    # water: p = A + B, v = Y0 (A - B), A incident (down), B reflected
    A = 0.5 * (p_ + v / Y0); B = 0.5 * (p_ - v / Y0)
    return B / A

# --------------------------------------------- parametric source (step 3)
def source_spectrum(f, p=PAR):
    """Normalised parametric difference-frequency spectrum (as in v11)."""
    sig = p['BW'] / (2 * np.sqrt(2 * np.log(2)))
    F = (f / p['fc'])**2 * np.exp(-(f - p['fc'])**2 / (2 * sig**2))
    return F / F.max()

def beam(sin_t, p=PAR):
    """Parametric directivity: product of the primary piston patterns."""
    out = np.ones_like(sin_t, dtype=float)
    for fn in (p['f1'], p['f2']):
        x = 2 * np.pi * fn / p['c0'] * p['a_tr'] * np.abs(sin_t)
        with np.errstate(invalid='ignore', divide='ignore'):
            out = out * np.where(x < 1e-9, 1.0, 2 * j1(x) / x)
    return out

def response_normal(f, phi, a, p=PAR, gas=True):
    """Monostatic echo spectrum, normal-incidence image-source limit."""
    rho, k, h = stack(f, phi, a, p, gas)
    R = R_recursion(f, 0.0, rho, k, h)
    return R * np.exp(2j * k[0] * p['H']) / (2 * p['H']), R

def response_dwi(f, phi, a, p=PAR, gas=True, theta_max=None, ntheta=4001):
    """Monostatic echo spectrum by angle (wavenumber) integration over the beam:
    p_r = i k0 int R(theta) B(sin theta) exp(2 i k0 H cos theta) sin theta dtheta,
    i.e. the Sommerfeld integral weighted by the transmit pattern."""
    if theta_max is None:
        s = np.linspace(0, 0.5, 20001)
        b = np.abs(beam(s, p))
        theta_max = np.arcsin(s[np.argmax(b < 1e-4)]) if np.any(b < 1e-4) else 0.5
    th = np.linspace(0, theta_max, ntheta)
    taper = 0.5 * (1 + np.cos(np.pi * th / theta_max))
    W = beam(np.sin(th), p) * taper * np.sin(th)
    out = np.empty(len(f), complex)
    for i, fi in enumerate(f):
        rho, k, h = stack(np.array([fi]), phi, a, p, gas)
        k = [kk[0] if np.ndim(kk) else kk for kk in k]
        kr = k[0].real * np.sin(th)
        R = R_recursion(fi, kr, rho, k, h)
        kz0 = _kz(k[0], kr)
        integrand = R * W * np.exp(2j * kz0 * p['H'])
        out[i] = 1j * k[0] * np.trapezoid(integrand, th)
    return out

# --------------------------------------------- Fourier synthesis (step 4)
def trace(phi, a, p=PAR, gas=True, df=5.0, fmax=40e3, method='normal',
          return_analytic=False):
    """Time trace p(t) and envelope; t measured from the seabed echo (s)."""
    f = np.arange(df, fmax + df / 2, df)
    F = source_spectrum(f, p)
    keep = F > 1e-6
    X = np.zeros(len(f), complex)
    if method == 'normal':
        X[keep] = F[keep] * response_normal(f[keep], phi, a, p, gas)[0]
    else:
        X[keep] = F[keep] * response_dwi(f[keep], phi, a, p, gas)
    # remove the water path delay so t = 0 is the seabed echo
    X *= np.exp(-2j * 2 * np.pi * f * p['H'] / p['c0']) * 2 * p['H']
    N = 2 * len(f) * 4
    spec = np.zeros(N, complex); spec[1:len(f) + 1] = X
    z = np.fft.fft(spec) * df * 2        # sum X e^{-i w t}: analytic signal
    t = np.arange(N) / (N * df)
    if return_analytic:
        return t, z
    return t, z.real, np.abs(z)

def interface_times(p=PAR, cg=None):
    """Two-way times (s, from the seabed) of the interfaces below the seabed."""
    t1 = 2 * p['h1'] / p['c1']
    t2 = t1 + 2 * p['h2'] / p['c2']
    out = dict(seabed=0.0, L1L2=t1, gas_top=t2)
    if cg is not None:
        out['gas_base'] = t2 + 2 * p['d'] / cg
    return out
