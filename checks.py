"""Verification of reflectivity.py against analytic limits and an independent solver."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import numpy as np
from gaspocket import reflectivity as M
P = dict(M.PAR)
f = np.linspace(500, 30e3, 600)
ok = True
def report(name, err, tol):
    global ok
    flag = 'PASS' if err < tol else 'FAIL'
    ok &= err < tol
    print(f'{flag}  {name:62s} max err = {err:.2e} (tol {tol:.0e})')

# 1. Recursion vs propagator matrix, gas present, oblique and normal incidence.
#    The propagator matrix overflows when exp(Im k_gas d) exceeds ~1e300 (phi = 1e-2,
#    d = 4 m near resonance) -- the classical instability that is the reason the
#    production code uses the recursion.  For phi = 1e-2 the check uses d = 0.3 m.
for phi in (1e-4, 1e-3, 1e-2):
    Pc = dict(P, d=0.3) if phi >= 1e-2 else P
    rho, k, h = M.stack(f, phi, 1e-3, Pc)
    for sth in (0.0, 0.05, 0.3):
        kr = k[0].real * sth
        e = np.max(np.abs(M.R_recursion(f, kr, rho, k, h) - M.R_propagator(f, kr, rho, k, h)))
        report(f'recursion = propagator matrix (phi={phi:g}, sin th={sth})', e, 1e-10)

# 2. Single interface: stack collapses to Rayleigh coefficient when layers copy water
Q = dict(P, c1=P['c0'], rho1=P['rho0'], K1=0.0, c2=P['c0'], rho2=P['rho0'], K2=0.0,
         c4=P['c0'], rho4=P['rho0'], K4=0.0, T=10.0)
rho, k, h = M.stack(f, 0.0, 1e-3, Q, gas=False)
k = [np.real(kk) + 0j for kk in k]
report('transparent stack gives R = 0', np.max(np.abs(M.R_recursion(f, 0.0, rho, k, h))), 1e-12)

# 3. Lossless stack conserves energy: |R| = 1 for total reflection is not
#    available, so check |R|^2 + (Z0/Z4)|T|^2 = 1 through the propagator
rho, k, h = M.stack(f, 0.0, 1e-3, dict(P, K1=0, K2=0, K4=0), gas=False)
k = [np.real(kk) + 0j for kk in k]
w = 2 * np.pi * f
kz = k  # normal incidence
p_, v = np.ones_like(f, complex), kz[-1] / (rho[-1] * w)
for j in (3, 2, 1):
    c, s, Y = np.cos(kz[j] * h[j]), np.sin(kz[j] * h[j]), kz[j] / (rho[j] * w)
    p_, v = p_ * c - 1j * v / Y * s, v * c - 1j * Y * p_ * s
Y0 = kz[0] / (rho[0] * w); A = 0.5 * (p_ + v / Y0); B = 0.5 * (p_ - v / Y0)
R, T = B / A, 1 / A
flux = np.abs(R)**2 + (rho[0] * Q['c0'] * 0 + rho[0] * P['c0']) / (rho[-1] * P['c4']) * np.abs(T)**2
report('energy conservation, lossless 5-medium stack', np.max(np.abs(flux - 1)), 1e-12)

# 4. phi -> 0 recovers the gas-free stack
rho0_, k0_, h0_ = M.stack(f, 0.0, 1e-3, P, gas=False)
rho1_, k1_, h1_ = M.stack(f, 1e-12, 1e-3, P)
e = np.max(np.abs(M.R_recursion(f, 0.0, rho1_, k1_, h1_) - M.R_recursion(f, 0.0, rho0_, k0_, h0_)))
report('phi -> 1e-12 reproduces the gas-free stack', e, 1e-6)

# 5. Low-frequency limit equals Wood's equation (G = 0, no loss, isothermal gas)
#    (very large thermal diffusivity forces the isothermal limit; Commander-Prosperetti
#    uses the host density, Wood the mixture density, so they differ by O(phi))
Pw = dict(P, G=0.0, eta=0.0, K2=0.0, sigma=0.0, Dth_atm=1.0)
fl = np.array([5.0, 10.0, 20.0])
for phi in (1e-4, 1e-3, 1e-2):
    kb, _ = M.k_bubbly(fl, phi, 1e-3, Pw)
    kw = M.wood_k(fl, phi, Pw, polytropic=1.0)
    report(f'low-f limit = Wood, isothermal (phi={phi:g})', np.max(np.abs(kb.real / kw - 1)), max(1e-3, phi))
Pw = dict(Pw, Dth_atm=2.2e-5)

# 6. Resonance equals Minnaert (adiabatic, G = 0, sigma = 0) for a large bubble
for a in (2e-3, 5e-3):
    w0sq, _ = M.bubble_params(np.array([1e4]), a, dict(Pw, Dth_atm=1e-12))
    fm = np.sqrt(3 * P['gam'] * M.gas_pressure(P) / P['rho2']) / (2 * np.pi * a)
    report(f'natural frequency = Minnaert, adiabatic (a={a*1e3:g} mm)',
           abs(np.sqrt(w0sq[0]) / (2 * np.pi) / fm - 1), 1e-6)

# 7. Causality/attenuation sign: Im k > 0 everywhere
for phi in (1e-4, 1e-3, 1e-2):
    kb, _ = M.k_bubbly(f, phi, 1e-3, P)
    report(f'Im k_gas > 0 (decay), phi={phi:g}', float(np.sum(kb.imag <= 0)), 0.5)

# 8. Beam-weighted wavenumber integral converges to the normal-incidence image source
#    in the far field of the beam (k*2H*theta_b^2/2 >> 1).  At H = 50 m and 2 kHz this
#    parameter is ~0.7, so the far-field parametric pattern cannot be used as an
#    angular-spectrum weight there; the traces therefore use the normal-incidence
#    limit, which is exact for plane layers and a far-field (virtual-array) source.
#    The near-field correction decays like 1/H, so the error must fall ~4x from 4 to 16 km.
fs = np.linspace(2e3, 18e3, 5)
for phi in (0.0, 1e-3):
    errs = []
    for H in (4000.0, 16000.0):
        PH = dict(P, H=H)
        pn, _ = M.response_normal(fs, phi, 1e-3, PH, gas=phi > 0)
        pd = M.response_dwi(fs, phi, 1e-3, PH, gas=phi > 0, ntheta=200001)
        errs.append(np.max(np.abs(pd / pn - 1)))
    print(f'      DWI vs normal, phi={phi:g}: error {errs[0]:.3e} (H=4 km), {errs[1]:.3e} (H=16 km)')
    report(f'DWI -> normal incidence as 1/H (error ratio 4 km/16 km ~ 4), phi={phi:g}',
           abs(errs[0] / errs[1] / 4 - 1), 0.15)
pn, _ = M.response_normal(fs, 1e-3, 1e-3, P)
pd = M.response_dwi(fs, 1e-3, 1e-3, P)
print(f'      (info) H = 50 m: |DWI/normal| = {np.abs(pd/pn).min():.2f}..{np.abs(pd/pn).max():.2f}'
      ' -- near field of the beam at low frequency')

print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
