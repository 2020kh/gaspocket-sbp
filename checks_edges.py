"""Verification of edges.py (finite gas pocket)."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import numpy as np
from scipy.integrate import quad
from gaspocket import reflectivity as M
from gaspocket import edges as E
P = dict(M.PAR)
ok = True
def report(name, err, tol):
    global ok
    flag = 'PASS' if err < tol else 'FAIL'
    ok &= bool(err < tol)
    print(f'{flag}  {name:66s} err = {err:.2e} (tol {tol:.0e})', flush=True)

# 1. Exact wavenumber integral: rigid / pressure-release plane gives the image source
fs = np.array([2e3, 10e3, 18e3])
for Rc in (1.0, -1.0):
    pr = E.dwi_point(fs, lambda fi, kr: Rc * np.ones_like(kr), P)
    k0 = M.k_water(fs, P)
    ex = Rc * np.exp(2j * k0 * P['H']) / (2 * P['H'])
    report(f'wavenumber integral = image source (R = {Rc:+.0f})', np.max(np.abs(pr / ex - 1)), 2e-3)

# 2. Ray Green's function through water / layer 1 / layer 2 vs wavenumber integral
for fi in (3e3, 8e3):
    for rho in (0.0, 10.0, 30.0):
        gr = E.G_ray(np.array([fi]), np.array([rho]), P)[0, 0]
        gd = E.G_dwi(np.array([fi]), rho, P, n=120000)[0]
        report(f'ray Green fn = wavenumber integral (f={fi/1e3:g} kHz, rho={rho:g} m)',
               abs(gr / gd - 1), 2e-2)

# 3. Homogeneous medium, disk of radius b on axis, R = 1: Kirchhoff code path vs
#    closed-form Kirchhoff integral  -i k z int_z^{re} exp(2ikr)/r^2 dr
Ph = dict(P, c1=P['c0'], rho1=P['rho0'], K1=0.0, c2=P['c0'], rho2=P['rho0'], K2=0.0, T=10.0, S=0.0)
z = Ph['H'] + Ph['h1'] + Ph['h2']
for fi, b in ((2e3, 8.0), (6e3, 15.0)):
    k = 2 * np.pi * fi / Ph['c0']
    re_ = np.hypot(z, b)
    I = (quad(lambda r: np.cos(2 * k * r) / r**2, z, re_, limit=2000)[0]
         + 1j * quad(lambda r: np.sin(2 * k * r) / r**2, z, re_, limit=2000)[0])
    ex = -1j * k * z * I
    drho = 2e-3
    rho = np.arange(drho / 2, b + 4 * drho, drho)
    t = E.ray_table(rho, Ph)
    L = E.arc_length(rho, 0.0, b) * drho
    w = 2 * np.pi * fi
    num = (-1j * k / (2 * np.pi)) * np.sum(t['cos2'] * t['amp2'] * np.exp(2j * w * t['tau']) * L)
    report(f'Kirchhoff disk on axis = closed form (f={fi/1e3:g} kHz, b={b:g} m)', abs(num / ex - 1), 5e-3)

# 4. Off-axis disk: arc-length reduction vs brute-force 2-D quadrature (homogeneous)
fi, b = 3e3, 10.0; k = 2 * np.pi * fi / Ph['c0']; w = 2 * np.pi * fi
for xs in (5.0, 10.0, 18.0):
    drho = 2e-3
    rho = np.arange(max(drho / 2, xs - b - 0.1), xs + b + 0.1, drho)
    t = E.ray_table(rho, Ph)
    L = E.arc_length(rho, xs, b) * drho
    num = np.sum(t['cos2'] * t['amp2'] * np.exp(2j * w * t['tau']) * L)
    g = np.linspace(-b, b, 4001); X, Y = np.meshgrid(g, g); dA = (g[1] - g[0])**2
    inside = X**2 + Y**2 <= b**2
    r = np.sqrt((X - xs)**2 + Y**2 + z**2)
    brute = np.sum((z / r) * np.exp(2j * k * r) / r**2 * inside) * dA
    report(f'arc-length reduction = 2-D quadrature (x_s={xs:g} m, b={b:g} m)', abs(num / brute - 1), 1e-2)

# 5. Infinite pocket (tapered at 60-100 m), omni source: Kirchhoff primary = exact
#    layered difference.  With an impedance-matched overburden there are no
#    gas/seabed multiples, so the two must agree; with the real overburden the
#    difference is the multiples (Kirchhoff keeps primaries only) and is reported.
fs = np.array([3e3, 6e3, 10e3, 15e3])
Pm = dict(P, rho1=P['rho0'] * P['c0'] / P['c1'], rho2=P['rho0'] * P['c0'] / P['c2'])
for label, Pq, tol in (('matched overburden', Pm, 2e-2), ('real overburden', P, None)):
    for phi in (1e-3, 1e-2):
        pk = E.pocket_response(fs, [0.0], 200.0, phi, 1e-3, Pq, beam=False, taper=(60.0, 100.0))[:, 0]
        pg = E.dwi_point(fs, E.R_seabed_fun(phi, 1e-3, Pq, True), Pq)
        pn = E.dwi_point(fs, E.R_seabed_fun(0.0, 1e-3, Pq, False), Pq)
        err = np.abs(pk / (pg - pn) - 1)
        if tol:
            # physical-optics error is O(1/kR): largest at the lowest frequency
            print(f'      {label}, phi={phi:g}: per-frequency error {np.round(err, 4)} at {fs/1e3} kHz')
            report(f'infinite pocket = exact, {label} (omni, phi={phi:g}, f >= 6 kHz)',
                   err[fs >= 6e3].max(), 5e-3)
            report(f'infinite pocket = exact, {label} (omni, phi={phi:g}, all f)', err.max(), 4e-2)
        else:
            print(f'      (info) {label}, phi={phi:g}: |Kirchhoff/exact - 1| per frequency '
                  f'{np.round(err, 3)}  <- gas/seabed multiples, not in the primary')

# 6. Flat-interface primaries by the same Kirchhoff integral vs exact half-space echo
Rhs = lambda fi, kr: E.r_interface(np.array([fi]), kr / (2 * np.pi * fi), 'seabed', P)[0]
ex = E.dwi_point(fs, Rhs, P)
kp = E.flat_primaries(fs, P, beam=False)['seabed']
report('seabed primary by Kirchhoff = exact half-space echo (omni)', np.max(np.abs(kp / ex - 1)), 1e-2)
kb = E.flat_primaries(fs, P, beam=True)['seabed']
print('      (info) beam / omni seabed echo amplitude:', np.round(np.abs(kb / kp), 3),
      'at', fs / 1e3, 'kHz (footprint smaller than the Fresnel zone at low f)')

print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
