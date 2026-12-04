"""check_FB_asym.py -- footprint factor F_B for a ray with unequal transmit and receive
paths (S_a != S_b), by direct integration over an infinite flat reflector:
    F_B = int W(rho; S_a) exp(i w rho^2 (1/S_a + 1/S_b)/2) rho drho
          / int exp(i w rho^2 (1/S_a + 1/S_b)/2) rho drho        (paraxial legs)
compared with
    (i)  beta = w (S_a + S_b) / (2 c0^2)                      (derived, Appendix B)
    (ii) beta = (w/2)(1/S_a + 1/S_b)(S_a/c0)^2               (invmodel.py so far)
both in F = 2 i beta int B e^{-i beta u^2} u du."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import numpy as np
from gaspocket import reflectivity as M
from gaspocket import multiples as X
P = dict(M.PAR)
c0 = P['c0']
def F_closed(f, beta):
    u = np.linspace(0, 0.35, 20000)
    taper = 0.5 * (1 + np.cos(np.pi * np.clip((u - 0.8 * 0.35) / (0.2 * 0.35), 0, 1)))
    g = M.beam(u, P) * taper * np.exp(-1j * beta * u**2) * u
    return 2j * beta * np.trapezoid(g, u)

Sa = 50 * 1500 + 5 * 1490 + 10 * 1650            # primary to the gas top
for Sb in (Sa, Sa + 2 * 5 * 1490, Sa + 2 * 10 * 1650):
    for f in (1.5e3, 3e3, 6e3, 12e3):
        w = 2 * np.pi * f
        rmax = X.beam_rmax(Sa, 1.0e3, P) * 1.6
        rho = np.linspace(1e-3, rmax, 400000)
        tab = X.beam_W_table(np.array([f]), Sa, rho.max(), P)
        W = X.beam_W(np.array([f]), [0], rho, Sa, tab, P)[0]
        b = 0.5 * w * (1 / Sa + 1 / Sb)
        taper = np.where(rho < 0.6 * rmax, 1.0, 0.5 * (1 + np.cos(np.pi * (rho - 0.6 * rmax) / (0.4 * rmax))))
        num = np.trapezoid(W * np.exp(1j * w * rho**2 / (2 * Sa)) * np.exp(1j * w * rho**2 / (2 * Sb)) * taper * rho, rho)
        den = 1j / (2 * b)                       # int_0^inf exp(i b rho^2) rho drho
        Fnum = num / den
        F1 = F_closed(f, w * (Sa + Sb) / (2 * c0**2))
        F2 = np.conj(F_closed(f, -0.5 * w * (1 / Sa + 1 / Sb) * (Sa / c0)**2).conj())  # code form: conj of ray form
        F2 = np.conj(2 * (0.5 * w * (1 / Sa + 1 / Sb) * (Sa / c0)**2) / 1j *
                     np.trapezoid(M.beam(np.linspace(0, .35, 20000), P) * np.exp(1j * 0.5 * w * (1 / Sa + 1 / Sb) * (Sa / c0)**2 * np.linspace(0, .35, 20000)**2) * np.linspace(0, .35, 20000), np.linspace(0, .35, 20000)))
        print(f'Sb/Sa={Sb/Sa:.3f} f={f/1e3:5.1f} kHz  numeric {Fnum:.4f}  derived {F1:.4f} (err {abs(F1/Fnum-1):.1e})'
              f'  code {F2:.4f} (err {abs(F2/Fnum-1):.1e})', flush=True)
