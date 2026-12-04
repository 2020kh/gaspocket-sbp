"""Fast verification tests of gaspocket (about 1 min).  Each test compares a component
with an independent solution; the full verification suite, with tighter settings and the
finite-pocket tests, is scripts/checks*.py (Table 2 and Supplementary Sect. S1).

Run:  python tests/test_kernels.py      or      python -m pytest tests
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from gaspocket import reflectivity as M      # noqa: E402
from gaspocket import edges as E             # noqa: E402
from gaspocket import multiples as X         # noqa: E402
from gaspocket import invmodel as IM         # noqa: E402

P = dict(M.PAR)


def test_recursion_equals_propagator_matrix():
    f = np.linspace(500, 30e3, 300)
    for phi in (1e-4, 1e-3, 1e-2):
        p = dict(P, d=0.3) if phi >= 1e-2 else P      # propagator overflows for thick lossy layers
        rho, k, h = M.stack(f, phi, 1e-3, p)
        for s in (0.0, 0.3):
            kr = k[0].real * s
            err = np.max(np.abs(M.R_recursion(f, kr, rho, k, h) - M.R_propagator(f, kr, rho, k, h)))
            assert err < 1e-10, (phi, s, err)


def test_transparent_stack_gives_no_echo():
    Q = dict(P, c1=P['c0'], rho1=P['rho0'], K1=0.0, c2=P['c0'], rho2=P['rho0'], K2=0.0,
             c4=P['c0'], rho4=P['rho0'], K4=0.0)
    f = np.linspace(500, 30e3, 50)
    rho, k, h = M.stack(f, 0.0, 1e-3, Q, gas=False)
    k = [np.real(kk) + 0j for kk in k]
    assert np.max(np.abs(M.R_recursion(f, 0.0, rho, k, h))) < 1e-12


def test_low_frequency_limit_is_wood():
    Pw = dict(P, G=0.0, eta=0.0, K2=0.0, sigma=0.0, Dth_atm=1.0)      # isothermal, no frame
    fl = np.array([5.0, 10.0, 20.0])
    for phi in (1e-4, 1e-3, 1e-2):
        kb, _ = M.k_bubbly(fl, phi, 1e-3, Pw)
        kw = M.wood_k(fl, phi, Pw, polytropic=1.0)
        assert np.max(np.abs(kb.real / kw - 1)) < max(1e-3, phi)


def test_resonance_is_minnaert():
    Pm = dict(P, G=0.0, eta=0.0, sigma=0.0, Dth_atm=1e-12)          # adiabatic free bubble
    for a in (2e-3, 5e-3):
        w0sq, _ = M.bubble_params(np.array([1e4]), a, Pm)
        fm = np.sqrt(3 * P['gam'] * M.gas_pressure(P) / P['rho2']) / (2 * np.pi * a)
        assert abs(np.sqrt(w0sq[0]) / (2 * np.pi) / fm - 1) < 1e-6


def test_bubbly_medium_attenuates():
    f = np.linspace(200, 40e3, 400)
    for phi in (1e-4, 1e-3, 1e-2):
        k, _ = M.k_bubbly(f, phi, 1e-3, P)
        assert np.all(k.imag > 0) and np.all(k.real > 0)


def test_arc_length_against_quadrature():
    rho = np.linspace(0.5, 60, 50); b = 25.0
    psi = np.linspace(0, 2 * np.pi, 20001)
    for xs in (0.0, 10.0, 30.0):
        inside = (xs + rho[:, None] * np.cos(psi))**2 + (rho[:, None] * np.sin(psi))**2 < b**2
        L_num = rho * np.trapezoid(inside.astype(float), psi, axis=1)
        assert np.max(np.abs(E.arc_length(rho, xs, b) - L_num)) < 0.02


def test_beam_factor_omnidirectional_and_far_field():
    # W = 1 for an omnidirectional pattern (B = 1 inside the truncated spectrum)
    f = np.array([10e3, 15e3]); S = 500 * P['c0']; rho = np.linspace(0.01, 60, 200)
    P1 = dict(P, f1=1.0, f2=1.0)
    tab = X.beam_W_table(f, S, rho.max(), P1, umax=0.25)
    W = X.beam_W(f, np.arange(2), rho, S, tab, P1)
    assert np.max(np.abs(W - 1)) < 3e-2
    # W -> B(rho c0 / S) in the far field of the beam
    S = 5000 * P['c0']; rho = np.linspace(1, 300, 200)
    tab = X.beam_W_table(np.array([15e3]), S, rho.max(), P)
    W = X.beam_W(np.array([15e3]), [0], rho, S, tab, P)[0]
    Bf = M.beam(rho * P['c0'] / S, P)
    assert np.max(np.abs(W - Bf)[Bf > 0.1]) < 2e-2


def test_inversion_model_matches_exact_layered_response():
    fq = np.array([3e3, 6e3, 10e3])
    for phi in (1e-3, 1e-2):
        exact = E.dwi_point(fq, E.R_seabed_fun(phi, 1e-3, P, True), P, beam=True)
        model = IM.Model1D(fq, P, beam=True).spectrum(phi, 1e-3, 4.0, 1e6)
        assert np.max(np.abs(model / exact - 1)) < 1e-2


if __name__ == '__main__':
    import time
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    failed = 0
    for t in tests:
        t0 = time.time()
        try:
            t(); status = 'PASS'
        except AssertionError as e:
            status = f'FAIL {e}'; failed += 1
        print(f'{status:5s} {t.__name__} ({time.time() - t0:.1f} s)', flush=True)
    print(f'{len(tests) - failed} of {len(tests)} tests passed')
    sys.exit(1 if failed else 0)
