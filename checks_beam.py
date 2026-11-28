"""checks_beam.py -- verification of the angular-spectrum transmit beam (review of draft 1).
1. W = 1 for an omnidirectional pattern (B = 1) at all offsets.
2. W -> B(rho c0 / S) in the far field (large S).
3. Infinite pocket (b = 2000 m) with all rays and the beam = exact wavenumber integral with
   the beam (edges.dwi_point(beam=True)), phi = 1e-3 and 1e-2; also the old ray-angle beam.
4. 1-D inversion model with the beam = exact wavenumber integral with the beam.
"""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import time
import numpy as np
from gaspocket import reflectivity as M
from gaspocket import edges as E
from gaspocket import multiples as X
from gaspocket import invmodel as IM
P = dict(M.PAR)
def report(name, err, tol):
    print(f'{"PASS" if err < tol else "FAIL"}  {name:70s} err = {err:.2e} (tol {tol:g})', flush=True)

# 1, 2 ------------------------------------------------------------------------------
f = np.array([10e3, 15e3]); S = 500 * P['c0']; rho = np.linspace(0.01, 60, 400)
P1 = dict(P); P1['f1'] = P1['f2'] = 1.0           # tiny primary wavenumber -> B = 1 over u <= 0.25
tab = X.beam_W_table(f, S, rho.max(), P1, umax=0.25)
W = X.beam_W(f, np.arange(2), rho, S, tab, P1)
# the spectrum is truncated (tapered) at u = 0.2-0.25, so B = 1 holds only well inside that cone,
# and only where the cone edge is in the far field (k z u^2 >> 1: here > 1000)
report('W = 1 for an omnidirectional pattern (rho < 0.12 z, far field)', np.max(np.abs(W - 1)[:, rho < 60]), 3e-2)
S = 5000 * P['c0']; rho = np.linspace(1, 300, 300)
tab = X.beam_W_table(np.array([15e3]), S, rho.max(), P)
W = X.beam_W(np.array([15e3]), [0], rho, S, tab, P)[0]
Bf = M.beam(rho * P['c0'] / S, P)
report('W -> B(rho c0/S) in the far field (H = 5 km, 15 kHz), main lobe', np.max(np.abs(W - Bf)[Bf > 0.1]), 2e-2)

# 3 -----------------------------------------------------------------------------------
fq = np.array([1.5e3, 3e3, 6e3, 10e3, 15e3])
for phi in (1e-3, 1e-2):
    ex = E.dwi_point(fq, E.R_seabed_fun(phi, 1e-3, P, True), P, beam=True)
    paths = X.select_paths(phi, 1e-3, P, max_refl=7, thresh=1e-3)
    for model in ('angular', 'ray'):
        X.BEAM_MODEL = model; t0 = time.time()
        pk = X.response(fq, [0.0], 2000.0, phi, 1e-3, P, beam=True, paths=paths)[:, 0]
        r = pk / ex
        print(f'      {model:7s} phi={phi:g}: |K/exact| = {np.round(np.abs(r), 3)}  phase = {np.round(np.degrees(np.angle(r)), 1)} deg'
              f'  ({len(paths)} rays, {time.time()-t0:.0f} s)', flush=True)
        if model == 'angular':
            report(f'infinite pocket with beam = exact (phi={phi:g}, f >= 3 kHz)', np.max(np.abs(r[1:] - 1)), 2e-2)
            report(f'infinite pocket with beam = exact (phi={phi:g}, 1.5 kHz)', np.abs(r[0] - 1), 5e-2)
X.BEAM_MODEL = 'angular'

# 4 -----------------------------------------------------------------------------------
for phi in (1e-4, 1e-3, 1e-2):
    ex = E.dwi_point(fq, E.R_seabed_fun(phi, 1e-3, P, True), P, beam=True)
    pm = IM.Model1D(fq, P, beam=True).spectrum(phi, 1e-3, 4.0, 1e6)
    report(f'1-D model with beam = exact (phi={phi:g})', np.max(np.abs(pm / ex - 1)), 1e-2)
