"""Verification of multiples.py against the exact layered solution."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import time
import numpy as np
from gaspocket import reflectivity as M
from gaspocket import edges as E
from gaspocket import multiples as X
P = dict(M.PAR)
ok = True
def report(name, err, tol):
    global ok
    flag = 'PASS' if err < tol else 'FAIL'
    ok &= bool(err < tol)
    print(f'{flag}  {name:66s} err = {err:.2e} (tol {tol:.0e})', flush=True)

# 0. Leg construction sanity
ev = X.leg_events([2, 0], 2, False)
print('      leg [down to gas, up to seabed, down to gas]:',
      ' '.join(e[1] if e[0] == 'seg' else f'{e[0]}{e[1]}{e[2][0]}' for e in ev))

# 1. Primaries alone reproduce edges.py (same physics, different code path)
fs = np.array([3e3, 10e3])
pr = X.response(fs, [0.0, 20.0, 40.0], 25.0, 1e-3, 1e-3, P, beam=True, paths=[[0], [1], [2], [3]])
bg = E.flat_primaries(fs, P, beam=True, rmax=25.0)
pk = E.pocket_response(fs, [0.0, 20.0, 40.0], 25.0, 1e-3, 1e-3, P, beam=True)
ref = (bg['seabed'] + bg['L1L2'] + bg['base'])[:, None] + pk
report('primaries of multiples.py = edges.py (beam, 3 positions)', np.max(np.abs(pr / ref - 1)), 2e-3)

# 2. Infinite pocket and no pocket, omni source: path sum = exact layered solution
#    (all orders) -- now including the multiples
fs = np.array([3e3, 6e3, 10e3, 15e3])
for phi in (1e-3, 1e-2):
    paths = X.select_paths(phi, 1e-3, P, max_refl=9, thresh=3e-4, f0=8e3)
    print(f'      phi={phi:g}: {len(paths)} rays kept (up to 9 reflections)')
    t0 = time.time()
    for b, label, gas in ((1e4, 'infinite pocket', True), (0.0, 'no pocket', False)):
        pk = X.response(fs, [0.0], b, phi, 1e-3, P, beam=False, paths=paths, rmax_omni=160.0)[:, 0]
        ex = E.dwi_point(fs, E.R_seabed_fun(phi if gas else 0.0, 1e-3, P, gas), P)
        err = np.abs(pk / ex - 1)
        print(f'      {label}, phi={phi:g}: per-frequency error {np.round(err, 4)} ({time.time()-t0:.0f} s)')
        report(f'{label}, phi={phi:g}: rays incl. multiples = exact (f >= 6 kHz)', err[fs >= 6e3].max(), 1e-2)
        report(f'{label}, phi={phi:g}: rays incl. multiples = exact (all f)', err.max(), 4e-2)

print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
