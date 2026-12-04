"""Synthetic data (finite pocket, Kirchhoff + internal multiples, parametric beam) at
other truth points than the reference (phi = 1e-3, a = 1 mm), for the inversion test
over the parameter range.  Same physics and settings as run_profiles_mult.py; fewer
pings to save memory traffic: 2-18 kHz only |x| <= 15 m (the stack), 1-6 kHz
|x| <= 45 m (stack + pocket radius from the profile).
Usage: python gen_truth.py <case> <phi> <a_m>   -> ../figures/truth/profiles_<case>.npz
"""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import sys, time, os
import numpy as np
from gaspocket import reflectivity as M
from gaspocket import edges as E
from gaspocket import multiples as X
case, PHI, A = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
B_R, DF = 25.0, 12.5
P = dict(M.PAR)
BANDS = {'2-18 kHz': (dict(fc=10e3, BW=8e3), np.arange(-15.0, 15.5, 1.0)),
         '1-6 kHz': (dict(fc=3.5e3, BW=3e3), np.arange(-45.0, 45.5, 1.0))}
OUT = '../figures/truth/'
os.makedirs(OUT, exist_ok=True)
res = {}
for band, (bp, xs) in BANDS.items():
    Pb = dict(P, **bp)
    sig = Pb['BW'] / (2 * np.sqrt(2 * np.log(2)))
    f = np.arange(DF, Pb['fc'] + 3.72 * sig + DF / 2, DF)
    f = f[M.source_spectrum(f, Pb) > 1e-4]
    paths = X.select_paths(PHI, A, Pb, max_refl=7, thresh=1e-3)
    t0 = time.time()
    Ptot = X.response(f, xs, B_R, PHI, A, Pb, beam=True, paths=paths)
    t, z = E.section(f, np.zeros(len(f)), Ptot, Pb)
    res[band] = (t, z, xs)
    print(f'{case} {band}: {len(paths)} rays, {len(f)} frequencies, {len(xs)} pings, '
          f'{time.time()-t0:.0f} s', flush=True)
np.savez_compressed(OUT + f'profiles_{case}.npz', phi=PHI, a=A,
                    **{f'{b}_t': v[0] for b, v in res.items()},
                    **{f'{b}_z': v[1].astype(np.complex64) for b, v in res.items()},
                    **{f'{b}_xs': v[2] for b, v in res.items()})
