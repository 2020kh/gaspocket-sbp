import _setup_path  # noqa: F401  (adds the repository root to sys.path)
﻿"""Ship profiles across the finite gas pocket WITH internal multiples (multiples.py),
compared with the primaries-only sections of run_profiles.py (profiles.npz).
Writes ../figures/F6_sections_multiples.(pdf|png), F7_trace_centre.(pdf|png),
profiles_mult.npz and summary_multiples.txt."""
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gaspocket import reflectivity as M
from gaspocket import edges as E
from gaspocket import multiples as X
plt.rcParams.update({'font.size': 8.5, 'axes.linewidth': 0.7, 'font.family': 'serif',
                     'mathtext.fontset': 'dejavuserif'})
OUT = '../figures/'
P = dict(M.PAR)
PHI, A, B_R = 1e-3, 1e-3, 25.0
XS = np.arange(-60.0, 60.0 + 0.5, 1.0)
DF = 12.5
BANDS = {'2-18 kHz': dict(fc=10e3, BW=8e3), '1-6 kHz': dict(fc=3.5e3, BW=3e3)}
lines = []
def say(s=''):
    print(s, flush=True); lines.append(s)

res = {}
for band, bp in BANDS.items():
    Pb = dict(P, **bp)
    sig = Pb['BW'] / (2 * np.sqrt(2 * np.log(2)))
    f = np.arange(DF, Pb['fc'] + 3.72 * sig + DF / 2, DF)
    f = f[M.source_spectrum(f, Pb) > 1e-4]
    paths = X.select_paths(PHI, A, Pb, max_refl=7, thresh=1e-3)
    t0 = time.time()
    Ptot = X.response(f, XS, B_R, PHI, A, Pb, beam=True, paths=paths)
    t, z = E.section(f, np.zeros(len(f)), Ptot, Pb)
    res[band] = (t, z)
    say(f'{band}: {len(paths)} rays (<= 7 reflections, > -60 dB), {len(f)} frequencies, {time.time()-t0:.0f} s')
np.savez_compressed(OUT + 'profiles_mult.npz', xs=XS,
                    **{f'{b}_t': v[0] for b, v in res.items()},
                    **{f'{b}_z': v[1].astype(np.complex64) for b, v in res.items()})

# primaries only (same Kirchhoff code, 4 rays), with the beam and omnidirectional:
# replaces profiles.npz of edges.py for F6, F7 and the edge-amplitude figure
prim = {}
for band, bp in BANDS.items():
    Pb = dict(P, **bp)
    sig = Pb['BW'] / (2 * np.sqrt(2 * np.log(2)))
    f = np.arange(DF, Pb['fc'] + 3.72 * sig + DF / 2, DF)
    f = f[M.source_spectrum(f, Pb) > 1e-4]
    for lab, bm in (('beam', True), ('omni', False)):
        t0 = time.time()
        Ptot = X.response(f, XS, B_R, PHI, A, Pb, beam=bm, paths=[[0], [1], [2], [3]])
        t, z = E.section(f, np.zeros(len(f)), Ptot, Pb)
        prim[f'{band}_{lab}_t'] = t; prim[f'{band}_{lab}_z'] = z.astype(np.complex64)
        say(f'{band} primaries, {lab}: {time.time()-t0:.0f} s')
np.savez_compressed(OUT + 'profiles_prim.npz', xs=XS, **prim)

# ---------------------------------------------------------- figures and arrival table
import plot_multiples
lines += plot_multiples.main()
open(OUT + 'summary_multiples.txt', 'w').write('\n'.join(lines) + '\n')
