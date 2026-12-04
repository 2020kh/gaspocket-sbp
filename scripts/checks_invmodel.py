"""Check the fast 1-D inversion model against the exact layered solution (omni) and
against the Kirchhoff ray sum for a very wide pocket (parametric beam)."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import numpy as np
from gaspocket import reflectivity as M
from gaspocket import edges as E
from gaspocket import multiples as X
from gaspocket import invmodel as IM
P = dict(M.PAR)
fs = np.array([3e3, 6e3, 10e3, 15e3])
for phi in (1e-3, 1e-2):
    m0 = IM.Model1D(fs, P, beam=False)
    pm = m0.spectrum(phi, 1e-3, P['d'], P['G'])
    ex = E.dwi_point(fs, E.R_seabed_fun(phi, 1e-3, P, True), P)
    print(f'omni, phi={phi:g}: |1-D model / exact - 1| =', np.round(np.abs(pm / ex - 1), 4),
          f'({len(m0.paths)} rays)')
# beam footprint factor vs Kirchhoff-with-beam for the seabed primary
m1 = IM.Model1D(fs, P, beam=True, paths=[[0]])
mo = IM.Model1D(fs, P, beam=False, paths=[[0]])
kb = E.flat_primaries(fs, P, beam=True)['seabed']; ko = E.flat_primaries(fs, P, beam=False)['seabed']
print('seabed beam/omni: 1-D factor', np.round(m1.spectrum(1e-3, 1e-3, 4, 1e6) / mo.spectrum(1e-3, 1e-3, 4, 1e6), 3))
print('                  Kirchhoff  ', np.round(kb / ko, 3))
phi = 1e-3
mb = IM.Model1D(fs, P, beam=True)
pk = X.response(fs, [0.0], 1e4, phi, 1e-3, P, beam=True, paths=mb.paths)[:, 0]
print('beam, wide pocket: |1-D / Kirchhoff - 1| =', np.round(np.abs(mb.spectrum(phi, 1e-3, P['d'], P['G']) / pk - 1), 4))
