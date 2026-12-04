"""Tutorial 5 -- identifiability: what the data can and cannot determine.

Adds the frame viscosity eta as a fifth unknown, computes the exact Fisher information at
the reference truth (ping signal-to-noise ratio 30 dB) and analyses it (Sect. 4.4 of the
article):
  * eigen-decomposition: the eigenvector of the smallest eigenvalue is the combination of
    unknowns that the data hardly constrain;
  * multiple correlation of each unknown (Eq. 18): close to 1 means the unknown cannot be
    separated from the others;
  * bounds on phi and on phi/a^2 with eta known and with eta free.

Run from the repository root:   python examples/05_identifiability.py      (about 1 min)
"""
import numpy as np

from _setup_path import FIGURES
from gaspocket import invert as I

SNR = 30.0
data = np.load(FIGURES / 'profiles_mult.npz')
bands = [I.Band(name, data, I.P) for name in I.BANDS]
rng = np.random.default_rng(0)

def fisher(extras):
    """Exact Fisher information at the truth for the unknowns (4 main + extras)."""
    I.EXTRAS = extras
    th = np.r_[np.log10(1e-3), np.log10(1e-3), 4.0, np.log10(1e6),
               [I.EXTRA_DEF[e]['nominal'] for e in extras]]
    obs = [B.observe(None, rng) for B in bands]                      # noise-free, for the gains
    gains = [I.calibrate_gain(B, o[1], th) for B, o in zip(bands, obs)]
    sds = [B.noise_sd(SNR) / np.sqrt(B.inside.sum()) * np.sqrt(np.mean(B.wg**2)) for B in bands]
    s_stack = [B.noise_sd(SNR) / np.sqrt(B.inside.sum()) for B in bands]
    C, _ = I.crb_full(bands, th, sds, gains, s_stack)
    return np.linalg.inv(C), C

names = list(I.NAMES) + ['log10 eta']
c = np.array([1.0, -2.0, 0.0, 0.0])                                  # log10(phi/a^2)
F4, C4 = fisher(())
F5, C5 = fisher(('leta',))
I.EXTRAS = ()

lam, V = np.linalg.eigh(F5)
print('eigenvalues of F (eta free):', ' '.join(f'{x:.3g}' for x in lam))
print(f'smallest / next = {lam[0] / lam[1]:.2e};  condition number {lam[-1] / lam[0]:.2e} '
      f'(eta known: {np.linalg.cond(F4):.2e})')
v = V[:, 0] / V[np.argmax(np.abs(V[:, 0])), 0]
print('null direction (normalised):', ', '.join(f'{n} {x:+.3f}' for n, x in zip(names, v)))
rho = np.sqrt(1 - 1 / (np.diag(F5) * np.diag(C5)))
print('multiple correlation:      ', ', '.join(f'{n} {x:.4f}' for n, x in zip(names, rho)))
c5 = np.r_[c, 0.0]
print(f'\nbound on log10 phi      : {np.sqrt(C4[0, 0]):.3f} (eta known)   {np.sqrt(C5[0, 0]):.3f} (eta free)')
print(f'bound on log10(phi/a^2) : {np.sqrt(c @ C4 @ c):.4f} (eta known)  {np.sqrt(c5 @ C5 @ c5):.4f} (eta free)')
