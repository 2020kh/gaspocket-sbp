"""crb_table.py -- naive, exact and sandwich standard deviations at the reference truth
(review of draft 1, comment 8). Same Jacobian and covariance as invert.crb_full.
naive    : bins treated as independent, (J'J/0.5)^-1 in whitened units
exact    : (J' S^+ J)^-1 with the windowed-noise covariance S (pinv rcond 1e-10)
sandwich : (J'J)^-1 J' S J (J'J)^-1, the covariance of the least-squares estimator used
Writes ../figures/review/crb_table.txt."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import numpy as np
from gaspocket import invert as I
data = np.load('../figures/profiles_mult.npz')
bands = [I.Band(n, data, I.P) for n in I.BANDS]
th = np.array([np.log10(I.TRUE['phi']), np.log10(I.TRUE['a']), I.TRUE['d'], np.log10(I.TRUE['G'])])
rng = np.random.default_rng(1)
obs = []; sds = []
for B in bands:
    dg, ds, _ = B.observe(None, rng); obs.append((dg, ds))
    sds.append(B.noise_sd(30) / np.sqrt(B.inside.sum()) * np.sqrt(np.mean(B.wg**2)))
_, gains = I.invert(bands, obs, sds)

def three(snr):
    sd_b = [B.noise_sd(snr) / np.sqrt(B.inside.sum()) * np.sqrt(np.mean(B.wg**2)) for B in bands]
    ss_b = [B.noise_sd(snr) / np.sqrt(B.inside.sum()) for B in bands]
    Js, Ss = [], []
    for B, sd, g, ss in zip(bands, sd_b, gains, ss_b):
        obs0 = [(g * B.model_windows(th)[0], None)]
        r = lambda t: I.residual(t, [B], obs0, [g], [sd])
        h = np.array([1e-4, 1e-4, 1e-3, 1e-4])
        J = np.empty((len(r(th)), 4))
        for k in range(4):
            e = np.zeros(4); e[k] = h[k]; J[:, k] = (r(th + e) - r(th - e)) / (2 * h[k])
        A = I.window_operator(B) * (ss / sd)
        C = A @ A.conj().T
        Ss.append(0.5 * np.block([[C.real, -C.imag], [C.imag, C.real]])); Js.append(J)
    JtJ = sum(J.T @ J for J in Js)
    Hinv = np.linalg.inv(JtJ)
    naive = 0.5 * Hinv
    fim = sum(J.T @ np.linalg.pinv(S, rcond=1e-10, hermitian=True) @ J for J, S in zip(Js, Ss))
    exact = np.linalg.inv(fim)
    sand = Hinv @ sum(J.T @ S @ J for J, S in zip(Js, Ss)) @ Hinv
    return [np.sqrt(np.diag(M)) for M in (naive, exact, sand)], np.linalg.cond(fim)

lines = []
for snr in (20, 30, 40):
    (n_, e_, s_), cond = three(snr)
    lines.append(f'SNR {snr} dB  (cond F = {cond:.2e})')
    for k, nm in enumerate(['log phi', 'log a', 'd', 'log G']):
        lines.append(f'  {nm:8s} naive {n_[k]:.4f}  exact {e_[k]:.4f}  sandwich {s_[k]:.4f}  '
                     f'exact/naive {e_[k]/n_[k]:.3f}  sandwich/exact {s_[k]/e_[k]:.4f}')
print('\n'.join(lines))
open('../figures/review/crb_table.txt', 'w').write('\n'.join(lines) + '\n')
