"""F_workflow: software architecture and workflow of the framework (C&G manuscript).
Black and white, rectangular boxes. Boxes are modules of the code; arrows are data flow.
Two columns: data generation (left) and inversion / uncertainty quantification (right),
deliberately separate models (no inverse crime)."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({'font.size': 9, 'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'mathtext.fontset': 'dejavusans'})

fig, ax = plt.subplots(figsize=(7.2, 5.0))
ax.set_xlim(0, 100); ax.set_ylim(0, 70); ax.axis('off')


def box(x, y, w, h, title, body, lw=1.0):
    ax.add_patch(Rectangle((x, y), w, h, fc='white', ec='k', lw=lw))
    ax.text(x + w / 2, y + h - 1.7, title, ha='center', va='top', fontsize=9.5, weight='bold')
    ax.text(x + w / 2, y + h - 5.3, body, ha='center', va='top', fontsize=8, linespacing=1.3)


def arrow(p0, p1, text=None, dx=0, dy=0, ls='-'):
    ax.annotate('', xy=p1, xytext=p0, arrowprops=dict(arrowstyle='-|>', color='k', lw=1.0, ls=ls,
                                                      shrinkA=0, shrinkB=0, mutation_scale=11))
    if text:
        ax.text((p0[0] + p1[0]) / 2 + dx, (p0[1] + p1[1]) / 2 + dy, text, fontsize=8,
                ha='center', va='center', style='italic')


# shared physics (double outline marks the common kernel)
box(28, 57, 44, 12, 'Physical kernels (reflectivity.py)',
    'bubbly-sediment wavenumber $k_g(\\omega;\\phi,a,G,\\eta)$\n'
    'layer recursion $R(\\omega,q)$, parametric pattern $B(u)$', lw=1.8)
# left column: data generation
box(1, 36, 43, 14.5, 'Finite-pocket forward model',
    '(edges.py, multiples.py)\nKirchhoff integral over the pocket,\n'
    'generalised rays with masks,\nangular-spectrum beam $W(\\omega,\\rho)$')
box(1, 18, 43, 13, 'Synthetic survey',
    '(run_profiles_mult.py, gen_truth.py)\n121 pings, two bands, Fourier synthesis;\n'
    'complex Gaussian noise per ping')
box(1, 1, 43, 11.5, 'Verification (checks*.py)',
    'propagator matrix, Wood, Minnaert, image source,\ninfinite-pocket and exact-beam limits')
# right column: inversion
box(56, 36, 43, 14.5, 'One-dimensional inversion model',
    '(invmodel.py)\nnormal-incidence generalised rays,\n'
    'footprint factor $F_B(\\omega)$,\nbubble-size distribution')
box(56, 18, 43, 13, 'Staged search (invert.py)',
    'grid + trust region with $d$ parked; $d$ scan;\nrefinement from the lowest minima;\n'
    'radius from the profile')
box(56, 1, 43, 11.5, 'Uncertainty quantification',
    '(invert.py, eta_prior.py, robustness.py)\nexact CRB with windowing, Monte Carlo,\n'
    'Fisher eigen-analysis, priors, model errors')

# data flow
arrow((38, 57), (22.5, 50.5)); arrow((62, 57), (77.5, 50.5))
arrow((22.5, 36), (22.5, 31), 'spectra $p(x_s,\\omega)$', dx=10.5)
arrow((44, 24.5), (56, 24.5))
ax.text(50, 21.3, 'stacked,\nwindowed\nspectra\n+ noise', ha='center', va='top', fontsize=8, style='italic')
arrow((77.5, 36), (77.5, 31), 'model $\\mathbf{m}(\\boldsymbol{\\theta})$', dx=9.5)
arrow((77.5, 18), (77.5, 12.5))
# verification of the forward model (dashed)
arrow((22.5, 12.5), (22.5, 18), 'tests of the forward model', dx=12.5, ls=(0, (4, 2)))
# separation between the two models
ax.plot([50, 50], [33, 51], color='k', lw=0.8, ls=(0, (2, 2)))
ax.text(50, 42.5, 'different\nmodels\n(no inverse\ncrime)', ha='center', va='center', fontsize=8,
        bbox=dict(fc='white', ec='none', pad=1.5))

fig.tight_layout(pad=0.3)
fig.savefig('../figures/F_workflow.pdf'); fig.savefig('../figures/F_workflow.png', dpi=200)
