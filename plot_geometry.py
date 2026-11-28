"""F0: geometry sketch (vertical section through the pocket centre along the ship track).
Black and white: the media are distinguished by hatching, the gas pocket by drawn bubbles.
The water column is drawn compressed (x 1/5) above a break; the sediment is to scale
in depth (horizontal and vertical scales differ)."""
import _setup_path  # noqa: F401  (adds the repository root to sys.path)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle
from gaspocket import reflectivity as M
plt.rcParams.update({'font.size': 9.5, 'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'mathtext.fontset': 'dejavusans', 'axes.linewidth': 0.8,
                     'hatch.linewidth': 0.45, 'hatch.color': '0.55'})
P = M.PAR
H, h1, h2, d, b = P['H'], P['h1'], P['h2'], P['d'], 25.0
WS = 0.2                                      # water compression
zt = -H * WS; z1 = h1; z2 = h1 + h2; z3 = z2 + d; zb = z3 + 5
fig, ax = plt.subplots(figsize=(7.2, 4.0))
X0, X1 = -60, 60
LBL = dict(fc='white', ec='none', pad=1.2)    # white box behind labels on hatched areas

# media: white water, hatched sediments
ax.add_patch(Rectangle((X0, 0), X1 - X0, h1, fc='white', ec='0.55', hatch='...', lw=0))
ax.add_patch(Rectangle((X0, z1), X1 - X0, h2 + d, fc='white', ec='0.55', hatch='///', lw=0))
ax.add_patch(Rectangle((X0, z3), X1 - X0, zb - z3, fc='white', ec='0.55', hatch='xx', lw=0))
# gas pocket: white with bubbles and a heavy outline
ax.add_patch(Rectangle((-b, z2), 2 * b, d, fc='white', ec='k', lw=1.4, zorder=2))
rng = np.random.default_rng(2)
xb, zz = rng.uniform(-b + 1, b - 1, 170), rng.uniform(z2 + 0.4, z3 - 0.4, 170)
keep = ~((np.abs(zz - (z2 + d / 2)) < 0.9) & (np.abs(xb) < 15))   # keep the label area clear
ax.plot(xb[keep], zz[keep], 'o', ms=2.6, mfc='white', mec='k', mew=0.6, zorder=3)
for z in (0, z1, z3):
    ax.axhline(z, color='k', lw=0.9, zorder=1.5)

# break marks in the compressed water column
yb = zt / 2
for x in (X0, X1):
    for dy in (-0.35, 0.35):
        ax.plot([x - 1.3, x + 1.3], [yb + dy - 0.25, yb + dy + 0.25], color='k', lw=1.0, clip_on=False)

# ship track, transducer and beam (outline only)
ax.annotate('', xy=(56, zt - 1.7), xytext=(-56, zt - 1.7),
            arrowprops=dict(arrowstyle='-|>', lw=0.9, color='k', mutation_scale=10))
ax.text(-56, zt - 2.0, 'Ship track (pings every 1 m)', ha='left', va='bottom')
xs_ = 12.0
ax.add_patch(Polygon([[xs_, zt], [xs_ - 2.0, 0], [xs_ - 2.6, z2], [xs_ + 2.6, z2], [xs_ + 2.0, 0]],
                     closed=True, fc='none', ec='k', lw=0.9, ls=(0, (4, 2)), zorder=4))
ax.plot([xs_], [zt], 'v', ms=8, color='k', zorder=5)
ax.text(xs_ + 3, zt + 0.5, 'Parametric source and receiver at $x_s$\n(primaries 100 and 110 kHz)', va='top')
ax.text(-58, 0.5 * zt, f'Water, $H$ = {H:.0f} m\n(not to scale)', va='center')
ax.annotate('', xy=(15, -0.9), xytext=(-15, -0.9), arrowprops=dict(arrowstyle='<->', lw=0.8, color='k'))
ax.text(-1, -1.25, 'Stacked pings, $|x_s| \\leq 15$ m', ha='center', va='bottom', zorder=6,
        bbox=dict(fc='white', ec='none', pad=0.6))
ax.text(X1 - 1, -0.3, 'Seabed', ha='right', va='bottom')

# medium labels
ax.text(-58, h1 / 2, f'Layer 1 (soft mud), $h_1$ = {h1:.0f} m', va='center', bbox=LBL)
ax.text(-58, z1 + h2 / 2, f'Layer 2 (silty clay), $h_2$ = {h2:.0f} m', va='center', bbox=LBL)
ax.text(-58, z2 + d / 2, 'Host: layer-2 sediment', va='center', bbox=LBL)
ax.text(-58, z3 + 2.5, 'Substrate', va='center', bbox=LBL)
ax.text(0, z2 + d / 2, 'Gas pocket ($\\phi$, $a$, $G$, $\\eta$)', ha='center', va='center',
        zorder=6, fontweight='bold', bbox=dict(fc='white', ec='none', pad=0.8))

# dimensions
ax.annotate('', xy=(31, z2), xytext=(31, z3), arrowprops=dict(arrowstyle='<->', lw=0.8, color='k'))
ax.text(32, z2 + d / 2, f'$d$ = {d:.0f} m', va='center', bbox=LBL)
ax.annotate('', xy=(b, z3 + 1.4), xytext=(0, z3 + 1.4), arrowprops=dict(arrowstyle='<->', lw=0.8, color='k'))
ax.text(b / 2, z3 + 1.75, f'Radius $b$ = {b:.0f} m', ha='center', va='top', bbox=LBL)

ax.set_xlim(X0, X1); ax.set_ylim(zb, zt - 3.4)
ax.set_yticks([0, 5, 10, 15, 20]); ax.set_ylabel('Depth below the seabed (m)')
ax.set_xlabel('Horizontal distance from the pocket centre (m)')
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig('../figures/F0_geometry.pdf'); fig.savefig('../figures/F0_geometry.png', dpi=200)
