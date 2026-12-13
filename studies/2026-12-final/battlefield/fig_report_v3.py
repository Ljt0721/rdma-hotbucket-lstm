"""Report figure of the v3 battlefield (6 panels, sized for a 16 cm wide page, ~9-10 pt text)."""
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
sys.path.insert(0, '.'); from battlefield_sim_v3 import simulate_v3, P3
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8.5, 'font.family': 'DejaVu Sans'})
SNAP = [30, 150, 270, 450, 630, 900]
snap = {t: None for t in SNAP}; g, u, ev, _ = simulate_v3(3000, snap=snap)
G, KM, U = P3['fine'], 4, 100
fig, axes = plt.subplots(2, 3, figsize=(6.3, 5.6), sharex=True, sharey=True)
vmax = np.quantile(g, 0.999); thr = np.quantile(g, 0.9)
for ax, t in zip(axes.flat, SNAP):
    S = snap[t]; ext = (0, G * KM, 0, G * KM)
    ax.imshow(S['terrain'].T, origin='lower', extent=ext, cmap='Greens_r', vmin=0.2, vmax=1.6, alpha=0.35)
    ax.imshow(np.ma.masked_less(g[t].reshape(16, 16).T, thr), origin='lower', extent=ext, cmap='YlOrRd', alpha=0.6, vmin=0, vmax=vmax)
    ax.plot(S['front'] * KM, (np.arange(G) + 0.5) * KM, 'k--', lw=0.9, alpha=.8)
    alive = S['strength'] > 1
    for side, col in ((0, 'tab:blue'), (1, 'tab:red')):
        b = alive & (S['side'] == side) & ~S['routing']
        sz = 1.5 + 9 * S['strength'] / U
        ax.scatter(*(S['pos'][b & ~S['reserve']] * KM).T, s=sz[b & ~S['reserve']], c=col, alpha=.8, edgecolors='none')
        ax.scatter(*(S['pos'][b & S['reserve']] * KM).T, s=sz[b & S['reserve']], c='white', edgecolors=col, linewidths=.5)
        r = alive & (S['side'] == side) & S['routing']; ax.scatter(*(S['pos'][r] * KM).T, s=10, marker='x', c=col, linewidths=.8)
        mv = alive & (S['side'] == side) & S['moving'] & ~np.isnan(S['target'][:, 0])
        d = S['target'][mv] - S['pos'][mv]; n = np.linalg.norm(d, axis=1, keepdims=True); d = d / np.maximum(n, 1e-9) * np.minimum(n, 2.0)
        ax.quiver(*(S['pos'][mv] * KM).T, *(d * KM).T, angles='xy', scale_units='xy', scale=1, color=col, width=0.004, alpha=.7)
    for sx, sy, _, _ in S['strikes']: ax.scatter((sx + .5) * KM, (sy + .5) * KM, marker='*', s=40, c='gold', edgecolors='k', linewidths=.4, zorder=5)
    i = SNAP.index(t); h = t / 120
    ax.set_title(f'({"abcdef"[i]}) {h:g} h{" (night)" if t >= 600 else ""}\nBlue {S["strength"][S["side"] == 0].sum() / 1000:.0f}k, Red {S["strength"][S["side"] == 1].sum() / 1000:.0f}k', linespacing=1.15)
    ax.set_xlim(0, 128); ax.set_ylim(0, 128); ax.set_xticks([0, 32, 64, 96, 128]); ax.set_yticks([0, 32, 64, 96, 128]); ax.set_aspect('equal')
for ax in axes[1]: ax.set_xlabel('West - East (km)')
for ax in axes[:, 0]: ax.set_ylabel('South - North (km)')
handles = [Line2D([], [], marker='o', ls='', color='tab:blue', label='Blue line formation'),
           Line2D([], [], marker='o', ls='', mfc='white', mec='tab:blue', label='Blue reserve formation'),
           Line2D([], [], marker='o', ls='', color='tab:red', label='Red line formation'),
           Line2D([], [], marker='o', ls='', mfc='white', mec='tab:red', label='Red reserve formation'),
           Line2D([], [], marker=r'$\rightarrow$', ls='', color='0.3', markersize=10, label='Movement direction'),
           Line2D([], [], marker='x', ls='', color='0.3', label='Routing formation'),
           Line2D([], [], marker='*', ls='', mfc='gold', mec='k', markersize=8, label='Artillery or drone strike'),
           Line2D([], [], ls='--', color='k', label='Front line'),
           Patch(fc='#f9a04b', alpha=.7, label='Hottest 10% of buckets (reads)'),
           Patch(fc='#3e8e4f', alpha=.45, label='Slow terrain (forest, mountain)'),
           Patch(fc='#e9f5e9', ec='0.7', label='Road (white band)')]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005), handletextpad=0.3, columnspacing=1.0)
fig.subplots_adjust(left=0.1, right=0.99, top=0.93, bottom=0.24, hspace=0.42, wspace=0.08)
fig.savefig('fig_battlefield_v3_report.png', dpi=300); fig.savefig('fig_battlefield_v3_report.pdf'); print('saved')
