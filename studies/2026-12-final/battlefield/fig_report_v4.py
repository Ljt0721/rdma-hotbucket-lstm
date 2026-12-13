"""Report figure of the v4 battlefield (72 h, 6 panels, 16 cm wide page, ~9 pt text).
Dot radius is proportional to formation strength. Visualisation only: training uses gets/puts alone."""
import sys, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
sys.path.insert(0, '.'); from battlefield_sim_v4 import simulate_v4, P4, VARIANTS
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8.5, 'font.family': 'DejaVu Sans'})
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
snap = {t: None for t in range(0, P4['windows'], 30)}
g, u, ev, _ = simulate_v4(4000 + seed, P4, snap=snap)
att = [e for e in ev if e['type'] == 'main_effort_attack']
# panels: early day 1, night assembly, ~1.5 h after the first dawn main effort, afternoon, a later night, a later dawn attack
first = next((e['window'] for e in att if e['window'] > 1440), 2900); later = next((e['window'] for e in att if e['window'] > first + 1440), first + 2880)
SNAP = [120, first - 480, first + 180, first + 960, later - 360, later + 180]
SNAP = [int(round(t / 30) * 30) for t in SNAP]
G, KM, U = P4['fine'], 4, P4['units']
fig, axes = plt.subplots(2, 3, figsize=(6.3, 6.0), sharex=True, sharey=True)
vmax = np.quantile(g, 0.999); thr = np.quantile(g, 0.9)
def clock(t):
    h = 6 + t / 120; d = int(h // 24) + 1; hh = h % 24; return f'Day {d} {int(hh):02d}:{int(round((hh % 1) * 60)):02d}'
for i, (ax, t) in enumerate(zip(axes.flat, SNAP)):
    S = snap[t]; ext = (0, G * KM, 0, G * KM); al = S['alive']
    ax.imshow(S['terrain'].T, origin='lower', extent=ext, cmap='Greens_r', vmin=0.2, vmax=1.6, alpha=0.35)
    if S['night']: ax.imshow(np.ones((2, 2)), extent=ext, cmap='Greys', vmin=0, vmax=4, alpha=0.35)
    ax.imshow(np.ma.masked_less(g[t].reshape(16, 16).T, thr), origin='lower', extent=ext, cmap='YlOrRd', alpha=0.6, vmin=0, vmax=vmax)
    ax.plot(S['front'] * KM, (np.arange(G) + 0.5) * KM, 'k--', lw=0.9, alpha=.8)
    sz = (3.6 * S['strength'] / U) ** 2                      # marker area in pt^2 -> radius proportional to strength
    for side, col in ((0, 'tab:blue'), (1, 'tab:red')):
        m = al & (S['side'] == side); rout = m & (S['task'] == 4)
        line = m & (S['role'] == 0) & ~rout; back = m & (S['role'] != 0) & ~rout
        ax.scatter(*(S['pos'][line] * KM).T, s=sz[line], c=col, alpha=.85, edgecolors='none')
        ax.scatter(*(S['pos'][back] * KM).T, s=sz[back], c='white', edgecolors=col, linewidths=.5)
        ax.scatter(*(S['pos'][rout] * KM).T, s=10, marker='x', c=col, linewidths=.8)
        mv = m & S['moving'] & ~np.isnan(S['target'][:, 0])
        d = S['target'][mv] - S['pos'][mv]; n = np.linalg.norm(d, axis=1, keepdims=True); d = d / np.maximum(n, 1e-9) * np.minimum(n, 2.0)
        ax.quiver(*(S['pos'][mv] * KM).T, *(d * KM).T, angles='xy', scale_units='xy', scale=1, color=col, width=0.004, alpha=.7)
    for sx, sy, _, _ in S['strikes']: ax.scatter((sx + .5) * KM, (sy + .5) * KM, marker='*', s=40, c='gold', edgecolors='k', linewidths=.4, zorder=5)
    bs = S['strength'][al & (S['side'] == 0)].sum() / 1000; rs = S['strength'][al & (S['side'] == 1)].sum() / 1000
    ax.set_title(f'({"abcdef"[i]}) {clock(t)}{" (night)" if S["night"] else ""}\nBlue {bs:.1f}k, Red {rs:.1f}k', linespacing=1.15)
    ax.set_xlim(0, 128); ax.set_ylim(0, 128); ax.set_xticks([0, 32, 64, 96, 128]); ax.set_yticks([0, 32, 64, 96, 128]); ax.set_aspect('equal')
for ax in axes[1]: ax.set_xlabel('West - East (km)')
for ax in axes[:, 0]: ax.set_ylabel('South - North (km)')
handles = [Line2D([], [], marker='o', ls='', color='tab:blue', label='Blue line formation'),
           Line2D([], [], marker='o', ls='', mfc='white', mec='tab:blue', label='Blue reserve / resting'),
           Line2D([], [], marker='o', ls='', color='tab:red', label='Red line formation'),
           Line2D([], [], marker='o', ls='', mfc='white', mec='tab:red', label='Red reserve / resting'),
           Line2D([], [], marker=r'$\rightarrow$', ls='', color='0.3', markersize=10, label='Movement direction'),
           Line2D([], [], marker='x', ls='', color='0.3', label='Routing formation'),
           Line2D([], [], marker='*', ls='', mfc='gold', mec='k', markersize=8, label='Artillery or drone strike'),
           Line2D([], [], ls='--', color='k', label='Front line'),
           Patch(fc='#f9a04b', alpha=.7, label='Hottest 10% of buckets (reads)'),
           Patch(fc='#3e8e4f', alpha=.45, label='Slow terrain (forest, mountain)'),
           Patch(fc='#e9f5e9', ec='0.7', label='Road (white band)'),
           Patch(fc='0.75', alpha=.6, label='Night (19:00-06:00)')]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01), handletextpad=0.3, columnspacing=1.0)
fig.text(0.5, 0.205, 'Dot radius is proportional to formation strength (full strength = 100 entities).', ha='center', fontsize=8.5)
fig.subplots_adjust(left=0.1, right=0.99, top=0.94, bottom=0.285, hspace=0.38, wspace=0.08)
out = f'fig_battlefield_v4_report{"" if seed == 0 else f"_s{seed}"}'
fig.savefig(out + '.png', dpi=300); fig.savefig(out + '.pdf'); print('saved', out, 'panels', [clock(t) for t in SNAP])
print(json.dumps([e for e in ev if e['type'] in ('main_effort_planned', 'main_effort_attack', 'counterattack', 'main_effort_aborted')]))
