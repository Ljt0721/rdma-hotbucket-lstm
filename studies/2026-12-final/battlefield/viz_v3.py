import sys, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from battlefield_sim_v3 import simulate_v3, P3
scen = int(sys.argv[1]) if len(sys.argv) > 1 else 0
SNAP = [30, 90, 150, 210, 270, 330, 390, 450, 540, 630, 750, 900]
snap = {t: None for t in SNAP}; g, u, ev, _ = simulate_v3(3000 + scen, snap=snap)
f = HERE / 'scenarios_v3' / f'scenario_{scen:03d}.npz'
if f.exists(): z = np.load(f); assert np.array_equal(g, z['gets']) and np.array_equal(u, z['puts']); print('bit-identical to saved scenario')
G = P3['fine']; U = 100; KM = 4
fig, axes = plt.subplots(3, 4, figsize=(22, 17))
for ax, t in zip(axes.flat, SNAP):
    S = snap[t]; ext = (0, G * KM, 0, G * KM)
    ax.imshow(S['terrain'].T, origin='lower', extent=ext, cmap='Greens_r', vmin=0.2, vmax=1.6, alpha=0.35)
    heat = g[t].reshape(16, 16)
    ax.imshow(np.ma.masked_less(heat.T, np.quantile(g, 0.9)), origin='lower', extent=ext, cmap='YlOrRd', alpha=0.5, vmin=0, vmax=np.quantile(g, 0.999))
    ax.plot(S['front'] * KM, (np.arange(G) + 0.5) * KM, 'k--', lw=1.2, alpha=.7)
    alive = S['strength'] > 1
    for side, col in ((0, 'tab:blue'), (1, 'tab:red')):
        base = alive & (S['side'] == side)
        m = base & ~S['routing'] & ~S['broken']
        ax.scatter(*(S['pos'][m & ~S['reserve']] * KM).T, s=6 + 40 * S['strength'][m & ~S['reserve']] / U, c=col, alpha=.75, edgecolors='none')
        ax.scatter(*(S['pos'][m & S['reserve']] * KM).T, s=6 + 40 * S['strength'][m & S['reserve']] / U, c='white', edgecolors=col, linewidths=.8, alpha=.9)
        ax.scatter(*(S['pos'][base & S['routing']] * KM).T, s=40, marker='x', c=col, linewidths=1.5)
        ax.scatter(*(S['pos'][base & S['broken']] * KM).T, s=30, marker='s', facecolors='none', edgecolors=col)
        mv = base & S['moving'] & ~np.isnan(S['target'][:, 0])
        d = S['target'][mv] - S['pos'][mv]; n = np.linalg.norm(d, axis=1, keepdims=True); d = d / np.maximum(n, 1e-9) * np.minimum(n, 2.0)
        ax.quiver(*(S['pos'][mv] * KM).T, *(d * KM).T, angles='xy', scale_units='xy', scale=1, color=col, width=0.0035, alpha=.8)
    for sx, sy, _, _ in S['strikes']: ax.scatter((sx + .5) * KM, (sy + .5) * KM, marker='*', s=150, c='gold', edgecolors='k', linewidths=.6, zorder=5)
    acts = [e for e in ev if e['type'].startswith('main_effort') and t - 60 <= e['window'] <= t]
    tag = '; '.join(('ASSEMBLING ' if e['type'].endswith('assembly') else 'ATTACK ') + ('Blue' if e['side'] == 0 else 'Red') for e in acts)
    ax.set_title(f'{t * 0.5:.0f} min{" (night)" if t >= 600 else ""}: Blue {int(S["strength"][S["side"] == 0].sum()):,} vs Red {int(S["strength"][S["side"] == 1].sum()):,}\n{tag}', fontsize=10)
    ax.set_xlim(0, G * KM); ax.set_ylim(0, G * KM); ax.set_xticks(range(0, 129, 32)); ax.set_yticks(range(0, 129, 32)); ax.grid(alpha=.15)
fig.suptitle(f'Battlefield v3, scenario {scen}: 128 km x 128 km (axes in km). Filled dots = line formations, hollow dots = reserves (size = strength), '
             'arrows = movement, x = routing, square = broken down,\nstar = strike, orange = hottest 8 km buckets, dashed = front line per row, '
             'titles list main efforts assembling/attacking in the last 30 min', fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(HERE / f'viz_v3_scenario_{scen:03d}.png', dpi=85); print('saved')
