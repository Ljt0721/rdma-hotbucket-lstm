"""Visualise a v2 battlefield scenario without modifying the frozen generator:
the generator source is loaded, a snapshot hook is inserted at run time, and the
resulting GET/PUT arrays are checked to be bit-identical to the saved scenario."""
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import Rectangle
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
scen = int(sys.argv[1]) if len(sys.argv) > 1 else 0
SNAP = [30, 90, 150, 210, 270, 330, 390, 450, 540, 630, 750, 900]
src = (HERE / 'battlefield_sim_v2.py').read_text(encoding='utf-8')
hook = ("        if t in SNAP: SNAPS[t] = dict(pos=pos.copy(), side=side.copy(), strength=strength.copy(), target=target.copy(),"
        " moving=moving_now.copy(), routing=routing.copy(), broken=(broken_until > t).copy(), front=front, strikes=list(strikes),"
        " gets=None, terrain=terrain.copy())\n")
anchor = "        # requests\n"
assert src.count(anchor) == 1
src = src.replace(anchor, hook + anchor).split("if __name__ == '__main__':")[0]
ns = {'SNAP': set(SNAP), 'SNAPS': {}, '__name__': 'viz'}; exec(compile(src, 'battlefield_sim_v2(viz)', 'exec'), ns)
g, u, ev, _ = ns['simulate_v2'](2000 + scen); SNAPS = ns['SNAPS']
saved = np.load(HERE / 'scenarios_v2' / f'scenario_{scen:03d}.npz')
assert np.array_equal(g, saved['gets']) and np.array_equal(u, saved['puts']), 'visualised run differs from saved scenario'
print('check: visualised run is bit-identical to saved scenario', scen)
G = 16; U = 100
fig, axes = plt.subplots(3, 4, figsize=(22, 17))
for ax, t in zip(axes.flat, SNAP):
    S = SNAPS[t]; heat = g[t].reshape(G, G)
    ax.imshow(S['terrain'].T, origin='lower', extent=(0, G, 0, G), cmap='Greens_r', vmin=0.2, vmax=1.6, alpha=0.35)
    ax.imshow(np.ma.masked_less(heat.T, np.quantile(g, 0.9)), origin='lower', extent=(0, G, 0, G), cmap='YlOrRd', alpha=0.55,
              vmin=0, vmax=np.quantile(g, 0.999))
    ax.axvline(S['front'], color='k', ls='--', lw=1, alpha=.6)
    alive = S['strength'] > 1
    for side, col in ((0, 'tab:blue'), (1, 'tab:red')):
        m = alive & (S['side'] == side) & ~S['routing'] & ~S['broken']
        ax.scatter(*S['pos'][m].T, s=6 + 40 * S['strength'][m] / U, c=col, alpha=.75, edgecolors='none')
        r = alive & (S['side'] == side) & S['routing']
        ax.scatter(*S['pos'][r].T, s=40, marker='x', c=col, linewidths=1.5)
        b = alive & (S['side'] == side) & S['broken']
        ax.scatter(*S['pos'][b].T, s=30, marker='s', facecolors='none', edgecolors=col, linewidths=1.2)
        mv = alive & (S['side'] == side) & S['moving'] & ~np.isnan(S['target'][:, 0])
        d = S['target'][mv] - S['pos'][mv]; n = np.linalg.norm(d, axis=1, keepdims=True); d = d / np.maximum(n, 1e-9) * np.minimum(n, 1.2)
        ax.quiver(*S['pos'][mv].T, *d.T, angles='xy', scale_units='xy', scale=1, color=col, width=0.004, alpha=.8)
    for cx, cy, mlt, _ in S['strikes']:
        ax.scatter(cx + .5, cy + .5, marker='*', s=160, c='gold', edgecolors='k', linewidths=.6, zorder=5)
    night = ' (night)' if t >= 600 else ''
    ax.set_title(f'{t * 0.5:.0f} min{night}: {int(S["strength"][S["side"] == 0].sum()):,} Blue vs {int(S["strength"][S["side"] == 1].sum()):,} Red', fontsize=11)
    ax.set_xlim(0, G); ax.set_ylim(0, G); ax.set_xticks(range(0, G + 1, 4)); ax.set_yticks(range(0, G + 1, 4)); ax.grid(alpha=.15)
fig.suptitle(f'Battlefield v2, scenario {scen} (seed {2000 + scen}). Dots = formations (size = strength), arrows = movement direction, '
             'x = routing, hollow square = broken down,\nstar = artillery/drone strike, orange = hottest cells (GET requests), green shade = slow terrain '
             '(dark = forest/mountain, light rows = roads), dashed = front line', fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95)); out = HERE / f'viz_v2_scenario_{scen:03d}.png'; fig.savefig(out, dpi=85); print('saved', out.name)
