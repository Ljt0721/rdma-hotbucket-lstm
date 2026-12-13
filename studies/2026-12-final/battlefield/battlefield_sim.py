"""Mechanism-based battlefield KV workload generator (rules: RULES_CN.md, all parameters in P).

Theatre 64 km x 64 km split into a 16 x 16 grid of 4 km cells. Each cell is one KV bucket
(spatial partitioning, as in interest management of large simulations).
1,000 formations (500 Blue, 500 Red) x 100 units = 100,000 entities.
One window = 30 s of simulated time. Per window the generator emits, per cell, the number of
GET requests (state reads) and PUT requests (state updates) issued by the simulation engine.
"""
import numpy as np, json, sys
from pathlib import Path

P = dict(
    grid=16, cell_km=4.0, windows=600,                 # 600 x 30 s = 5 hours of battle per scenario
    formations_per_side=500, units_per_formation=100,
    front_gap=1.0, front_depth_mean=2.0,               # initial distance from the front: 1 cell buffer + exponential(mean 2 cells)
    op_rate=1 / 40,                                    # offensive operations per side per window (Poisson)
    op_size=(5, 15),                                   # formations committed per operation
    op_depth=(2, 5),                                   # objective depth beyond the front (cells)
    speed=(0.04, 0.10),                                # cells per window = 0.16-0.4 km per 30 s = 19-48 km/h
    reinforce_prob=0.5, reinforce_speed_factor=0.6,    # defenders near the threatened cell move toward it
    lanchester_k=0.01,                                 # Lanchester square law: own losses = k x enemy units in cell per window
    retreat_strength=0.4,                              # formations below 40 % strength retreat to their rear
    spread=0.5,                                        # formation footprint (std dev, cells = 2 km)
    read_idle=0.02,                                    # GETs per unit per window (situational awareness)
    read_combat=2.0,                                   # GETs per window per unit of engagement intensity sqrt(B*R)
    write_move=0.10,                                   # PUTs per moving unit per window (position update)
    write_combat=0.5,                                  # PUTs per window per unit of engagement intensity (damage)
    strike_rate=0.05, strike_mult=(2.0, 5.0), strike_len=(1, 3),  # unpredictable artillery strikes
)

def footprint(pos, n, G, spread, rng_unused=None):
    """Expected units per cell for formations at pos (k x 2) with strengths n (k). Gaussian footprint."""
    xs = np.arange(G) + 0.5
    wx = np.exp(-0.5 * ((xs[None, :] - pos[:, :1]) / spread) ** 2)   # k x G
    wy = np.exp(-0.5 * ((xs[None, :] - pos[:, 1:2]) / spread) ** 2)
    wx /= wx.sum(1, keepdims=True); wy /= wy.sum(1, keepdims=True)
    return np.einsum('k,kx,ky->xy', n, wx, wy)                        # G x G

def simulate(seed, p=P):
    rng = np.random.default_rng(seed); G = p['grid']; F = p['formations_per_side']; T = p['windows']
    side = np.r_[np.zeros(F, int), np.ones(F, int)]                     # 0 Blue (west), 1 Red (east)
    front = G / 2
    depth = (p['front_gap'] + rng.exponential(p['front_depth_mean'], 2 * F)).clip(0.2, G / 2 - 0.2)
    x = np.where(side == 0, front - depth, front + depth)
    y = rng.uniform(0.5, G - 0.5, 2 * F)
    pos = np.c_[x, y]; home = pos.copy()
    strength = np.full(2 * F, float(p['units_per_formation']))
    target = np.full((2 * F, 2), np.nan); speed = np.zeros(2 * F)
    strikes = []                                                        # (cell_x, cell_y, mult, until)
    gets = np.zeros((T, G, G), np.float32); puts = np.zeros((T, G, G), np.float32)
    events = []
    for t in range(T):
        # 1. operations: each side may launch an offensive at a random frontline sector
        for s in (0, 1):
            if rng.random() < p['op_rate']:
                row = rng.uniform(1, G - 1); d = rng.integers(*p['op_depth'], endpoint=True)
                obj = np.array([front + d if s == 0 else front - d, row])
                cand = np.where((side == s) & (strength > p['retreat_strength'] * p['units_per_formation']))[0]
                if len(cand):
                    k = min(len(cand), rng.integers(*p['op_size'], endpoint=True))
                    chosen = cand[np.argsort(np.linalg.norm(pos[cand] - obj, axis=1))[:k]]
                    target[chosen] = obj + rng.normal(0, 0.5, (k, 2)); speed[chosen] = rng.uniform(*p['speed'], k)
                    dfd = np.where((side != s) & (np.linalg.norm(pos - obj, axis=1) < 4))[0]
                    dfd = dfd[rng.random(len(dfd)) < p['reinforce_prob']]
                    target[dfd] = obj + rng.normal(0, 0.8, (len(dfd), 2))
                    speed[dfd] = rng.uniform(*p['speed'], len(dfd)) * p['reinforce_speed_factor']
                    events.append(dict(window=t, side=s, objective=obj.round(2).tolist(), attackers=int(k), defenders=int(len(dfd))))
        # 2. retreat of weakened formations
        weak = strength < p['retreat_strength'] * p['units_per_formation']
        target[weak] = home[weak]; speed[weak] = np.maximum(speed[weak], p['speed'][0])
        # 3. movement toward targets
        moving = ~np.isnan(target[:, 0])
        vec = np.where(moving[:, None], target - pos, 0.0); dist = np.linalg.norm(vec, axis=1)
        step = np.minimum(speed, dist); arrived = moving & (dist <= speed)
        pos = pos + np.where(dist[:, None] > 0, vec / np.maximum(dist, 1e-9)[:, None] * step[:, None], 0)
        pos = pos.clip(0.01, G - 0.01)
        target[arrived] = np.nan; moving_now = moving & ~arrived
        # 4. units per cell, combat (Lanchester square law) in cells with both sides present
        blue = footprint(pos[side == 0], strength[side == 0], G, p['spread'])
        red = footprint(pos[side == 1], strength[side == 1], G, p['spread'])
        intensity = np.sqrt(blue * red)                                  # engagement intensity per cell
        loss_b = p['lanchester_k'] * red / np.maximum(blue, 1.0)   # fraction of own units lost per window
        loss_r = p['lanchester_k'] * blue / np.maximum(red, 1.0)
        # distribute cell losses back to formations proportionally to their presence
        for s, loss in ((0, loss_b), (1, loss_r)):
            idx = np.where(side == s)[0]
            cells = np.clip(pos[idx].astype(int), 0, G - 1)
            frac = loss[cells[:, 0], cells[:, 1]]                       # loss fraction per unit at formation centre
            strength[idx] = np.maximum(0, strength[idx] * (1 - np.minimum(frac, 0.5)))
        # 5. requests issued by the simulation engine in this window
        units = blue + red
        mov = footprint(pos[moving_now], strength[moving_now], G, p['spread']) if moving_now.any() else 0
        lam_get = p['read_idle'] * units + p['read_combat'] * intensity
        lam_put = p['write_move'] * mov + p['write_combat'] * intensity
        if rng.random() < p['strike_rate']:
            cx, cy = rng.integers(max(0, int(front) - 4), min(G, int(front) + 4)), rng.integers(0, G)
            strikes.append((cx, cy, rng.uniform(*p['strike_mult']), t + rng.integers(*p['strike_len'], endpoint=True)))
        strikes = [s for s in strikes if s[3] > t]
        for cx, cy, m, _ in strikes:
            lam_get[cx, cy] *= m; lam_put[cx, cy] *= m
        gets[t] = rng.poisson(lam_get); puts[t] = rng.poisson(lam_put)
    return gets.reshape(T, G * G), puts.reshape(T, G * G), events, strength

if __name__ == '__main__':
    out = Path(__file__).resolve().parent
    seeds = [int(s) for s in sys.argv[1:]] or [0]
    for s in seeds:
        g, u, ev, st = simulate(1000 + s)
        np.savez_compressed(out / 'scenarios' / f'scenario_{s:03d}.npz', gets=g, puts=u)
        (out / 'scenarios' / f'scenario_{s:03d}_events.json').write_text(json.dumps(ev))
        print(f'scenario {s}: GET/window mean {g.sum(1).mean():.0f} max {g.sum(1).max():.0f}, '
              f'PUT/window mean {u.sum(1).mean():.0f}, operations {len(ev)}, surviving units {st.sum():.0f}', flush=True)
