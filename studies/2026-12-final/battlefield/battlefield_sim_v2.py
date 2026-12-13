"""Battlefield workload generator, version 2 ("realistic and chaotic").  Rules: RULES_V2_CN.md.
Same theatre, grid, forces, window length and request model as version 1 (battlefield_sim.py),
plus terrain, a moving front, order delays, feints, breakdowns, routs (desertion), drone strikes,
reinforcements and a day/night cycle. All extra parameters are in P2."""
import numpy as np, json, sys
from pathlib import Path
from battlefield_sim import P as P1, footprint

P2 = dict(P1)
P2.update(
    windows=960,                                   # 8 hours per scenario (30 s windows), crosses dusk
    terrain_slow=(0.4, 1.0),                       # per-cell speed factor (forest/mountain 0.4 ... open ground 1.0)
    road_rows=2, road_factor=1.5,                  # two random east-west roads per scenario, faster movement
    order_delay=(0, 10),                           # windows between deciding an operation and units starting to move
    feint_prob=0.25, feint_stop=(0.3, 0.7),        # share of operations that are feints: attackers stop part way and return
    breakdown_rate=0.002, breakdown_len=(4, 20),   # per moving formation per window; halted for 2-10 minutes
    rout_strength=0.6, rout_prob=0.05,             # formations below 60 % strength under fire may rout (desert) each window
    rout_speed=0.12,                               # routing formations flee to their rear quickly
    drone_rate=0.3, drone_mult=(1.5, 3.0), drone_len=(1, 2),   # frequent small drone strikes near the front
    reinforce_rate=1 / 120, reinforce_size=(5, 15),            # fresh formations arrive at the rear edge
    night_start=600, night_factor=0.5,             # after window 600 (5 h) activity and operation rate halve
    front_update=0.02,                             # the front line drifts toward the side that holds more cells near it
)

def simulate_v2(seed, p=P2):
    rng = np.random.default_rng(seed); G = p['grid']; F = p['formations_per_side']; T = p['windows']; U = p['units_per_formation']
    terrain = rng.uniform(*p['terrain_slow'], (G, G))
    for r in rng.choice(G, p['road_rows'], replace=False): terrain[:, r] = p['road_factor']
    side = np.r_[np.zeros(F, int), np.ones(F, int)]; front = G / 2
    depth = (p['front_gap'] + rng.exponential(p['front_depth_mean'], 2 * F)).clip(0.2, G / 2 - 0.2)
    pos = np.c_[np.where(side == 0, front - depth, front + depth), rng.uniform(0.5, G - 0.5, 2 * F)]; home = pos.copy()
    strength = np.full(2 * F, float(U)); target = np.full((2 * F, 2), np.nan); speed = np.zeros(2 * F)
    start_at = np.zeros(2 * F, int); broken_until = np.zeros(2 * F, int); routing = np.zeros(2 * F, bool)
    feint_turn = np.full(2 * F, np.nan); strikes = []; events = []
    gets = np.zeros((T, G * G), np.float32); puts = np.zeros((T, G * G), np.float32)
    for t in range(T):
        act = p['night_factor'] if t >= p['night_start'] else 1.0
        # reinforcements arrive at each side's rear edge
        for s in (0, 1):
            if rng.random() < p['reinforce_rate']:
                k = rng.integers(*p['reinforce_size'], endpoint=True)
                newpos = np.c_[np.full(k, 0.3 if s == 0 else G - 0.3), rng.uniform(0.5, G - 0.5, k)]
                side = np.r_[side, np.full(k, s)]; pos = np.r_[pos, newpos]; home = np.r_[home, newpos]
                strength = np.r_[strength, np.full(k, float(U))]; target = np.r_[target, np.c_[np.full(k, front - 1 if s == 0 else front + 1), newpos[:, 1]]]
                speed = np.r_[speed, rng.uniform(*p['speed'], k)]; start_at = np.r_[start_at, np.full(k, t)]
                broken_until = np.r_[broken_until, np.zeros(k, int)]; routing = np.r_[routing, np.zeros(k, bool)]; feint_turn = np.r_[feint_turn, np.full(k, np.nan)]
                events.append(dict(window=t, type='reinforcement', side=s, formations=int(k)))
        # operations (with order delay and feints)
        for s in (0, 1):
            if rng.random() < p['op_rate'] * act:
                row = rng.uniform(1, G - 1); d = rng.integers(*p['op_depth'], endpoint=True)
                obj = np.array([front + d if s == 0 else front - d, row])
                cand = np.where((side == s) & (strength > p['retreat_strength'] * U) & ~routing)[0]
                if len(cand):
                    k = min(len(cand), rng.integers(*p['op_size'], endpoint=True))
                    ch = cand[np.argsort(np.linalg.norm(pos[cand] - obj, axis=1))[:k]]
                    target[ch] = obj + rng.normal(0, 0.5, (k, 2)); speed[ch] = rng.uniform(*p['speed'], k)
                    start_at[ch] = t + rng.integers(*p['order_delay'], endpoint=True, size=k)
                    feint = rng.random() < p['feint_prob']
                    feint_turn[ch] = rng.uniform(*p['feint_stop']) if feint else np.nan
                    dfd = np.where((side != s) & (np.linalg.norm(pos - obj, axis=1) < 4) & ~routing)[0]
                    dfd = dfd[rng.random(len(dfd)) < p['reinforce_prob']]
                    target[dfd] = obj + rng.normal(0, 0.8, (len(dfd), 2)); speed[dfd] = rng.uniform(*p['speed'], len(dfd)) * p['reinforce_speed_factor']
                    start_at[dfd] = t + rng.integers(*p['order_delay'], endpoint=True, size=len(dfd))
                    events.append(dict(window=t, type='operation', side=s, feint=bool(feint), objective=obj.round(2).tolist(), attackers=int(k)))
        # retreat / rout
        weak = (strength < p['retreat_strength'] * U) & ~routing
        target[weak] = home[weak]; speed[weak] = np.maximum(speed[weak], p['speed'][0])
        # movement: delayed start, breakdowns, terrain, feints turning back
        moving = ~np.isnan(target[:, 0]) & (start_at <= t) & (broken_until <= t)
        newly_broken = moving & (rng.random(len(pos)) < p['breakdown_rate'])
        broken_until[newly_broken] = t + rng.integers(*p['breakdown_len'], endpoint=True, size=newly_broken.sum()); moving &= ~newly_broken
        cell = np.clip(pos.astype(int), 0, G - 1); v = speed * terrain[cell[:, 0], cell[:, 1]]
        v = np.where(routing, p['rout_speed'], v)
        vec = np.where(moving[:, None], target - pos, 0.0); dist = np.linalg.norm(vec, axis=1)
        ff = moving & ~np.isnan(feint_turn) & (np.abs(pos[:, 0] - front) > 0) & (dist < np.nan_to_num(feint_turn) * 4)
        target[ff] = home[ff]; feint_turn[ff] = np.nan                      # feint: turn back part way
        step = np.minimum(v, dist); arrived = moving & (dist <= v)
        pos = (pos + np.where(dist[:, None] > 0, vec / np.maximum(dist, 1e-9)[:, None] * step[:, None], 0)).clip(0.01, G - 0.01)
        target[arrived] = np.nan; routing[arrived] = False; moving_now = moving & ~arrived
        # combat
        blue = footprint(pos[side == 0], strength[side == 0], G, p['spread']); red = footprint(pos[side == 1], strength[side == 1], G, p['spread'])
        intensity = np.sqrt(blue * red)
        for s, loss in ((0, p['lanchester_k'] * red / np.maximum(blue, 1.0)), (1, p['lanchester_k'] * blue / np.maximum(red, 1.0))):
            idx = np.where(side == s)[0]; c = np.clip(pos[idx].astype(int), 0, G - 1)
            strength[idx] = np.maximum(0, strength[idx] * (1 - np.minimum(loss[c[:, 0], c[:, 1]], 0.5)))
        # rout (desertion): weakened formations under fire may break and flee to the rear
        c = np.clip(pos.astype(int), 0, G - 1); under_fire = intensity[c[:, 0], c[:, 1]] > 5
        rout = (~routing) & under_fire & (strength < p['rout_strength'] * U) & (rng.random(len(pos)) < p['rout_prob'])
        routing |= rout; target[rout] = home[rout] + rng.normal(0, 1.0, (rout.sum(), 2)); start_at[rout] = t
        # front drifts toward the side holding more ground near it
        near = slice(max(0, int(front) - 2), min(G, int(front) + 2))
        front = float(np.clip(front + p['front_update'] * np.sign(blue[near].sum() - red[near].sum()), 3, G - 3))
        # requests
        units = blue + red
        mov = footprint(pos[moving_now], strength[moving_now], G, p['spread']) if moving_now.any() else 0
        lam_get = act * (p['read_idle'] * units) + p['read_combat'] * intensity
        lam_put = act * (p['write_move'] * mov) + p['write_combat'] * intensity
        if rng.random() < p['strike_rate'] * act:
            strikes.append((rng.integers(max(0, int(front) - 4), min(G, int(front) + 4)), rng.integers(0, G), rng.uniform(*p['strike_mult']), t + rng.integers(*p['strike_len'], endpoint=True)))
        for _ in range(rng.poisson(p['drone_rate'])):
            strikes.append((rng.integers(max(0, int(front) - 3), min(G, int(front) + 3)), rng.integers(0, G), rng.uniform(*p['drone_mult']), t + rng.integers(*p['drone_len'], endpoint=True)))
        strikes = [s for s in strikes if s[3] > t]
        for cx, cy, m, _ in strikes: lam_get[cx, cy] *= m; lam_put[cx, cy] *= m
        gets[t] = rng.poisson(lam_get).reshape(-1); puts[t] = rng.poisson(lam_put).reshape(-1)
    return gets, puts, events, strength

if __name__ == '__main__':
    out = Path(__file__).resolve().parent / 'scenarios_v2'; out.mkdir(exist_ok=True)
    for s in ([int(x) for x in sys.argv[1:]] or [0]):
        g, u, ev, st = simulate_v2(2000 + s)
        np.savez_compressed(out / f'scenario_{s:03d}.npz', gets=g, puts=u); (out / f'scenario_{s:03d}_events.json').write_text(json.dumps(ev))
        n_op = sum(e['type'] == 'operation' for e in ev); n_feint = sum(e.get('feint', False) for e in ev)
        print(f'v2 scenario {s}: GET/window mean {g.sum(1).mean():.0f} max {g.sum(1).max():.0f}, PUT/window mean {u.sum(1).mean():.0f}, '
              f'operations {n_op} (feints {n_feint}), reinforcements {sum(e["type"] == "reinforcement" for e in ev)}, surviving units {st.sum():.0f}', flush=True)
