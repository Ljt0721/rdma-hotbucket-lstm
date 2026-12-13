"""Battlefield workload generator, version 3 (rules: RULES_V3_CN.md). High-intensity manoeuvre warfare.
Physics runs on a 32 x 32 grid of 4 km cells (128 km x 128 km theatre); every 2 x 2 block of physics cells
(8 km x 8 km) is one KV bucket, so the bucket grid stays 16 x 16 = 256 buckets.
All physical parameters (speed, footprint, Lanchester constant, request rates) are those of v1/v2 in km terms.
New in v3: per-row front line that bends, reserves and commander-planned breakthroughs (concentration of force),
slower reinforcements. Kept from v2: terrain, roads, order delays, feints, breakdowns, routs, drone strikes, night."""
import numpy as np, json, sys
from pathlib import Path

P3 = dict(
    fine=32, bucket=16, cell_km=4.0, windows=960,                         # 8 h; physics cells are 4 km
    formations_per_side=500, units_per_formation=100,
    reserve_share=0.3, reserve_depth=(5.0, 9.0),                          # 30 % held 20-36 km behind the front
    front_gap=1.0, front_depth_mean=2.0,                                  # line formations: 4 km gap + exp(8 km)
    speed=(0.04, 0.10), spread=0.5,                                       # 19-48 km/h; footprint std 2 km
    terrain_slow=(0.4, 1.0), road_rows=3, road_factor=1.5,
    probe_rate=1 / 60, probe_size=(3, 8), probe_depth=(1.0, 2.5),         # small probing attacks by line units, ~every 30 min per side
    main_rate=1 / 180, main_scout_noise=0.3,                              # main efforts ~every 90 min per side; intelligence error 30 %
    main_reserves=(20, 60), assembly_depth=2.0, assembly_max=60,          # 20-60 reserve formations assemble 8 km behind the front, max 30 min
    main_depth=(3.0, 6.0), main_line_support=(5, 15),                     # objective 12-24 km beyond the local front
    defend_radius=2.0, reinforce_prob=0.5, reinforce_speed_factor=0.6,    # defenders within 8 km respond
    lanchester_k=0.01, retreat_strength=0.4,
    rest_windows=(60, 120),                                               # after an operation formations rest 30-60 min, then return to reserve/line
    order_delay=(0, 10), feint_prob=0.25, feint_stop=(0.3, 0.7),
    breakdown_rate=0.002, breakdown_len=(4, 20),
    rout_strength=0.6, rout_prob=0.05, rout_speed=0.12,
    strike_rate=0.05, strike_mult=(2.0, 5.0), strike_len=(1, 3),
    drone_rate=0.3, drone_mult=(1.5, 3.0), drone_len=(1, 2),
    reinforce_rate=1 / 240, reinforce_size=(3, 8),                        # one batch every ~2 h per side, joins the reserve
    night_start=600, night_factor=0.5,
    front_rate=0.01, front_smooth=0.2,                                    # local front moves up to 40 m per 30 s where one side dominates
    read_idle=0.02, read_combat=2.0, write_move=0.10, write_combat=0.5,
)

def footprint(pos, n, G, spread):
    xs = np.arange(G) + 0.5
    wx = np.exp(-0.5 * ((xs[None, :] - pos[:, :1]) / spread) ** 2); wy = np.exp(-0.5 * ((xs[None, :] - pos[:, 1:2]) / spread) ** 2)
    wx /= wx.sum(1, keepdims=True); wy /= wy.sum(1, keepdims=True)
    return np.einsum('k,kx,ky->xy', n, wx, wy)

def simulate_v3(seed, p=P3, snap=None):
    rng = np.random.default_rng(seed); G = p['fine']; F = p['formations_per_side']; T = p['windows']; U = p['units_per_formation']
    terrain = rng.uniform(*p['terrain_slow'], (G, G))
    for r in rng.choice(G, p['road_rows'], replace=False): terrain[:, r] = p['road_factor']
    front = np.full(G, G / 2.0)                                           # front x position for every row y
    side = np.r_[np.zeros(F, int), np.ones(F, int)]
    reserve = rng.random(2 * F) < p['reserve_share']
    y = rng.uniform(0.5, G - 0.5, 2 * F)
    depth = np.where(reserve, rng.uniform(*p['reserve_depth'], 2 * F), p['front_gap'] + rng.exponential(p['front_depth_mean'], 2 * F)).clip(0.2, G / 2 - 0.2)
    pos = np.c_[np.where(side == 0, G / 2 - depth, G / 2 + depth), y]; home = pos.copy()
    n = 2 * F
    strength = np.full(n, float(U)); target = np.full((n, 2), np.nan); speed = np.zeros(n)
    start_at = np.zeros(n, int); broken_until = np.zeros(n, int); routing = np.zeros(n, bool)
    feint_turn = np.full(n, np.nan); busy_until = np.zeros(n, int); launch = {}           # launch[t] = list of (formation ids, objective)
    strikes = []; events = []
    B = p['bucket']; gets = np.zeros((T, B * B), np.float32); puts = np.zeros((T, B * B), np.float32)
    def local_front(yy): return front[np.clip(yy.astype(int), 0, G - 1)]
    def add(k, s, xy, is_res, t):
        nonlocal side, pos, home, strength, target, speed, start_at, broken_until, routing, feint_turn, busy_until, reserve
        side = np.r_[side, np.full(k, s)]; pos = np.r_[pos, xy]; home = np.r_[home, xy]; strength = np.r_[strength, np.full(k, float(U))]
        target = np.r_[target, np.full((k, 2), np.nan)]; speed = np.r_[speed, np.zeros(k)]; start_at = np.r_[start_at, np.full(k, t)]
        broken_until = np.r_[broken_until, np.zeros(k, int)]; routing = np.r_[routing, np.zeros(k, bool)]
        feint_turn = np.r_[feint_turn, np.full(k, np.nan)]; busy_until = np.r_[busy_until, np.zeros(k, int)]; reserve = np.r_[reserve, np.full(k, is_res)]
    def order(ids, obj, t, sp=None, delay=True, spread_m=0.5):
        target[ids] = obj + rng.normal(0, spread_m, (len(ids), 2)); speed[ids] = sp if sp is not None else rng.uniform(*p['speed'], len(ids))
        start_at[ids] = t + (rng.integers(*p['order_delay'], endpoint=True, size=len(ids)) if delay else 0)
    for t in range(T):
        act = p['night_factor'] if t >= p['night_start'] else 1.0
        free = (strength > p['retreat_strength'] * U) & ~routing & (busy_until <= t) & np.isnan(target[:, 0])
        # reinforcements join the reserve at the rear edge
        for s in (0, 1):
            if rng.random() < p['reinforce_rate']:
                k = rng.integers(*p['reinforce_size'], endpoint=True); yy = rng.uniform(0.5, G - 0.5, k)
                add(k, s, np.c_[np.full(k, 0.3 if s == 0 else G - 0.3), yy], True, t); free = np.r_[free, np.zeros(k, bool)]
                ids = np.arange(len(pos) - k, len(pos)); order(ids, np.c_[np.where(s == 0, local_front(yy) - 6, local_front(yy) + 6), yy].mean(0), t)
                events.append(dict(window=t, type='reinforcement', side=s, formations=int(k)))
        # main effort: scout the weakest enemy sector, assemble reserves behind it, then break through
        for s in (0, 1):
            if rng.random() < p['main_rate'] * act:
                enemy = (side != s) & (strength > 0)
                ey = np.bincount(np.clip(pos[enemy, 1].astype(int), 0, G - 1), weights=strength[enemy] * (np.abs(pos[enemy, 0] - local_front(pos[enemy, 1])) < 3), minlength=G)
                ey = np.convolve(ey, np.ones(5) / 5, 'same') * rng.uniform(1 - p['main_scout_noise'], 1 + p['main_scout_noise'], G)
                row = float(np.argmin(ey[2:-2]) + 2.5)
                res = np.where(free & (side == s) & reserve)[0]
                if len(res) >= p['main_reserves'][0]:
                    k = min(len(res), rng.integers(*p['main_reserves'], endpoint=True))
                    ids = res[np.argsort(np.abs(pos[res, 1] - row))[:k]]
                    lf = local_front(np.array([row]))[0]; sign = 1 if s == 0 else -1
                    order(ids, np.array([lf - sign * p['assembly_depth'], row]), t, delay=False, spread_m=0.8)
                    busy_until[ids] = t + 10 ** 6
                    obj = np.array([lf + sign * rng.uniform(*p['main_depth']), row])
                    launch.setdefault(t + p['assembly_max'], []).append((ids, obj, s))
                    events.append(dict(window=t, type='main_effort_assembly', side=s, row=round(row, 1), reserves=int(k), launch_by=int(t + p['assembly_max'])))
        # launch assembled main efforts (when assembled or after the maximum assembly time)
        for lt in [x for x in launch if x <= t or True]:
            keep = []
            for ids, obj, s in launch[lt]:
                assembled = np.isnan(target[ids, 0]).mean() > 0.7
                if assembled or t >= lt:
                    line = np.where(free & (side == s) & ~reserve)[0]
                    sup = line[np.argsort(np.linalg.norm(pos[line] - obj, axis=1))[:rng.integers(*p['main_line_support'], endpoint=True)]] if len(line) else np.array([], int)
                    att = np.r_[ids, sup].astype(int); order(att, obj, t); busy_until[att] = t + 10 ** 6
                    feint_turn[att] = np.nan
                    dfd = np.where((side != s) & (np.linalg.norm(pos - obj, axis=1) < p['defend_radius'] * 2) & ~routing)[0]
                    dfd = dfd[rng.random(len(dfd)) < p['reinforce_prob']]
                    order(dfd, obj, t, sp=rng.uniform(*p['speed'], len(dfd)) * p['reinforce_speed_factor'], spread_m=0.8)
                    events.append(dict(window=t, type='main_effort_attack', side=s, objective=np.round(obj, 1).tolist(), attackers=int(len(att)), defenders=int(len(dfd))))
                else:
                    keep.append((ids, obj, s))
            if keep: launch[lt] = keep
            else: del launch[lt]
        # probing attacks by line units (some are feints)
        for s in (0, 1):
            if rng.random() < p['probe_rate'] * act:
                row = rng.uniform(1, G - 1); lf = local_front(np.array([row]))[0]; sign = 1 if s == 0 else -1
                obj = np.array([lf + sign * rng.uniform(*p['probe_depth']), row])
                cand = np.where(free & (side == s) & ~reserve)[0]
                if len(cand):
                    k = min(len(cand), rng.integers(*p['probe_size'], endpoint=True)); ids = cand[np.argsort(np.linalg.norm(pos[cand] - obj, axis=1))[:k]]
                    order(ids, obj, t); busy_until[ids] = t + 10 ** 6
                    feint = rng.random() < p['feint_prob']; feint_turn[ids] = rng.uniform(*p['feint_stop']) if feint else np.nan
                    dfd = np.where((side != s) & (np.linalg.norm(pos - obj, axis=1) < p['defend_radius']) & ~routing)[0]
                    dfd = dfd[rng.random(len(dfd)) < p['reinforce_prob']]
                    order(dfd, obj, t, sp=rng.uniform(*p['speed'], len(dfd)) * p['reinforce_speed_factor'], spread_m=0.8)
                    events.append(dict(window=t, type='probe', side=s, feint=bool(feint), objective=np.round(obj, 1).tolist(), attackers=int(k)))
        # weakened formations retreat to the rear
        weak = (strength < p['retreat_strength'] * U) & ~routing & (strength > 0)
        rear = np.c_[np.where(side == 0, local_front(pos[:, 1]) - 6, local_front(pos[:, 1]) + 6), pos[:, 1]]
        target[weak] = rear[weak]; speed[weak] = np.maximum(speed[weak], p['speed'][0]); busy_until[weak] = t + 10 ** 6
        # movement
        moving = ~np.isnan(target[:, 0]) & (start_at <= t) & (broken_until <= t)
        nb = moving & (rng.random(len(pos)) < p['breakdown_rate'])
        broken_until[nb] = t + rng.integers(*p['breakdown_len'], endpoint=True, size=nb.sum()); moving &= ~nb
        c = np.clip(pos.astype(int), 0, G - 1); v = np.where(routing, p['rout_speed'], speed * terrain[c[:, 0], c[:, 1]])
        vec = np.where(moving[:, None], target - pos, 0.0); dist = np.linalg.norm(vec, axis=1)
        ff = moving & ~np.isnan(feint_turn) & (dist < np.nan_to_num(feint_turn) * 2)
        target[ff] = rear[ff]; feint_turn[ff] = np.nan
        step = np.minimum(v, dist); arrived = moving & (dist <= v)
        pos = (pos + np.where(dist[:, None] > 0, vec / np.maximum(dist, 1e-9)[:, None] * step[:, None], 0)).clip(0.01, G - 0.01)
        target[arrived] = np.nan; routing[arrived] = False
        # formations that finished an operation rest, then become free again (assembled reserves wait for launch)
        done = arrived & (busy_until > t + 10 ** 5)
        waiting = np.zeros(len(pos), bool)
        for lst in launch.values():
            for ids, _, _ in lst: waiting[ids] = True
        done &= ~waiting
        busy_until[done] = t + rng.integers(*p['rest_windows'], endpoint=True, size=done.sum())
        moving_now = moving & ~arrived
        # combat (Lanchester square law on 4 km cells)
        blue = footprint(pos[side == 0], strength[side == 0], G, p['spread']); red = footprint(pos[side == 1], strength[side == 1], G, p['spread'])
        inten = np.sqrt(blue * red)
        for s, loss in ((0, p['lanchester_k'] * red / np.maximum(blue, 1.0)), (1, p['lanchester_k'] * blue / np.maximum(red, 1.0))):
            idx = np.where(side == s)[0]; cc = np.clip(pos[idx].astype(int), 0, G - 1)
            strength[idx] = np.maximum(0, strength[idx] * (1 - np.minimum(loss[cc[:, 0], cc[:, 1]], 0.5)))
        cc = np.clip(pos.astype(int), 0, G - 1); fire = inten[cc[:, 0], cc[:, 1]] > 5
        rout = ~routing & fire & (strength < p['rout_strength'] * U) & (strength > 0) & (rng.random(len(pos)) < p['rout_prob'])
        routing |= rout; target[rout] = rear[rout]; start_at[rout] = t; busy_until[rout] = t + 10 ** 6
        # per-row front: moves toward the side that dominates within 8 km of the local front
        xs = np.arange(G) + 0.5; near = np.abs(xs[:, None] - front[None, :]) < 2
        bsum = (blue * near).sum(0); rsum = (red * near).sum(0)
        front = (front + p['front_rate'] * (bsum - rsum) / np.maximum(bsum + rsum, 1.0)).clip(3, G - 3)
        front = (1 - p['front_smooth']) * front + p['front_smooth'] * np.convolve(np.r_[front[0], front, front[-1]], [1/3, 1/3, 1/3], 'valid')
        # requests on 4 km cells, aggregated to 8 km buckets
        units = blue + red
        mov = footprint(pos[moving_now], strength[moving_now], G, p['spread']) if moving_now.any() else np.zeros((G, G))
        lg = act * p['read_idle'] * units + p['read_combat'] * inten; lp = act * p['write_move'] * mov + p['write_combat'] * inten
        if rng.random() < p['strike_rate'] * act:
            yy = rng.integers(0, G); strikes.append((int(np.clip(front[yy] + rng.uniform(-4, 4), 0, G - 1)), yy, rng.uniform(*p['strike_mult']), t + rng.integers(*p['strike_len'], endpoint=True)))
        for _ in range(rng.poisson(p['drone_rate'])):
            yy = rng.integers(0, G); strikes.append((int(np.clip(front[yy] + rng.uniform(-3, 3), 0, G - 1)), yy, rng.uniform(*p['drone_mult']), t + rng.integers(*p['drone_len'], endpoint=True)))
        strikes = [x for x in strikes if x[3] > t]
        for sx, sy, m, _ in strikes: lg[sx, sy] *= m; lp[sx, sy] *= m
        r = G // B
        gets[t] = rng.poisson(lg).reshape(B, r, B, r).sum((1, 3)).reshape(-1); puts[t] = rng.poisson(lp).reshape(B, r, B, r).sum((1, 3)).reshape(-1)
        if snap is not None and t in snap:
            snap[t] = dict(pos=pos.copy(), side=side.copy(), strength=strength.copy(), target=target.copy(), moving=moving_now.copy(),
                           routing=routing.copy(), broken=(broken_until > t).copy(), reserve=reserve.copy(), front=front.copy(),
                           strikes=list(strikes), terrain=terrain.copy())
    return gets, puts, events, strength

if __name__ == '__main__':
    out = Path(__file__).resolve().parent / 'scenarios_v3'; out.mkdir(exist_ok=True)
    for s in ([int(x) for x in sys.argv[1:]] or [0]):
        g, u, ev, st = simulate_v3(3000 + s)
        np.savez_compressed(out / f'scenario_{s:03d}.npz', gets=g, puts=u); (out / f'scenario_{s:03d}_events.json').write_text(json.dumps(ev))
        cnt = lambda k: sum(e['type'] == k for e in ev)
        print(f'v3 scenario {s}: GET/window mean {g.sum(1).mean():.0f} max {g.sum(1).max():.0f}, PUT mean {u.sum(1).mean():.0f}; '
              f'main efforts {cnt("main_effort_attack")}, probes {cnt("probe")}, reinforcements {cnt("reinforcement")}, surviving {st.sum():.0f}', flush=True)
