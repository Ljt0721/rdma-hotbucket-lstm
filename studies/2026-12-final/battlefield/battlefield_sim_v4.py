"""Battlefield workload generator, version 4 (rules and literature: RULES_V4_CN.md).
High-intensity manoeuvre warfare over 72 h (three day/night cycles, starting 06:00).
Physics: 32 x 32 cells of 4 km (128 km theatre); every 2 x 2 cells form one KV bucket (16 x 16 = 256 buckets).
One window = 30 s, 2880 windows per day.  Output per scenario: gets, puts [8640, 256] (request counts per window and bucket).
New in v4 (all calibrated to historical data, see RULES_V4_CN.md):
  attrition in % per day by combat-power ratio with Dupuy posture factors; advance in contact <= 25 km/day;
  main efforts planned at dusk, assembled at night, launched at dawn, sized by the 3:1 rule, culminating after 6-12 h;
  night raids, counterattacks against salients, rotation/rest/merge of depleted formations, probabilistic routs, desertion."""
import numpy as np, json, sys, argparse
from pathlib import Path

DAY = 2880                     # 30-s windows per day
P4 = dict(
    fine=32, bucket=16, windows=3 * DAY, start_hour=6.0, dusk=19.0, dawn=6.0,
    formations_per_side=500, units=100, capacity=1400,
    reserve_share=0.3, reserve_depth=(5.0, 9.0), front_gap=1.0, front_depth_mean=2.0,
    speed=(0.04, 0.10), night_march=0.7, spread=0.5,                       # 19-48 km/h on roads, x0.7 at night
    terrain_slow=(0.4, 1.0), road_rows=3, road_factor=1.5,
    # attrition: fractional loss per day = d0 * (enemy combat power / own combat power), capped
    d0=0.03, loss_cap=4.0, interdiction=0.01, contact_thr=5.0,
    posture_attack=1.0, posture_withdraw=1.15, posture_hasty=1.3, posture_prepared=1.5, prepared_after=720, terrain_def_max=1.5,
    # advance in contact: up to 25 km/day at >= 3:1 combat-power ratio, 0 at <= 1:1, slowing down during the operation
    adv_max=25.0 / 4 / DAY, adv_full_ratio=3.0, adv_decay=0.5, max_beyond_front=0.5, front_smooth=0.002,   # line straightens over ~4 h
    # main efforts
    main_prob=0.7, opening_prob=0.5, scout_noise=0.3, sector_halfwidth=1.5, sector_depth=3.0, force_ratio=3.0,
    main_min=10, main_max=80, main_abort=0.6, assembly_depth=2.0, launch_spread=240, main_depth=(3.0, 6.0),
    main_line_support=(5, 15), main_duration=(720, 1440),
    # probes by day, raids by night (3x)
    probe_rate_day=1 / 360, night_raid_mult=3.0, probe_size=(3, 8), probe_depth=(1.0, 2.5), probe_duration=(120, 360),
    feint_prob=0.25, feint_stop=(0.3, 0.7),
    # defender reaction (slower at night)
    defend_radius=2.0, react_prob_day=0.3, react_prob_night=0.2, order_delay=(0, 10), night_delay_mult=2.0, react_speed_factor=0.6,
    # counterattacks against salients
    counter_check=120, counter_lookback=720, counter_trigger=1.0, counter_prob=0.5, counter_size=(10, 30),
    counter_duration=(480, 960), counter_cooldown=720,
    # rotation, rest, merge
    relieve_after=(720, 1440), relieve_below=0.85, rest_min=480, rest_regain=0.02 / 120, rest_depth=6.0,
    weak_below=0.5, weak_hazard=0.01, merge_below=0.3,
    # routs and desertion (hazards, no fixed breakpoint)
    rout_onset=0.06, rout_scale=0.002, rout_cap=0.02, rout_speed=0.12, desert_base=0.002, desert_stress=5.0,
    # friction
    breakdown_rate=0.002, breakdown_len=(4, 20), reinforce_rate=1 / 1440, reinforce_size=(3, 8),
    # fire strikes (workload bursts); drones halved at night
    strike_rate=0.05, strike_mult=(2.0, 5.0), strike_len=(1, 3), drone_rate=0.3, drone_night=0.5, drone_mult=(1.5, 3.0), drone_len=(1, 2),
    # workload
    read_idle=0.02, read_night=0.6, read_combat=2.0, write_move=0.10, write_combat=0.5,
    quiet=0.2,                                                          # contact without an attack in progress: 20 % intensity
)
VARIANTS = dict(base={},
                low=dict(d0=0.015, adv_max=12.5 / 4 / DAY, main_prob=0.5),
                high=dict(d0=0.06, adv_max=40.0 / 4 / DAY, main_prob=0.9))
HOLD, MOVE, ATTACK, WITHDRAW, ROUT = 0, 1, 2, 3, 4          # tasks
LINE, RESERVE, REST = 0, 1, 2                                 # roles
K_NONE, K_MAIN, K_PROBE, K_COUNTER, K_REACT = 0, 1, 2, 3, 4   # operation kinds


def simulate_v4(seed, p=P4, snap=None):
    rng = np.random.default_rng(seed); G = p['fine']; F = p['formations_per_side']; T = p['windows']; U = p['units']; N = p['capacity']
    terrain = rng.uniform(*p['terrain_slow'], (G, G))
    for r in rng.choice(G, p['road_rows'], replace=False): terrain[:, r] = p['road_factor']
    tdef = 1 + (p['terrain_def_max'] - 1) * (1 - np.clip(terrain, p['terrain_slow'][0], 1.0)) / (1 - p['terrain_slow'][0])
    front = np.full(G, G / 2.0); front_hist = {}
    xs = np.arange(G) + 0.5
    # ---- state
    alive = np.zeros(N, bool); side = np.zeros(N, int); pos = np.zeros((N, 2)); home = np.zeros((N, 2)); strength = np.zeros(N)
    role = np.zeros(N, int); task = np.zeros(N, int); target = np.full((N, 2), np.nan); speed = np.zeros(N)
    start_at = np.zeros(N, int); broken_until = np.zeros(N, int); feint_turn = np.full(N, np.nan)
    op_kind = np.zeros(N, int); op_start = np.zeros(N, int); op_end = np.zeros(N, int); still_since = np.zeros(N, int)
    relieve_at = np.full(N, -1); rest_since = np.full(N, -1); pending = np.zeros(N, bool); loss_ema = np.zeros(N)
    n_used = 2 * F
    sd = np.r_[np.zeros(F, int), np.ones(F, int)]; res0 = rng.random(2 * F) < p['reserve_share']
    yy = rng.uniform(0.5, G - 0.5, 2 * F)
    dep = np.where(res0, rng.uniform(*p['reserve_depth'], 2 * F), p['front_gap'] + rng.exponential(p['front_depth_mean'], 2 * F)).clip(0.2, G / 2 - 0.2)
    alive[:2 * F] = True; side[:2 * F] = sd; pos[:2 * F] = np.c_[np.where(sd == 0, G / 2 - dep, G / 2 + dep), yy]; home[:] = pos
    strength[:2 * F] = U; role[:2 * F] = np.where(res0, RESERVE, LINE); still_since[:] = -p['prepared_after']   # initial positions are prepared
    launches = []; strikes = []; events = []; cool = [0, 0]
    B = p['bucket']; gets = np.zeros((T, B * B), np.float32); puts = np.zeros((T, B * B), np.float32)
    C_prev = [np.zeros((G, G)), np.zeros((G, G))]
    diag = dict(contact_days=0.0, contact_loss=0.0, contact_strength_days=0.0, peak_rate=0.0)

    hour = lambda t: (p['start_hour'] + t / 120.0) % 24
    is_night = lambda t: hour(t) >= p['dusk'] or hour(t) < p['dawn']
    def next_night(t):
        h = hour(t); return t if is_night(t) else t + int(round((p['dusk'] - h) * 120))
    def next_dawn(t):
        h = hour(t); d = (p['dawn'] - h) % 24; return t + int(round(d * 120))
    def lf(y): return front[np.clip(np.asarray(y).astype(int), 0, G - 1)]
    sgn = lambda s: 1 if s == 0 else -1
    def order(ids, obj, t, new_task, sp=None, delay=True, spread_m=0.5, night_only=False, dmult=1.0):
        if len(ids) == 0: return
        target[ids] = np.asarray(obj) + rng.normal(0, spread_m, (len(ids), 2)); target[ids] = target[ids].clip(0.05, G - 0.05)
        speed[ids] = sp if sp is not None else rng.uniform(*p['speed'], len(ids))
        st = t + ((rng.integers(*p['order_delay'], endpoint=True, size=len(ids)) * dmult).astype(int) if delay else 0)
        if night_only: st = np.maximum(st, next_night(t))
        start_at[ids] = st; task[ids] = new_task; feint_turn[ids] = np.nan
    def free_mask():
        return alive & (task == HOLD) & (role != REST) & ~pending & (strength > p['weak_below'] * U)
    def react(s_att, point, radius, t):
        night = is_night(t)
        d = np.where(alive & (side != s_att) & (task == HOLD) & (role != REST) & ~pending & (np.linalg.norm(pos - point, axis=1) < radius))[0]
        d = d[rng.random(len(d)) < (p['react_prob_night'] if night else p['react_prob_day'])]
        order(d, point, t, MOVE, sp=rng.uniform(*p['speed'], len(d)) * p['react_speed_factor'], spread_m=0.8,
              dmult=p['night_delay_mult'] if night else 1.0); op_kind[d] = K_REACT
        return len(d)
    def rest_order(ids, t, night_only):
        if len(ids) == 0: return
        s_ = side[ids]; tgt = np.c_[lf(pos[ids, 1]) - np.where(s_ == 0, 1, -1) * p['rest_depth'], pos[ids, 1]]
        for i, g in zip(ids, tgt): order(np.array([i]), g, t, MOVE, night_only=night_only, spread_m=0.3)
        role[ids] = REST; rest_since[ids] = -1; relieve_at[ids] = -1; op_kind[ids] = K_NONE
    def plan_main(s, t, opening):
        sg = sgn(s); en = alive & (side != s) & (np.abs(pos[:, 0] - lf(pos[:, 1])) < p['sector_depth'])
        ey = np.bincount(np.clip(pos[en, 1].astype(int), 0, G - 1), weights=strength[en], minlength=G)
        ey = np.convolve(ey, np.ones(3), 'same') * rng.uniform(1 - p['scout_noise'], 1 + p['scout_noise'], G)
        r = int(np.argmin(ey[2:-2]) + 2); row = r + 0.5
        own_line = alive & (side == s) & (role == LINE) & (np.abs(pos[:, 1] - row) < p['sector_halfwidth']) & (np.abs(pos[:, 0] - lf(pos[:, 1])) < p['sector_depth'])
        # 3:1 in combat power against a defender in prepared positions (posture 1.5): total formations needed, minus line support
        need = p['force_ratio'] * p['posture_prepared'] * ey[r] / U - np.mean(p['main_line_support'])
        k = int(np.clip(np.ceil(need), p['main_min'], p['main_max']))
        res = np.where(free_mask() & (side == s) & (role == RESERVE))[0]
        if len(res) < p['main_abort'] * k:
            events.append(dict(window=t, type='main_effort_aborted', side=s, row=row, needed=k, available=int(len(res)))); return
        k = min(k, len(res)); ids = res[np.argsort(np.abs(pos[res, 1] - row))[:k]]
        asm = np.array([lf(row) - sg * p['assembly_depth'], row])
        if opening:
            pos[ids] = asm + rng.normal(0, 0.8, (k, 2)); task[ids] = HOLD; launch_at = t + int(rng.integers(0, p['launch_spread']))
        else:
            order(ids, asm, t, MOVE, delay=False, spread_m=0.8, night_only=True); launch_at = next_dawn(t) + int(rng.integers(0, p['launch_spread']))
        pending[ids] = True; launches.append(dict(ids=ids, side=s, row=row, at=launch_at))
        events.append(dict(window=t, type='main_effort_planned', side=s, row=row, formations=k, enemy_estimate=float(ey[r]), launch_at=launch_at, opening=opening))
    def launch_attack(ids, s, obj, t, kind, dur):
        role[ids] = LINE; pending[ids] = False; order(ids, obj, t, ATTACK, delay=(kind == K_PROBE), spread_m=0.6)
        op_kind[ids] = kind; op_start[ids] = t; op_end[ids] = t + int(rng.integers(*dur, endpoint=True)); relieve_at[ids] = -1

    for t in range(T):
        night = is_night(t); h = hour(t)
        # 1 reinforcements (move up at night)
        for s in (0, 1):
            if rng.random() < p['reinforce_rate']:
                k = min(int(rng.integers(*p['reinforce_size'], endpoint=True)), N - n_used)
                if k <= 0: continue
                ids = np.arange(n_used, n_used + k); n_used += k; y_ = rng.uniform(0.5, G - 0.5, k)
                alive[ids] = True; side[ids] = s; strength[ids] = U; role[ids] = RESERVE; pos[ids] = np.c_[np.full(k, 0.3 if s == 0 else G - 0.3), y_]
                home[ids] = pos[ids]; still_since[ids] = t
                for i in ids: order(np.array([i]), [lf(pos[i, 1]) - sgn(s) * rng.uniform(*p['reserve_depth']), pos[i, 1]], t, MOVE, night_only=True, spread_m=0.3)
                events.append(dict(window=t, type='reinforcement', side=s, formations=int(k)))
        # 2 main efforts: planned at dusk (or opening offensive at t=0), assembled at night, launched at dawn
        if t == 0:
            for s in (0, 1):
                if rng.random() < p['opening_prob']: plan_main(s, t, True)
        if t > 0 and int(round((h - p['dusk']) * 120)) == 0 and abs(h - p['dusk']) < 1 / 240:
            for s in (0, 1):
                if rng.random() < p['main_prob']: plan_main(s, t, False)
        due = [L for L in launches if L['at'] <= t]; launches[:] = [L for L in launches if L['at'] > t]
        for L in due:
            s = L['side']; sg = sgn(s); ids = L['ids'][alive[L['ids']]]
            if len(ids) == 0: continue
            row = L['row']; obj = np.array([lf(row) + sg * rng.uniform(*p['main_depth']), row])
            line = np.where(free_mask() & (side == s) & (role == LINE))[0]
            sup = line[np.argsort(np.linalg.norm(pos[line] - obj, axis=1))[:int(rng.integers(*p['main_line_support'], endpoint=True))]] if len(line) else np.array([], int)
            att = np.r_[ids, sup].astype(int); launch_attack(att, s, obj, t, K_MAIN, p['main_duration'])
            nd = react(s, obj, p['defend_radius'], t)
            events.append(dict(window=t, type='main_effort_attack', side=s, row=row, objective=np.round(obj, 1).tolist(), attackers=int(len(att)), defenders_reacting=nd))
        # 3 probes by day, raids by night
        for s in (0, 1):
            if rng.random() < p['probe_rate_day'] * (p['night_raid_mult'] if night else 1.0):
                sg = sgn(s); row = rng.uniform(1, G - 1); obj = np.array([lf(row) + sg * rng.uniform(*p['probe_depth']), row])
                cand = np.where(free_mask() & (side == s) & (role == LINE))[0]
                if len(cand):
                    k = min(len(cand), int(rng.integers(*p['probe_size'], endpoint=True))); ids = cand[np.argsort(np.linalg.norm(pos[cand] - obj, axis=1))[:k]]
                    launch_attack(ids, s, obj, t, K_PROBE, p['probe_duration'])
                    feint = rng.random() < p['feint_prob']
                    if feint: feint_turn[ids] = rng.uniform(*p['feint_stop'])
                    nd = react(s, obj, p['defend_radius'], t)
                    events.append(dict(window=t, type='raid' if night else 'probe', side=s, feint=bool(feint), objective=np.round(obj, 1).tolist(), attackers=int(k), defenders_reacting=nd))
        # 4 counterattacks against salients (hourly check: front pushed back > 8 km within 6 h)
        if t % p['counter_check'] == 0:
            front_hist[t] = front.copy()
            if t - p['counter_lookback'] in front_hist:
                old = front_hist[t - p['counter_lookback']]
                for s in (0, 1):
                    lost = (old - front) if s == 0 else (front - old)
                    r = int(np.argmax(lost))
                    if lost[r] > p['counter_trigger'] and t >= cool[s] and rng.random() < p['counter_prob']:
                        row = r + 0.5; fm = free_mask() & (side == s)
                        cand = np.r_[np.where(fm & (role == RESERVE))[0], np.where(fm & (role == LINE))[0]]
                        cand = cand[np.argsort(np.abs(pos[cand, 1] - row) + 100 * (role[cand] == LINE), kind='stable')]
                        k = int(rng.integers(*p['counter_size'], endpoint=True))
                        if len(cand) >= p['main_min']:
                            ids = cand[:k]; obj = np.array([old[r] + sgn(s) * 0.5, row])
                            launch_attack(ids, s, obj, t, K_COUNTER, p['counter_duration']); cool[s] = t + p['counter_cooldown']
                            events.append(dict(window=t, type='counterattack', side=s, row=row, lost_km=round(float(lost[r]) * 4, 1), attackers=int(len(ids))))
        # 5 operations end: probes return, main efforts and counterattacks consolidate
        endm = alive & (task == ATTACK) & (op_end <= t)
        for i in np.where(endm & (op_kind == K_PROBE))[0]: order(np.array([i]), home[i], t, MOVE, delay=False, spread_m=0.1); op_kind[i] = K_NONE
        cons = np.where(endm & (op_kind != K_PROBE))[0]
        task[cons] = HOLD; target[cons] = np.nan; home[cons] = pos[cons]; still_since[cons] = t; op_kind[cons] = K_NONE
        relieve_at[cons] = t + rng.integers(*p['relieve_after'], endpoint=True, size=len(cons))
        # 6 rotation: depleted formations are relieved at night; badly weakened ones withdraw at once (hazard)
        rel = np.where(alive & (relieve_at >= 0) & (relieve_at <= t) & (task == HOLD))[0]
        dep_ = rel[strength[rel] < p['relieve_below'] * U]; relieve_at[rel] = -1; rest_order(dep_, t, True)
        weak = np.where(alive & (strength < p['weak_below'] * U) & (role != REST) & (task == HOLD) & ~pending & (rng.random(N) < p['weak_hazard']))[0]
        rest_order(weak, t, False)
        # 7 formations overrun by the moving front withdraw behind it
        x_rel = (pos[:, 0] - lf(pos[:, 1])) * np.where(side == 0, 1, -1)
        over = np.where(alive & np.isin(task, [HOLD, MOVE]) & (op_kind != K_REACT) & (x_rel > 0.3))[0]
        for i in over:
            order(np.array([i]), [lf(pos[i, 1]) - sgn(side[i]) * 1.5, pos[i, 1]], t, WITHDRAW, delay=False, spread_m=0.2)
        # 8 movement
        c = np.clip(pos.astype(int), 0, G - 1); tf = terrain[c[:, 0], c[:, 1]]
        own_C = np.where(side == 0, C_prev[0][c[:, 0], c[:, 1]], C_prev[1][c[:, 0], c[:, 1]])
        en_C = np.where(side == 0, C_prev[1][c[:, 0], c[:, 1]], C_prev[0][c[:, 0], c[:, 1]])
        contact = alive & (en_C > p['contact_thr'])
        moving = alive & ~np.isnan(target[:, 0]) & (start_at <= t) & (broken_until <= t)
        nb = moving & (rng.random(N) < p['breakdown_rate'])
        broken_until[nb] = t + rng.integers(*p['breakdown_len'], endpoint=True, size=nb.sum()); moving &= ~nb
        v_road = speed * tf * (p['night_march'] if night else 1.0)
        frac = np.clip((t - op_start) / np.maximum(op_end - op_start, 1), 0, 1)
        v_att = p['adv_max'] * np.clip((own_C / np.maximum(en_C, 1e-9) - 1) / (p['adv_full_ratio'] - 1), 0, 1) * np.minimum(tf, 1.0) * (1 - p['adv_decay'] * frac)
        v = np.where(task == ROUT, p['rout_speed'], np.where((task == ATTACK) & contact, v_att, v_road))
        vec = np.where(moving[:, None], target - pos, 0.0); dist = np.linalg.norm(vec, axis=1)
        ff = moving & ~np.isnan(feint_turn) & (dist < np.nan_to_num(feint_turn) * 2)
        for i in np.where(ff)[0]: order(np.array([i]), home[i], t, MOVE, delay=False, spread_m=0.1); op_kind[i] = K_NONE
        vec = np.where(moving[:, None], target - pos, 0.0); dist = np.linalg.norm(vec, axis=1)
        step = np.minimum(v, dist); newpos = pos + np.where(dist[:, None] > 0, vec / np.maximum(dist, 1e-9)[:, None] * step[:, None], 0)
        beyond = (newpos[:, 0] - lf(newpos[:, 1])) * np.where(side == 0, 1, -1)
        capd = moving & (task == ATTACK) & (beyond > p['max_beyond_front'])                 # attackers cannot run ahead of the front
        newpos[capd, 0] = lf(newpos[capd, 1]) + np.where(side[capd] == 0, 1, -1) * p['max_beyond_front']
        newpos[capd] = np.where((np.abs(newpos[capd, 0] - pos[capd, 0]) > np.abs(vec[capd, 0]))[:, None], pos[capd], newpos[capd])
        pos = np.where(moving[:, None], newpos, pos).clip(0.01, G - 0.01)
        arrived = moving & (dist <= v) & ~capd
        target[arrived] = np.nan
        arr_att = arrived & (task == ATTACK)
        for i in np.where(arr_att & (op_kind == K_PROBE))[0]: order(np.array([i]), home[i], t, MOVE, delay=False, spread_m=0.1); op_kind[i] = K_NONE
        cons = np.where(arr_att & (op_kind != K_PROBE))[0]
        task[cons] = HOLD; home[cons] = pos[cons]; still_since[cons] = t; op_kind[cons] = K_NONE
        relieve_at[cons] = t + rng.integers(*p['relieve_after'], endpoint=True, size=len(cons))
        arr = arrived & (task != ATTACK)
        rout_arr = arr & (task == ROUT); role[rout_arr] = REST
        task[arr] = HOLD; home[arr] = pos[arr]; still_since[arr] = t; op_kind[arr] = np.where(op_kind[arr] == K_REACT, K_NONE, op_kind[arr])
        rest_since[arr & (role == REST)] = t
        moving_now = moving & ~arrived
        # 9 combat: fractional loss per day = d0 * enemy / own combat power (Dupuy posture x terrain)
        still = alive & ~moving_now & (task == HOLD)
        post = np.where(task == ATTACK, p['posture_attack'], np.where(np.isin(task, [WITHDRAW, ROUT]), p['posture_withdraw'], p['posture_attack']))
        post = np.where(still, np.where(t - still_since >= p['prepared_after'], p['posture_prepared'], p['posture_hasty']) * tdef[c[:, 0], c[:, 1]], post)
        a = np.where(alive)[0]
        wx = np.exp(-0.5 * ((xs[None, :] - pos[a, :1]) / p['spread']) ** 2); wx /= wx.sum(1, keepdims=True)
        wy = np.exp(-0.5 * ((xs[None, :] - pos[a, 1:2]) / p['spread']) ** 2); wy /= wy.sum(1, keepdims=True)
        fp = lambda w: (wx * w[:, None]).T @ wy
        sa = side[a]; st_a = strength[a]
        raw = [fp(st_a * (sa == 0)), fp(st_a * (sa == 1))]
        attf = fp(st_a * (task[a] == ATTACK)); activity = p['quiet'] + (1 - p['quiet']) * np.minimum(1.0, attf / np.maximum(0.2 * (raw[0] + raw[1]), 1.0))
        Cs = [fp(st_a * post[a] * (sa == 0)), fp(st_a * post[a] * (sa == 1))]
        ca = c[a]; loss = np.zeros(len(a))
        for s in (0, 1):
            own, en = Cs[s], Cs[1 - s]
            fcell = p['d0'] / DAY * np.minimum(en / np.maximum(own, 1.0), p['loss_cap']) * (en > p['contact_thr']) * activity
            m = sa == s; loss[m] = fcell[ca[m, 0], ca[m, 1]]
        exposed = (~night) & moving_now[a] & ~contact[a] & (task[a] != ROUT)
        loss += exposed * p['interdiction'] / DAY
        loss_ema[a] += (loss * DAY - loss_ema[a]) / 120.0
        eng = contact[a] & (activity[ca[:, 0], ca[:, 1]] > 0.5); diag['contact_days'] += eng.sum() / DAY; diag['contact_loss'] += (loss * st_a * eng).sum() / U; diag['contact_strength_days'] += (st_a * eng).sum() / U / DAY
        diag['peak_rate'] = max(diag['peak_rate'], float(loss_ema[a].max()))
        loss += p['desert_base'] / DAY * (1 + p['desert_stress'] * loss_ema[a] / 0.1)
        strength[a] *= (1 - loss)
        prout = np.minimum(p['rout_cap'], p['rout_scale'] * np.maximum(0, (loss_ema[a] - p['rout_onset']) / p['rout_onset']))
        rr = a[contact[a] & (task[a] != ROUT) & (rng.random(len(a)) < prout)]
        for i in rr:
            order(np.array([i]), [lf(pos[i, 1]) - sgn(side[i]) * p['rest_depth'], pos[i, 1]], t, ROUT, delay=False, spread_m=0.5)
            pending[i] = False; op_kind[i] = K_NONE; relieve_at[i] = -1
        if len(rr): events.append(dict(window=t, type='rout', formations=int(len(rr))))
        C_prev = Cs
        # 10 rest: replacements 2 %/h; after >= 4 h back to the reserve; remnants below 30 % merge
        resting = alive & (role == REST) & (task == HOLD) & (rest_since >= 0)
        strength[resting] = np.minimum(U, strength[resting] + p['rest_regain'] * U)
        back = resting & (t - rest_since >= p['rest_min']); role[back] = RESERVE; home[back] = pos[back]; rest_since[back] = -1
        if t % 120 == 0:
            for s in (0, 1):
                rem = list(np.where(resting & (side == s) & (strength < p['merge_below'] * U))[0])
                while len(rem) >= 2:
                    i = rem.pop(0); d = np.linalg.norm(pos[rem] - pos[i], axis=1); j = int(np.argmin(d))
                    if d[j] > 2.0: continue
                    jj = rem.pop(j); strength[i] = min(U, strength[i] + strength[jj]); alive[jj] = False; strength[jj] = 0
                    events.append(dict(window=t, type='merge', side=s))
        # 11 front: moves where attackers in contact out-power the enemy near the line (<= adv_max per window)
        att_w = st_a * post[a] * ((task[a] == ATTACK) & contact[a]) * (1 - p['adv_decay'] * frac[a])
        A = [fp(att_w * (sa == 0)), fp(att_w * (sa == 1))]
        near = np.abs(xs[:, None] - front[None, :]) < 1.5
        mv = np.zeros(G)
        for s in (0, 1):
            As = np.convolve((A[s] * near).sum(0), np.ones(3) / 3, 'same'); Es = np.convolve((Cs[1 - s] * near).sum(0), np.ones(3) / 3, 'same')
            ratio = As / np.maximum(Es, 1.0)
            mv += sgn(s) * p['adv_max'] * np.clip((ratio - 1) / (p['adv_full_ratio'] - 1), 0, 1) * (As > p['contact_thr'])
        front = (front + mv).clip(3, G - 3)
        front = (1 - p['front_smooth']) * front + p['front_smooth'] * np.convolve(np.r_[front[0], front, front[-1]], [1 / 3, 1 / 3, 1 / 3], 'valid')
        # 12 requests (4 km cells, aggregated to 8 km buckets)
        units = raw[0] + raw[1]; inten = np.sqrt(raw[0] * raw[1]) * activity
        mvw = st_a * moving_now[a]; mov = fp(mvw) if mvw.any() else np.zeros((G, G))
        lg = p['read_idle'] * units * (p['read_night'] if night else 1.0) + p['read_combat'] * inten
        lp = p['write_move'] * mov + p['write_combat'] * inten
        if rng.random() < p['strike_rate']:
            y_ = rng.integers(0, G); strikes.append((int(np.clip(front[y_] + rng.uniform(-4, 4), 0, G - 1)), y_, rng.uniform(*p['strike_mult']), t + rng.integers(*p['strike_len'], endpoint=True)))
        for _ in range(rng.poisson(p['drone_rate'] * (p['drone_night'] if night else 1.0))):
            y_ = rng.integers(0, G); strikes.append((int(np.clip(front[y_] + rng.uniform(-3, 3), 0, G - 1)), y_, rng.uniform(*p['drone_mult']), t + rng.integers(*p['drone_len'], endpoint=True)))
        strikes = [x for x in strikes if x[3] > t]
        for sx, sy, m, _ in strikes: lg[sx, sy] *= m; lp[sx, sy] *= m
        r = G // B
        gets[t] = rng.poisson(lg).reshape(B, r, B, r).sum((1, 3)).reshape(-1); puts[t] = rng.poisson(lp).reshape(B, r, B, r).sum((1, 3)).reshape(-1)
        if snap is not None and t in snap:
            snap[t] = dict(alive=alive.copy(), pos=pos.copy(), side=side.copy(), strength=strength.copy(), role=role.copy(), task=task.copy(),
                           target=target.copy(), moving=moving_now.copy(), front=front.copy(), strikes=list(strikes), terrain=terrain.copy(), hour=h, night=night,
                           op_kind=op_kind.copy(), contact=contact.copy(), own_C=own_C.copy(), en_C=en_C.copy(), A_band=[float(x.max()) for x in A], front_mv=mv.copy())
    return gets, puts, events, dict(strength=strength[alive], side=side[alive], role=role[alive], front=front, diag=diag)


def _run_one(job):
    variant, s = job; p = dict(P4, **VARIANTS[variant])
    out = Path(__file__).resolve().parent / ('scenarios_v4' if variant == 'base' else f'scenarios_v4_{variant}'); out.mkdir(exist_ok=True)
    f = out / f'scenario_{s:03d}.npz'
    if f.exists(): return f'{variant} {s}: exists, skipped'
    g, u, ev, fin = simulate_v4(4000 + s, p)
    tmp = out / f'scenario_{s:03d}.tmp.npz'; np.savez_compressed(tmp, gets=g, puts=u); tmp.replace(f)
    (out / f'scenario_{s:03d}_events.json').write_text(json.dumps(ev))
    cnt = lambda k: sum(e['type'] == k for e in ev)
    return (f'v4[{variant}] scenario {s}: GET/window {g.sum(1).mean():.0f}, PUT/window {u.sum(1).mean():.0f}; main {cnt("main_effort_attack")}, '
            f'counter {cnt("counterattack")}, probes {cnt("probe")}, raids {cnt("raid")}, routs {cnt("rout")}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--variant', default='base', choices=list(VARIANTS) + ['all'])
    ap.add_argument('--workers', type=int, default=1); ap.add_argument('ids', nargs='*', type=int)
    a = ap.parse_args(); ids = a.ids or list(range(60)); vs = list(VARIANTS) if a.variant == 'all' else [a.variant]
    jobs = [(v, s) for v in vs for s in ids]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            for msg in pool.imap_unordered(_run_one, jobs): print(msg, flush=True)
    else:
        for j in jobs: print(_run_one(j), flush=True)
