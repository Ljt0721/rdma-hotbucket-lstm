"""Independent workload generator: Reference Point Group Mobility (RPGM; Hong et al., MSWiM 1999),
a standard group-mobility model of ad hoc / tactical network research (Camp et al., WCMC 2002).
Shares NOTHING with the battlefield generator (no fronts, combat, doctrine or calibration tables).

Area: 16 x 16 unit cells = 256 buckets.  Window = 30 s, 600 windows per scenario, 60 scenarios (seed 9000+s).
Groups: 30, sizes log-normal (median 250 entities).  Each group's reference point follows random waypoint
(destination uniform in the area, speed U[0.02, 0.25] cells/window, pause U[0, 120] windows).  Members keep an
offset inside the group radius U[0.4, 1.5] cells and jitter (random walk, sd 0.05 cells/window).
Requests per window: each member reads Poisson(0.20) when its group is active, Poisson(0.05) when idle
(two-state Markov activity: idle->active 0.01, active->idle 0.02 per window); writes Poisson(0.10) while the
group is moving, Poisson(0.02) while paused; plus background reads Poisson(0.5) per cell.
Output: scenarios/scenario_{s:03d}.npz with gets, puts (600 x 256, float32).
"""
import numpy as np, sys
from pathlib import Path
OUT = Path(__file__).resolve().parent / 'rpgm_scenarios'; G = 16; T = 600; NGROUPS = 30
def simulate(seed):
    rng = np.random.default_rng(9000 + seed)
    sizes = np.maximum(20, rng.lognormal(np.log(250), 0.8, NGROUPS).astype(int))
    gid = np.repeat(np.arange(NGROUPS), sizes); n = len(gid)
    rp = rng.uniform(0, G, (NGROUPS, 2)); dest = rng.uniform(0, G, (NGROUPS, 2))
    speed = rng.uniform(0.02, 0.25, NGROUPS); pause = np.zeros(NGROUPS)
    radius = rng.uniform(0.4, 1.5, NGROUPS)
    ang = rng.uniform(0, 2 * np.pi, n); rad = radius[gid] * np.sqrt(rng.uniform(0, 1, n))
    off = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
    active = rng.uniform(0, 1, NGROUPS) < 1 / 3
    gets = np.zeros((T, G * G), np.float32); puts = np.zeros_like(gets)
    for t in range(T):
        moving = pause <= 0
        d = dest - rp; dist = np.linalg.norm(d, axis=1) + 1e-12
        step = np.minimum(speed, dist) * moving
        rp += d / dist[:, None] * step[:, None]
        arrived = moving & (dist <= speed)
        pause[arrived] = rng.uniform(0, 120, arrived.sum())
        dest[arrived] = rng.uniform(0, G, (arrived.sum(), 2)); speed[arrived] = rng.uniform(0.02, 0.25, arrived.sum())
        pause[~moving] -= 1
        u = rng.uniform(0, 1, NGROUPS); active = np.where(active, u >= 0.02, u < 0.01)
        off += rng.normal(0, 0.05, off.shape)
        r = np.linalg.norm(off, axis=1); lim = radius[gid]; over = r > lim; off[over] *= (lim[over] / r[over])[:, None]
        pos = np.clip(rp[gid] + off, 0, G - 1e-6); cell = pos[:, 0].astype(int) * G + pos[:, 1].astype(int)
        lam_r = np.where(active[gid], 0.20, 0.05); lam_w = np.where(moving[gid], 0.10, 0.02)
        gets[t] = rng.poisson(np.bincount(cell, weights=lam_r, minlength=G * G) + 0.5)
        puts[t] = rng.poisson(np.bincount(cell, weights=lam_w, minlength=G * G))
    return gets, puts
if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 60):
        f = OUT / f'scenario_{s:03d}.npz'
        if f.exists(): continue
        g, p = simulate(s); np.savez_compressed(f, gets=g, puts=p)
    print('done')
